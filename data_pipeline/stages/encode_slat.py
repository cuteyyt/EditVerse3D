import warnings

warnings.filterwarnings("ignore", message=".*torch.library.impl_abstract.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.*", category=FutureWarning)

import os


def _select_attn_backend():
    """Select FlashAttention for SM 8+ or xformers before importing TRELLIS."""
    try:
        import torch
        major, minor = torch.cuda.get_device_capability()
        return 'flash_attn' if major >= 8 else 'xformers'
    except Exception as _e:
        print(f"[init] Failed to auto-detect attn backend: {_e}")
        return 'xformers'


_backend = _select_attn_backend()
os.environ.setdefault('ATTN_BACKEND', _backend)
os.environ.setdefault('SPARSE_ATTN_BACKEND', os.environ['ATTN_BACKEND'])
print(f"[init] Attention backends: dense={os.environ['ATTN_BACKEND']}, "
      f"sparse={os.environ['SPARSE_ATTN_BACKEND']}")

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile
from queue import Queue

import numpy as np
import torch
from tqdm import tqdm

from data_pipeline.runtime import (
    add_shard_arguments, atomic_savez_compressed, filter_true, load_stage_metadata,
    validate_shard_arguments, write_stage_reports,
)

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import trellis.models as models
from trellis.pretrained import TRELLIS_CKPT_ROOT
import trellis.modules.sparse as sp

torch.set_grad_enabled(False)
DEFAULT_SLAT_ENCODER = f"{TRELLIS_CKPT_ROOT}/slat_enc_swin8_B_64l8_fp16"


def latent_complete(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as payload:
            coords, feats = payload["coords"], payload["feats"]
        return (
            coords.ndim == 2 and coords.shape[1] == 3
            and feats.ndim == 2 and feats.shape[1] == 8
            and len(coords) == len(feats) > 0
            and np.issubdtype(coords.dtype, np.integer)
            and np.issubdtype(feats.dtype, np.floating)
            and np.isfinite(coords).all() and np.isfinite(feats).all()
            and (coords >= 0).all() and (coords < 64).all()
            and len(np.unique(coords, axis=0)) == len(coords)
        )
    except (OSError, ValueError, KeyError, BadZipFile):
        return False


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--names", nargs="+", default=None, metavar="NAME",
                        help="process only these exact metadata .glb names")

    parser.add_argument("--joint_norm", action="store_true", )

    parser.add_argument("--ckpt_path", type=str, default=DEFAULT_SLAT_ENCODER,
                        help="local checkpoint prefix or Hugging Face model reference")

    add_shard_arguments(parser)

    args = parser.parse_args()
    validate_shard_arguments(args)

    data_root = args.data_root
    metadata, metadata_path = load_stage_metadata(
        data_root, subset=args.subset, names=args.names)

    data_src = "renders150" if not args.joint_norm else "renders150norm"
    src_col = "enc_dinov2_feature" if not args.joint_norm else "norm|enc_dinov2_feature"
    metadata = filter_true(metadata, [src_col], metadata_path)
    tgt_col = "enc_slat_latent" if not args.joint_norm else "norm|enc_slat_latent"

    feature_dir = data_root / "trellis" / data_src / "features"
    out_dir = data_root / "trellis" / data_src / "slat_latents"
    out_dir.mkdir(parents=True, exist_ok=True)

    success_list, error_list = [], []
    process_sequence = metadata["name"].str.removesuffix(".glb").to_list()
    process_sequence = process_sequence[args.rank::args.world_size]
    filtered_sequence = []
    for instance in tqdm(process_sequence, desc="Checking completed"):
        if latent_complete(out_dir / f"{instance}.npz"):
            success_list.append({"name": f"{instance}.glb", tgt_col: True})
        else:
            filtered_sequence.append(instance)
    process_sequence = filtered_sequence
    print(f"Found {len(process_sequence)} instances to process...")

    if len(process_sequence) == 0:
        success_filepath, _ = write_stage_reports(
            args, data_root, task=tgt_col.replace('|', '_'), column=tgt_col,
            success=success_list)
        print(f"Saved success report to {success_filepath}")
        return

    encoder = models.from_pretrained(str(args.ckpt_path)).eval().cuda()

    # encode latents
    load_queue = Queue(maxsize=4)
    try:
        with ThreadPoolExecutor(max_workers=8) as loader_executor, ThreadPoolExecutor(max_workers=8) as saver_executor:
            def loader(_instance):
                try:
                    with np.load(
                        feature_dir / f"{_instance}.npz", allow_pickle=False
                    ) as payload:
                        _feature = {
                            "patchtokens": payload["patchtokens"],
                            "indices": payload["indices"],
                        }
                    load_queue.put((_instance, _feature))
                except Exception as _e:
                    tqdm.write(f"Error loading features for {_instance}: {str(_e)}")
                    error_list.append({"name": f"{_instance}.glb", tgt_col: str(_e)})
                    load_queue.put((_instance, None))

            loader_futures = [
                loader_executor.submit(loader, instance)
                for instance in process_sequence
            ]

            def saver(_instance, _pack):
                try:
                    save_path = out_dir / f"{_instance}.npz"
                    atomic_savez_compressed(save_path, **_pack)
                    success_list.append({"name": f"{_instance}.glb", tgt_col: True})
                except Exception as _e:
                    tqdm.write(f"Error saving data for {_instance}: {_e}")
                    error_list.append({"name": f"{_instance}.glb", tgt_col: str(_e)})

            for _ in tqdm(range(len(process_sequence)), desc=f"Rank {args.rank}/{args.world_size}"):
                instance, feature = load_queue.get()
                if feature is None:
                    continue

                try:
                    feature = sp.SparseTensor(
                        feats=torch.from_numpy(feature["patchtokens"]).float(),
                        coords=torch.cat([
                            torch.zeros(feature["patchtokens"].shape[0], 1).int(),
                            torch.from_numpy(feature["indices"]).int(),
                        ], dim=1),
                    ).cuda()
                    latent = encoder(feature, sample_posterior=False)
                    if not torch.isfinite(latent.feats).all().item():
                        raise ValueError("non-finite SLat latent")
                    pack = {
                        "feats": latent.feats.cpu().numpy().astype(np.float32),
                        "coords": latent.coords[:, 1:].cpu().numpy().astype(np.uint8),
                    }
                    saver_executor.submit(saver, instance, pack)

                except Exception as e:
                    tqdm.write(f"Error processing {instance}: {e}")
                    error_list.append({"name": f"{instance}.glb", tgt_col: str(e)})
                    torch.cuda.empty_cache()

            for future in loader_futures:
                future.result()

    except Exception as e:
        raise RuntimeError("SLat encoding batch failed") from e

    success_filepath, error_filepath = write_stage_reports(
        args, data_root, task=tgt_col.replace('|', '_'), column=tgt_col,
        success=success_list, errors=error_list)
    print(f"Saved success report to {success_filepath}")

    if error_filepath:
        print(f"Saved error report to {error_filepath}")


if __name__ == "__main__":
    main()
