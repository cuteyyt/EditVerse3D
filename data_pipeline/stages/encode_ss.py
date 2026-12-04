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
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch
import utils3d
from tqdm import tqdm

from data_pipeline.runtime import (
    add_shard_arguments, atomic_savez_compressed, filter_true, load_stage_metadata,
    validate_shard_arguments,
    write_stage_reports,
)

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import trellis.models as models
from trellis.pretrained import TRELLIS_CKPT_ROOT

torch.set_grad_enabled(False)
DEFAULT_SS_ENCODER = f"{TRELLIS_CKPT_ROOT}/ss_enc_conv3d_16l8_fp16"


def get_voxels(in_path, resolution=64):
    position = utils3d.io.read_ply(in_path)[0]
    coords = ((torch.tensor(position) + 0.5) * resolution).int().contiguous()
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0:
        raise ValueError(f"invalid voxel coordinates in {in_path}: shape={tuple(coords.shape)}")
    if not torch.all((coords >= 0) & (coords < resolution)):
        raise ValueError(f"voxel coordinates out of bounds in {in_path}")
    ss = torch.zeros(1, resolution, resolution, resolution, dtype=torch.long)
    ss[:, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
    return ss


def latent_complete(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as payload:
            mean = payload["mean"]
        return (
            mean.shape == (8, 16, 16, 16)
            and np.issubdtype(mean.dtype, np.floating)
            and np.isfinite(mean).all()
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

    parser.add_argument("--resolution", type=int, default=64, choices=[64])

    parser.add_argument("--ckpt_path", type=str, default=DEFAULT_SS_ENCODER,
                        help="local checkpoint prefix or Hugging Face model reference")

    add_shard_arguments(parser)

    args = parser.parse_args()
    validate_shard_arguments(args)

    data_root = args.data_root
    metadata, metadata_path = load_stage_metadata(
        data_root, subset=args.subset, names=args.names)

    data_src = "renders150" if not args.joint_norm else "renders150norm"
    src_col = "voxelized" if not args.joint_norm else "norm|voxelized"
    metadata = filter_true(metadata, [src_col], metadata_path)
    tgt_col = "enc_ss_latent" if not args.joint_norm else "norm|enc_ss_latent"

    voxel_dir = data_root / "trellis" / data_src / "voxels"
    out_dir = data_root / "trellis" / data_src / "ss_latents"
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
    for instance in tqdm(process_sequence, desc=f"Rank {args.rank}/{args.world_size}"):
        try:
            in_path = voxel_dir / f"{instance}.ply"
            ss = get_voxels(in_path, args.resolution)[None].float().cuda()

            latent = encoder(ss, sample_posterior=False)
            if not torch.isfinite(latent).all().item():
                raise ValueError("non-finite SS latent")

            save_path = out_dir / f"{instance}.npz"
            atomic_savez_compressed(save_path, mean=latent[0].cpu().numpy())
            success_list.append({"name": f"{instance}.glb", tgt_col: True})
        except Exception as e:
            tqdm.write(f"Error processing {instance}: {e}")
            error_list.append({"name": f"{instance}.glb", tgt_col: str(e)})
            torch.cuda.empty_cache()

    success_filepath, error_filepath = write_stage_reports(
        args, data_root, task=tgt_col.replace('|', '_'), column=tgt_col,
        success=success_list, errors=error_list)
    print(f"Saved success report to {success_filepath}")

    if error_filepath:
        print(f"Saved error report to {error_filepath}")


if __name__ == "__main__":
    main()
