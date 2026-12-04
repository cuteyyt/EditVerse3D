import warnings

warnings.filterwarnings("ignore", message=".*torch.library.impl_abstract.*", category=FutureWarning)
warnings.filterwarnings("ignore", module="dinov2", category=UserWarning)

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile
from queue import Queue

import numpy as np
import torch
import torch.nn.functional as F  # noqa
import utils3d
from PIL import Image
from tqdm import tqdm

from data_pipeline.runtime import (
    add_shard_arguments, atomic_savez_compressed, filter_true, load_stage_metadata,
    validate_shard_arguments, write_stage_reports,
)

torch.set_grad_enabled(False)

def feature_complete(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as payload:
            indices, patchtokens = payload["indices"], payload["patchtokens"]
        return (
            indices.ndim == 2 and indices.shape[1] == 3
            and patchtokens.ndim == 2 and patchtokens.shape[1] == 1024
            and len(indices) == len(patchtokens) > 0
            and np.issubdtype(indices.dtype, np.integer)
            and np.isfinite(indices).all() and np.isfinite(patchtokens).all()
            and (indices >= 0).all() and (indices < 64).all()
            and len(np.unique(indices, axis=0)) == len(indices)
        )
    except (OSError, ValueError, KeyError, BadZipFile):
        return False


def get_data_batches(in_dir: Path, frames: list[dict], batch_size: int):
    """Decode a bounded view batch; never retain all 150 full-resolution views."""
    with ThreadPoolExecutor(max_workers=8) as executor:
        def worker(frame):
            image_path = in_dir / frame["file_path"]
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGBA")
            except Exception as e:
                tqdm.write(f"Error loading image {image_path}: {e}")
                return None

            image = image.resize((518, 518), Image.Resampling.LANCZOS)
            image = np.array(image, dtype=np.float32)
            image /= 255.
            image = image[:, :, :3] * image[:, :, 3:]
            image = torch.from_numpy(image).permute(2, 0, 1).float()

            c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
            c2w[:3, 1:3] *= -1
            extrinsics = torch.inverse(c2w)
            fov = frame["camera_angle_x"]
            intrinsics = utils3d.torch.intrinsics_from_fov_xy(
                torch.tensor(fov, dtype=torch.float32),
                torch.tensor(fov, dtype=torch.float32),
            )

            return {
                "image": image,
                "extrinsics": extrinsics,
                "intrinsics": intrinsics
            }

        for start in range(0, len(frames), batch_size):
            batch = list(executor.map(worker, frames[start:start + batch_size]))
            yield [data for data in batch if data is not None]


def extract_features(model, transform, image_root, frames, positions, batch_size):
    """Aggregate the rendered views into the native per-voxel DINO feature pack."""
    positions = torch.from_numpy(positions).float().cuda()
    indices = ((positions + 0.5) * 64).long()
    if not (torch.all(indices >= 0) and torch.all(indices < 64)):
        raise ValueError("DINO voxel indices are out of bounds")
    n_patch = 518 // 14
    n_views = 0
    patchtoken_sum = None
    for batch_data in get_data_batches(image_root, frames, batch_size):
        for datum in batch_data:
            datum["image"] = transform(datum["image"])
        bs = len(batch_data)
        if bs == 0:
            continue
        n_views += bs
        batch_images = torch.stack([d["image"] for d in batch_data]).cuda()
        batch_extrinsics = torch.stack([d["extrinsics"] for d in batch_data]).cuda()
        batch_intrinsics = torch.stack([d["intrinsics"] for d in batch_data]).cuda()
        features = model(batch_images, is_training=True)
        uv = utils3d.torch.project_cv(positions, batch_extrinsics, batch_intrinsics)[0] * 2 - 1
        patchtokens = features["x_prenorm"][:, model.num_register_tokens + 1:].permute(
            0, 2, 1).reshape(bs, model.embed_dim, n_patch, n_patch)
        sampled = F.grid_sample(
            patchtokens, uv.unsqueeze(1), mode="bilinear", align_corners=False,
        ).squeeze(2).permute(0, 2, 1).sum(dim=0).float().cpu()
        patchtoken_sum = sampled if patchtoken_sum is None else patchtoken_sum + sampled
        del batch_images, batch_extrinsics, batch_intrinsics, features, uv, patchtokens, sampled
    if n_views != len(frames) or patchtoken_sum is None:
        raise RuntimeError(f"loaded {n_views}/{len(frames)} required DINO views")
    return {
        "indices": indices.cpu().numpy().astype(np.uint8),
        "patchtokens": (patchtoken_sum / n_views).numpy().astype(np.float16),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--names", nargs="+", default=None, metavar="NAME",
                        help="process only these exact metadata .glb names")

    parser.add_argument("--joint_norm", action="store_true", )

    parser.add_argument("--batch_size", type=int, default=16)
    add_shard_arguments(parser)

    args = parser.parse_args()
    validate_shard_arguments(args)
    if args.batch_size <= 0:
        parser.error("--batch_size must be positive")

    data_root = args.data_root
    metadata, metadata_path = load_stage_metadata(
        data_root, subset=args.subset, names=args.names)

    data_src = "renders150" if not args.joint_norm else "renders150norm"
    voxel_col = "voxelized" if not args.joint_norm else "norm|voxelized"
    metadata = filter_true(
        metadata, [data_src, f"check|{data_src}", voxel_col], metadata_path
    )
    tgt_col = "enc_dinov2_feature" if not args.joint_norm else "norm|enc_dinov2_feature"

    render_dir = data_root / "renders" / ("150" if not args.joint_norm else "150norm")
    voxel_dir = data_root / "trellis" / data_src / "voxels"
    out_dir = data_root / "trellis" / data_src / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    success_list, error_list = [], []
    process_sequence = metadata["name"].str.removesuffix(".glb").to_list()
    process_sequence = process_sequence[args.rank::args.world_size]
    filtered_sequence = []
    for instance in tqdm(process_sequence, desc="Checking completed"):
        if feature_complete(out_dir / f"{instance}.npz"):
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

    from trellis.inference_common import load_dinov2

    dinov2_model, transform = load_dinov2()

    # extract features
    load_queue = Queue(maxsize=4)
    try:
        with ThreadPoolExecutor(max_workers=8) as loader_executor, ThreadPoolExecutor(max_workers=8) as saver_executor:
            def loader(_instance):
                try:
                    with open(render_dir / _instance / "transforms.json", "r") as f:
                        transforms_data = json.load(f)
                    frames = transforms_data["frames"]

                    _positions = utils3d.io.read_ply(voxel_dir / f"{_instance}.ply")[0]
                    load_queue.put((_instance, frames, _positions))
                except Exception as _e:
                    tqdm.write(f"Error loading data for {_instance}: {_e}")
                    error_list.append({"name": f"{_instance}.glb", tgt_col: str(_e)})
                    load_queue.put((_instance, None, None))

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
                instance, frames, positions = load_queue.get()
                if frames is None:
                    continue

                try:
                    pack = extract_features(
                        dinov2_model, transform, render_dir / instance, frames, positions, args.batch_size)
                    saver_executor.submit(saver, instance, pack)

                except Exception as e:
                    tqdm.write(f"Error processing {instance}: {e}")
                    error_list.append({"name": f"{instance}.glb", tgt_col: str(e)})
                    torch.cuda.empty_cache()

            for future in loader_futures:
                future.result()

    except Exception as e:
        raise RuntimeError("DINO extraction batch failed") from e

    success_filepath, error_filepath = write_stage_reports(
        args, data_root, task=tgt_col.replace('|', '_'), column=tgt_col,
        success=success_list, errors=error_list)
    print(f"Saved success report to {success_filepath}")

    if error_filepath:
        print(f"Saved error report to {error_filepath}")


if __name__ == "__main__":
    main()
