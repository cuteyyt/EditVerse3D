import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import open3d as o3d
import utils3d
from tqdm import tqdm

from data_pipeline.render_layout import render_mesh_path
from data_pipeline.runtime import (
    add_shard_arguments, load_stage_metadata, validate_shard_arguments,
    write_stage_reports,
)


def validate_voxel_vertices(vertices: np.ndarray, source: Path) -> int:
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"invalid voxel shape at {source}: {vertices.shape}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"non-finite voxel coordinates at {source}")
    if (vertices < -0.5).any() or (vertices >= 0.5).any():
        raise ValueError(f"voxel coordinates out of bounds at {source}")
    grid = ((vertices + 0.5) * 64).astype(np.int32)
    if len(np.unique(grid, axis=0)) != len(grid):
        raise ValueError(f"duplicate voxel coordinates at {source}")
    return len(vertices)


def _voxelize(in_path, out_path):
    mesh = o3d.io.read_triangle_mesh(str(in_path))  # o3d's issue for this warning
    # clamp vertices to the range [-0.5, 0.5]
    vertices = np.clip(np.asarray(mesh.vertices), -0.5 + 1e-6, 0.5 - 1e-6)
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=1 / 64,
        min_bound=(-0.5, -0.5, -0.5),
        max_bound=(0.5, 0.5, 0.5)
    )
    vertices = np.array([voxel.grid_index for voxel in voxel_grid.get_voxels()])
    if not (np.all(vertices >= 0) and np.all(vertices < 64)):
        raise ValueError("voxel grid indices are out of bounds")
    vertices = (vertices + 0.5) / 64 - 0.5
    temporary = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.ply")
    try:
        utils3d.io.write_ply(temporary, vertices)
        written = utils3d.io.read_ply(temporary)[0]
        if validate_voxel_vertices(written, temporary) != len(vertices):
            raise ValueError(f"invalid temporary voxel product: {temporary}")
        os.replace(temporary, out_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"voxelized": True, "num_voxels": len(vertices)}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--names", nargs="+", default=None, metavar="NAME",
                        help="process only these exact metadata .glb names")

    parser.add_argument("--joint_norm", action="store_true", )

    parser.add_argument("--workers", type=int, default=8)

    add_shard_arguments(parser)

    args = parser.parse_args()
    validate_shard_arguments(args)
    if args.workers <= 0:
        parser.error("--workers must be positive")

    data_root = args.data_root
    metadata, _ = load_stage_metadata(
        data_root, subset=args.subset, names=args.names)

    src_col = "renders150" if not args.joint_norm else "renders150norm"
    tgt_col = "voxelized" if not args.joint_norm else "norm|voxelized"
    cnt_col = "num_voxels" if not args.joint_norm else "norm|num_voxels"

    render_dir = data_root / "renders" / ("150" if not args.joint_norm else "150norm")
    out_dir = data_root / "trellis" / src_col / "voxels"
    out_dir.mkdir(parents=True, exist_ok=True)

    success_list, error_list = [], []
    process_sequence = metadata["name"].str.removesuffix(".glb").to_list()
    process_sequence = process_sequence[args.rank::args.world_size]
    filtered_sequence = []
    for instance in tqdm(process_sequence, desc="Checking completed"):
        out_path = out_dir / f"{instance}.ply"
        if out_path.exists():
            try:
                vertices = utils3d.io.read_ply(out_path)[0]
                num_voxels = validate_voxel_vertices(vertices, out_path)
                success_list.append({
                    "name": f"{instance}.glb", tgt_col: True, cnt_col: num_voxels,
                })
            except Exception:
                tqdm.write(f"  Failed to read existing voxel file, re-processing: {instance}")
                filtered_sequence.append(instance)
        elif render_mesh_path(render_dir / instance).is_file():
            filtered_sequence.append(instance)
        elif args.names:
            error_list.append({"name": f"{instance}.glb", tgt_col: "Missing triangle mesh"})
    process_sequence = filtered_sequence
    print(f"Found {len(process_sequence)} instances to process...")

    if len(process_sequence) == 0:
        success_filepath, error_filepath = write_stage_reports(
            args, data_root, task=tgt_col.replace('|', '_'), column=tgt_col,
            success=success_list, errors=error_list)
        if error_filepath:
            print(f"Saved error report to {error_filepath}")
        print(f"Saved success report to {success_filepath}")
        return

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for instance in process_sequence:
            in_path = render_mesh_path(render_dir / instance)
            out_path = out_dir / f"{instance}.ply"

            futures[executor.submit(_voxelize, in_path, out_path)] = instance

        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Rank {args.rank}/{args.world_size}"):
            instance = futures[future]
            try:
                res = future.result()
                if res["voxelized"]:
                    success_list.append({
                        "name": f"{instance}.glb", tgt_col: True,
                        cnt_col: res["num_voxels"],
                    })
            except Exception as e:
                tqdm.write(f"Error processing {instance}: {e}")
                error_list.append({"name": f"{instance}.glb", tgt_col: str(e)})

    success_filepath, error_filepath = write_stage_reports(
        args, data_root, task=tgt_col.replace('|', '_'), column=tgt_col,
        success=success_list, errors=error_list)
    print(f"Saved success report to {success_filepath}")

    if error_filepath:
        print(f"Saved error report to {error_filepath}")


if __name__ == "__main__":
    main()
