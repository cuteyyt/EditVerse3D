import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

import numpy as np
from tqdm import tqdm

from data_pipeline.render_layout import dataset_render, normalization_path, prepare_joint_factors, render_mesh_path
from data_pipeline.runtime import (
    add_shard_arguments, atomic_write_text, load_stage_metadata,
    validate_shard_arguments, write_stage_reports,
)
from data_pipeline.stages.render_common import get_gpu_ids, render_complete
from trellis.utils.random_utils import sphere_hammersley_sequence


def sample_views(num_views):
    yaws = []
    pitchs = []
    offset = (np.random.rand(), np.random.rand())
    for i in range(num_views):
        y, p = sphere_hammersley_sequence(i, num_views, offset, remap=True)
        yaws.append(y)
        pitchs.append(p)

    if num_views == 150:
        radius = [2] * num_views
        fov = [40 / 180 * np.pi] * num_views
    elif num_views == 24:
        fov_min, fov_max = 10, 70
        radius_min = np.sqrt(3) / 2 / np.sin(fov_max / 360 * np.pi)
        radius_max = np.sqrt(3) / 2 / np.sin(fov_min / 360 * np.pi)
        k_min = 1 / radius_max ** 2
        k_max = 1 / radius_min ** 2
        ks = np.random.uniform(k_min, k_max, (num_views,))
        radius = 1 / np.sqrt(ks)
        fov = [2 * np.arcsin(np.sqrt(3) / 2 / r) for r in radius]
    else:
        raise RuntimeError("Invalid num_views")

    return [{'yaw': y, 'pitch': p, 'radius': r, 'fov': f} for y, p, r, f in zip(yaws, pitchs, radius, fov)]


def render_worker(filepath, output_dir, blender_path, render_script_path, nf_path, num_views,
                  resolution, joint_norm, gpu_queue):
    gpu_id = gpu_queue.get()

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        record = output_dir / "transforms.json"
        object_cameras = dataset_render(output_dir)
        if object_cameras and record.exists():
            camera_args = ["--camera_record", str(record.resolve()), "--num_views", str(num_views)]
        else:
            if object_cameras:
                views = sample_views(num_views)
            else:
                views_path = output_dir / "views.json"
                try:
                    views = json.loads(views_path.read_bytes())
                    if not isinstance(views, list) or len(views) != num_views:
                        raise ValueError("Incorrect view count")
                except (OSError, ValueError):
                    views = sample_views(num_views)
                    atomic_write_text(views_path, json.dumps(views, indent=4) + "\n")
            camera_args = ["--views", json.dumps(views)]

        cmd = [
            str(Path(blender_path).expanduser().resolve()), "-b", "-noaudio", "--python-exit-code", "1",
            "-P", str(render_script_path.resolve()),
            "--",
            *camera_args,
            '--object', str(filepath.resolve()),
            '--resolution', str(resolution),
            '--output_folder', str(output_dir.resolve()),
            '--nf_path', str(nf_path.absolute()),
            '--engine', 'CYCLES',
        ]
        if joint_norm:
            cmd.append("--joint_norm")
        if num_views == 150:
            mesh = render_mesh_path(output_dir)
            if not (object_cameras and mesh.is_file() and mesh.stat().st_size):
                cmd += ["--mesh_path", str(mesh.absolute())]
        result = subprocess.run(
            cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Blender exited {result.returncode}: {result.stderr.decode(errors='replace')[-2000:]}"
            )
        if not render_complete(
            output_dir, num_views, joint_norm,
            require_mesh=num_views == 150,
        ):
            raise RuntimeError("Blender exited successfully but the render set is incomplete")
        return True
    finally:
        gpu_queue.put(gpu_id)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--names", nargs="+", default=None, metavar="NAME",
                        help="process only these exact metadata .glb names")

    parser.add_argument("--num_views", type=int, required=True, choices=[24, 150])
    parser.add_argument('--joint_norm', action='store_true', )
    parser.add_argument('--resolution', type=int, default=512, choices=[512, 1024])

    parser.add_argument(
        '--blender_path', type=Path, required=True,
        help="path to the Blender 3.0.1 executable used for rendering",
    )

    add_shard_arguments(parser)

    args = parser.parse_args()
    validate_shard_arguments(args)

    if args.num_views == 24:
        if args.resolution != 1024:
            parser.error("24 views requires 1024 resolution")
    elif args.num_views == 150:
        if args.resolution != 512:
            parser.error("150 views requires 512 resolution")

    data_root = args.data_root
    metadata, _ = load_stage_metadata(data_root, subset=args.subset, names=args.names)

    num_views = args.num_views
    render_dirname = f"{num_views}" if not args.joint_norm else f"{num_views}norm"
    tgt_col = f"renders{render_dirname}"

    raw_dir = data_root / "raw"
    process_sequence = [raw_dir / f"{n}" for n in metadata["name"].to_list()]
    process_sequence = process_sequence[args.rank::args.world_size]

    output_dir = data_root / "renders" / render_dirname

    print("Checking for already completed renders.")
    pending_files = []
    success_list = []
    error_list = []
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as executor:
        futures = {}
        for filepath in process_sequence:
            target_folder = output_dir / filepath.stem
            futures[executor.submit(
                render_complete, folder=target_folder, num_views=num_views,
                joint_norm=args.joint_norm,
                require_mesh=num_views == 150)] = filepath

        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing"):
            filepath = futures[future]
            try:
                complete = future.result()
                if not complete:
                    pending_files.append(filepath)
                else:
                    success_list.append({"name": filepath.name, tgt_col: True})
            except Exception as e:
                tqdm.write(f"Error checking {filepath}: {e}")
                error_list.append({"name": filepath.name, tgt_col: str(e)})
    process_sequence = pending_files

    valid_sequence = []
    if args.joint_norm:
        print("Checking parent object normalization...")
        for filepath in process_sequence:
            object_name = filepath.stem
            try:
                prepare_joint_factors(output_dir / object_name)
                valid_sequence.append(filepath)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                tqdm.write(f"Error preparing joint normalization for {filepath.name}: {exc}")
                error_list.append({"name": filepath.name, tgt_col: str(exc)})
        process_sequence = valid_sequence
    print(f"Found {len(process_sequence)} instances to process...")

    if len(process_sequence) == 0:
        success_filepath, error_filepath = write_stage_reports(
            args, data_root, task=tgt_col, column=tgt_col,
            success=success_list, errors=error_list)
        print(f"Saved success report to {success_filepath}")
        if error_filepath:
            print(f"Saved error report to {error_filepath}")
        return

    gpu_ids = get_gpu_ids()
    num_gpus = len(gpu_ids)
    print(f"Using GPUs {gpu_ids}. Starting workers.")

    gpu_queue = Queue()
    for gpu_id in gpu_ids:
        gpu_queue.put(gpu_id)

    render_script_path = Path(__file__).resolve().parents[1] / "blender" / "render_trellis.py"

    with (ThreadPoolExecutor(max_workers=num_gpus * 2) as executor):
        futures = {}
        for filepath in process_sequence:
            object_name = filepath.stem
            nf_path = normalization_path(output_dir / object_name)

            futures[executor.submit(
                render_worker,
                filepath=filepath,
                output_dir=output_dir / object_name,
                blender_path=args.blender_path,
                render_script_path=render_script_path,
                nf_path=nf_path,
                num_views=num_views,
                resolution=args.resolution,
                joint_norm=args.joint_norm,
                gpu_queue=gpu_queue,
            )] = filepath

        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Rank {args.rank}/{args.world_size}"):
            filepath = futures[future]
            try:
                success = future.result()
                if success:
                    success_list.append({"name": filepath.name, tgt_col: True})
                else:
                    tqdm.write(f"Error processing {filepath}: Unknown error. Please check.")
                    error_list.append({"name": filepath.name, tgt_col: "Unknown error"})
            except Exception as e:
                tqdm.write(f"Error processing {filepath}: {e}")
                error_list.append({"name": filepath.name, tgt_col: str(e)})

    print("All rendering processes have finished.")

    success_filepath, error_filepath = write_stage_reports(
        args, data_root, task=tgt_col, column=tgt_col,
        success=success_list, errors=error_list)
    print(f"Saved success report to {success_filepath}")
    if error_filepath:
        print(f"Saved error report to {error_filepath}")


if __name__ == "__main__":
    main()
