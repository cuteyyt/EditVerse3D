import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from data_pipeline.runtime import (
    add_shard_arguments,
    filter_true,
    load_stage_metadata,
    true_mask,
    validate_shard_arguments,
    write_stage_reports,
)
from data_pipeline.stages.render_common import render_complete


def _content_check_pil(file_path, folder_name, expected_resolution):
    """Return (folder_name, reason) for invalid size, corruption or empty content.

    Check size before decoding. RGBA content fails when alpha is entirely zero;
    RGB and grayscale content fail when every pixel is black.
    """
    try:
        with Image.open(file_path) as img:
            if expected_resolution and img.size != expected_resolution:
                return folder_name, f"Resolution mismatch found: {file_path.name} is {img.size} (Expected {expected_resolution})"
            extrema = img.getextrema()
            if img.mode == "RGBA":
                if extrema[3][1] == 0:
                    return folder_name, f"Transparent image found: {file_path.name}"
            elif img.mode == "RGB":
                if all(isinstance(c, tuple) and c[1] == 0 for c in extrema):
                    return folder_name, f"Black image found: {file_path.name}"
            elif img.mode == "L":
                if extrema[1] == 0:
                    return folder_name, f"Black image found: {file_path.name}"
    except (IOError, OSError) as e:
        return folder_name, f"Corrupted image found: {file_path.name} ({e})"
    except Exception as e:
        return folder_name, f"Error processing image: {file_path.name} ({e})"
    return None


def _content_check_cv2(file_path, folder_name, expected_resolution):
    """Check rendered PNGs with OpenCV's thread-friendly decoder.

    For render-produced RGBA, RGB and grayscale images, apply the same content
    criteria as Pillow. OpenCV always decodes before checking image size;
    palette and LA source images are outside this render contract.
    """
    import cv2
    try:
        arr = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
    except Exception as e:
        return folder_name, f"Error processing image: {file_path.name} ({e})"
    if arr is None:
        return folder_name, f"Corrupted image found: {file_path.name} (cv2 returned None)"
    h, w = arr.shape[0], arr.shape[1]
    if expected_resolution and (w, h) != expected_resolution:
        return folder_name, f"Resolution mismatch found: {file_path.name} is {(w, h)} (Expected {expected_resolution})"
    if arr.ndim == 3 and arr.shape[2] == 4:
        if int(arr[..., 3].max()) == 0:
            return folder_name, f"Transparent image found: {file_path.name}"
    elif arr.ndim == 3 and arr.shape[2] == 3:
        if int(arr.max()) == 0:
            return folder_name, f"Black image found: {file_path.name}"
    elif arr.ndim == 2:
        if int(arr.max()) == 0:
            return folder_name, f"Black image found: {file_path.name}"
    return None


def check_render_folder(folder_path, expected_count, expected_resolution=None, joint_norm=False, decoder="pil"):
    try:
        if not render_complete(
            folder_path,
            expected_count,
            joint_norm,
            require_mesh=expected_count == 150,
        ):
            return folder_path.name, "render structural contract is incomplete"
        img_files = [f for f in folder_path.iterdir() if f.suffix == ".png"]
        content_check = _content_check_cv2 if decoder == "cv2" else _content_check_pil
        for file_path in img_files:
            res = content_check(file_path, folder_path.name, expected_resolution)
            if res is not None:
                return res

        return None
    except Exception as e:
        return folder_path.name, f"Unexpected error scanning folder: {e}"


def filter_pending(metadata, metadata_path, error_path, src_col):
    check_col = f"check|{src_col}"
    if check_col in metadata.columns:
        metadata = metadata.loc[~true_mask(metadata, check_col, metadata_path)]
    if error_path.exists():
        errors = pd.read_csv(error_path)
        if src_col in errors.columns:
            terminal = set(errors.loc[errors[src_col].notna(), "name"])
            metadata = metadata.loc[~metadata["name"].isin(terminal)]
    return metadata


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--names", nargs="+", default=None, metavar="NAME",
                        help="process only these exact metadata .glb names")

    parser.add_argument("--num_views", type=int, required=True, choices=[24, 150])
    parser.add_argument("--resolution", type=int, default=None, choices=[512, 1024])
    parser.add_argument("--joint_norm", action="store_true")
    parser.add_argument("--pending-only", action="store_true",
                        help="validate only unresolved checks without a same-product error")

    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--decoder", type=str, default="cv2", choices=["pil", "cv2"],
                        help="PNG content decoder: cv2 requires opencv-python-headless; pil uses Pillow")
    add_shard_arguments(parser)

    args = parser.parse_args()
    validate_shard_arguments(args)

    if args.num_views == 24:
        if args.resolution != 1024:
            parser.error("24 views requires 1024 resolution")
    elif args.num_views == 150:
        if args.resolution != 512:
            parser.error(f"{args.num_views} views requires 512 resolution")

    data_root = args.data_root
    metadata, metadata_path = load_stage_metadata(
        data_root, subset=args.subset, names=args.names)

    num_views = args.num_views
    render_dirname = f"{num_views}" if not args.joint_norm else f"{num_views}norm"
    render_dir = data_root / "renders" / render_dirname

    src_col = f"renders{render_dirname}"
    metadata = filter_true(metadata, [src_col], metadata_path)
    if args.pending_only:
        metadata = filter_pending(
            metadata, metadata_path, data_root / "error.csv", src_col)
    metadata["name"] = metadata["name"].str.removesuffix(".glb")
    process_sequence = [render_dir / str(n) for n in metadata["name"].to_list()]
    process_sequence = process_sequence[args.rank::args.world_size]
    print(f"Found {len(process_sequence)} instances to process...")

    expected_count = args.num_views
    expected_resolution = (args.resolution, args.resolution)

    success_list, error_list = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for d in process_sequence:
            futures[executor.submit(
                check_render_folder,
                folder_path=d,
                expected_count=expected_count,
                expected_resolution=expected_resolution,
                joint_norm=args.joint_norm,
                decoder=args.decoder)] = d.name

        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Rank {args.rank}/{args.world_size}"):
            instance = futures[future]
            try:
                result = future.result()
                if result is not None:
                    name, reason = result
                    error_list.append({"name": f"{name}.glb", src_col: reason})
                else:
                    success_list.append({"name": f"{instance}.glb", f"check|{src_col}": True})
            except Exception as e:
                tqdm.write(f"Error scanning folder {futures[future]}: {e}")
                error_list.append({
                    "name": f"{futures[future]}.glb",
                    src_col: f"validator worker failed: {e}",
                })

    success_filepath, error_filepath = write_stage_reports(
        args, data_root,
        task=src_col,
        column=f"check|{src_col}",
        error_column=src_col,
        success=success_list,
        errors=error_list,
    )
    print(f"Saved success report to {success_filepath}")

    if not error_list:
        print("\n✅ All folders are perfectly intact, fully rendered, and contain valid content!")
    else:
        print(f"\n❌ Found {len(error_list)} problematic folders:\n")
        for item in error_list:
            print(f"  - {item['name']}: {item[src_col]}")

        print(f"Saved error report to {error_filepath}")


if __name__ == "__main__":
    main()
