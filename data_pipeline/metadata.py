import argparse
import hashlib
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from data_pipeline.datasets import require_dataset
from data_pipeline.runtime import atomic_write_dataframe, pair_instance, publish_file_bundle
from data_pipeline.schema import (
    BRANCH_COLUMNS, BRANCH_ERROR_COLUMNS, IDENTITY_COLUMNS, NUMERIC_COLUMNS,
    normalize_error_records,
)


STATISTICS_GROUPS = (
    ("Geometry Attributes", NUMERIC_COLUMNS),
    ("Renders", (
        "renders24", "renders150",
        "renders150norm",
    )),
    ("Render Checks", (
        "check|renders24",
        "check|renders150", "check|renders150norm",
    )),
    ("Trellis", (
        "voxelized", "enc_ss_latent", "enc_dinov2_feature", "enc_slat_latent",
    )),
    ("Trellis (norm)", (
        "norm|voxelized", "norm|enc_ss_latent", "norm|enc_dinov2_feature",
        "norm|enc_slat_latent",
    )),
)
JOINT_NORM_ROOT_COLUMNS = frozenset({
    "norm|num_voxels", "renders150norm",
})


def joint_norm_eligible_names(
    data_root: Path, metadata: pd.DataFrame,
) -> set[str] | None:
    """Return paired assets whose canonical merged parent still exists."""
    if data_root.name not in {"mesh_remain", "mesh_isolated"}:
        return None
    merged_path = data_root.parent / "mesh_merged" / "metadata.csv"
    merged = pd.read_csv(merged_path, usecols=["name"])
    merged_names = set(merged["name"].astype(str).str.removesuffix(".glb"))
    return set(metadata.loc[
        metadata["name"].map(pair_instance).isin(merged_names), "name"
    ])


def get_file_hash(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def process_single_file(filepath: Path) -> dict:
    try:
        sha256 = get_file_hash(filepath)
        return {
            "name": filepath.name,
            "sha256": sha256,
        }
    except Exception as e:
        return {"name": filepath.name, "error": str(e)}


def build_metadata_from_src(data_root: Path, max_workers=None, desc="Processing"):
    mesh_dir = data_root / "raw"
    if not mesh_dir.exists():
        print(f"Directory not found: {mesh_dir}")
        return

    filepaths = [f for f in mesh_dir.iterdir() if f.suffix == ".glb"]
    print(f"Creating metadata from {mesh_dir} ({len(filepaths)} files found)")

    metadata_path = data_root / "metadata.csv"
    metadata_list = []
    max_workers = max_workers or os.cpu_count()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_file, fp): fp.name for fp in filepaths}

        for future in tqdm(as_completed(futures), total=len(filepaths), desc=desc):
            try:
                result = future.result()
                if "error" in result:
                    tqdm.write("Error processing {}: {}".format(result["name"], result["error"]))
                else:
                    metadata_list.append(result)
            except Exception as e:
                tqdm.write(f"Error processing {futures[future]}: {e}")

    if not metadata_list:
        print("No metadata generated. Exiting.")
        return

    metadata = pd.DataFrame(metadata_list).sort_values(by=["name"])

    duplicates = metadata[metadata.duplicated(subset="sha256", keep=False)]
    if not duplicates.empty:
        print(f"Found {len(duplicates)} duplicate entries. Handling...")

        metadata = metadata.drop_duplicates(subset="sha256", keep="first")

    atomic_write_dataframe(metadata, metadata_path)
    print(f"Successfully saved metadata to {metadata_path} (Total unique objects: {len(metadata)})")


def parse_filename(filepath: Path):
    """Extracts task name, rank, timestamp, and error status from a filename."""
    name = filepath.name
    is_error = name.startswith("error_")
    if is_error:
        name = name[len("error_"):]

    match = re.match(r"(.+)_rank(\d+)_(\d+)\.csv$", name)
    if not match:
        return None, None, None, is_error

    return match.group(1), int(match.group(2)), match.group(3), is_error


def select_rank_reports(
        report_root: Path,
        expected_world_size: int | None = None,
        task_filter: str | None = None,
        run_id_filter: str | None = None,
) -> tuple[list[Path], list[Path]] | None:
    """Select one exact, complete rank-report set."""
    csv_files = list(report_root.glob("*rank*.csv"))
    if not csv_files:
        print("No new rank files found to process.")
        return None
    if expected_world_size is None:
        raise ValueError(
            "CRITICAL: --expected-world-size is required when merging rank reports; "
            "max(observed_rank)+1 cannot detect missing terminal ranks")

    if (task_filter is None) != (run_id_filter is None):
        raise ValueError("task and report-id filters must be provided together")
    if run_id_filter is not None and not run_id_filter.isdigit():
        raise ValueError("report id must contain digits only")

    tasks = set()
    parsed_files = []

    for f in csv_files:
        task, rank, ts, is_error = parse_filename(f)
        if task is None:
            continue
        if task_filter is not None and (task != task_filter or ts != run_id_filter):
            continue
        tasks.add(task)
        parsed_files.append((f, task, rank, ts, is_error))

    if len(tasks) > 1:
        raise ValueError(f"CRITICAL: Found files for multiple tasks: {tasks}. Process one task at a time.")
    if not tasks:
        if task_filter is not None:
            raise FileNotFoundError(
                f"no rank reports found for task={task_filter!r}, report_id={run_id_filter!r}"
            )
        return None

    current_task = tasks.pop()
    print(f"\nFound batch files for the task: {current_task}")

    run_ids = {run_id for _, _, _, run_id, _ in parsed_files}
    if len(run_ids) != 1:
        raise ValueError(
            "CRITICAL: Rank reports mix launch ids: "
            + ", ".join(sorted(map(str, run_ids)))
        )
    current_run_id = run_ids.pop()
    print(f"Report launch id: {current_run_id}")

    success_files = []
    error_files = []
    success_ranks = set()
    error_ranks = set()

    # 1. Separate files and enforce duplicate check
    for f, t, r, ts, is_err in parsed_files:
        if not is_err:
            if r in success_ranks:
                raise ValueError(f"CRITICAL: Duplicate success rank found! Rank {r} has multiple files.")
            success_ranks.add(r)
            success_files.append(f)
        else:
            if r in error_ranks:
                raise ValueError(f"CRITICAL: Duplicate error rank found! Rank {r} has multiple files.")
            error_ranks.add(r)
            error_files.append(f)

    # 2. Strict Consistency Checks
    expected_ranks = set(range(expected_world_size))
    if success_ranks != expected_ranks:
        missing = sorted(expected_ranks - success_ranks)
        extra = sorted(success_ranks - expected_ranks)
        raise ValueError(
            f"CRITICAL: Success-rank coverage does not match expected world size "
            f"{expected_world_size}. Missing={missing}, extra={extra}")

    invalid_error_ranks = error_ranks - expected_ranks
    if invalid_error_ranks:
        raise ValueError(
            f"CRITICAL: Error reports contain ranks outside [0, {expected_world_size}): "
            f"{sorted(invalid_error_ranks)}"
        )
    return success_files, error_files


def merge_split_records(
        dataset_root: Path,
        expected_world_size: int | None,
        report_id: str | None,
) -> None:
    """Publish the canonical split error ledger from one exact report set."""
    require_dataset(dataset_root.name)
    selected = select_rank_reports(
        dataset_root / "split_reports",
        expected_world_size=expected_world_size,
        task_filter="split",
        run_id_filter=report_id,
    )
    output_path = dataset_root / "mesh_merged" / "error_split.csv"
    if selected is None:
        if output_path.is_file():
            return
        raise FileNotFoundError(f"split reports and canonical output are missing: {dataset_root}")
    success_files, error_files = selected

    success_frames = [pd.read_csv(path) for path in success_files]
    for path, frame in zip(success_files, success_frames):
        allowed_headers = (["name", "split"], ["name", "split", "num_labels"])
        if (
            list(frame.columns) not in allowed_headers
            or (not frame.empty and "num_labels" not in frame)
        ):
            raise ValueError(f"invalid split success report header: {path}")
        split_values = frame["split"]
        if (
            frame["name"].isna().any()
            or split_values.isna().any()
            or (not frame.empty and not pd.api.types.is_bool_dtype(split_values.dtype))
            or (not frame.empty and not split_values.all())
        ):
            raise ValueError(f"invalid split success report rows: {path}")
    success = pd.concat(success_frames, ignore_index=True)
    if success["name"].duplicated().any():
        raise ValueError("split success reports contain duplicate names")

    error_frames = [pd.read_csv(path) for path in error_files]
    for path, frame in zip(error_files, error_frames):
        if list(frame.columns) != ["name", "split"]:
            raise ValueError(f"invalid split error report header: {path}")
        if frame[["name", "split"]].isna().any().any():
            raise ValueError(f"invalid split error report rows: {path}")
    errors = (
        pd.concat(error_frames, ignore_index=True)
        if error_frames else pd.DataFrame(columns=["name", "split"])
    )
    if errors["name"].duplicated().any():
        raise ValueError("split error reports contain duplicate names")
    if success.empty and errors.empty:
        raise ValueError("split report set contains no objects")
    overlap = set(success["name"]) & set(errors["name"])
    if overlap:
        raise ValueError(
            "split reports mark the same objects successful and failed: "
            f"{sorted(overlap)[:20]}"
        )

    report_root = dataset_root / "split_reports"
    require_archive_targets_available(report_root, success_files, error_files)
    error_output = errors.rename(columns={"split": "error"}).sort_values("name")
    atomic_write_dataframe(error_output, output_path)
    archive_batch_records(report_root, success_files, error_files)
    print(
        f"split: success={len(success)} errors={len(errors)} "
        f"path={output_path}"
    )


def merge_batch_records(
        data_root: Path,
        metadata: pd.DataFrame,
        error_master: pd.DataFrame | None,
        expected_world_size: int | None = None,
        task_filter: str | None = None,
        run_id_filter: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[Path], list[Path]]:
    selected = select_rank_reports(
        data_root,
        expected_world_size=expected_world_size,
        task_filter=task_filter,
        run_id_filter=run_id_filter,
    )
    if selected is None:
        return metadata, error_master, [], []
    success_files, error_files = selected

    valid_names = set(metadata["name"])

    successful_names: set[str] = set()
    resolved_error_columns: set[str] = set()

    # 3. Process Success Files (Mapping True/False explicit values)
    if success_files:
        success_frames = [pd.read_csv(f) for f in success_files]
        nonempty_headers = {
            tuple(frame.columns) for frame in success_frames if not frame.empty
        }
        if len(nonempty_headers) > 1:
            raise ValueError(
                f"CRITICAL: Success report headers differ across nonempty ranks: "
                f"{nonempty_headers}"
            )
        canonical_header = (
            set(next(iter(nonempty_headers))) if nonempty_headers
            else set(success_frames[0].columns)
        )
        invalid_empty_headers = {
            tuple(frame.columns) for frame in success_frames
            if frame.empty and not set(frame.columns).issubset(canonical_header)
        }
        if invalid_empty_headers:
            raise ValueError(
                "CRITICAL: Empty success ranks declare unexpected columns: "
                f"{invalid_empty_headers}"
            )
        success_df = pd.concat(success_frames, ignore_index=True)
        if "name" not in success_df.columns:
            raise ValueError("CRITICAL: Success reports must contain a name column")
        if success_df["name"].isna().any() or success_df["name"].duplicated().any():
            raise ValueError("CRITICAL: Success reports contain empty or duplicate names")

        unknown = set(success_df["name"]) - valid_names
        if unknown:
            raise ValueError(f"CRITICAL: Found objects in success files NOT present in metadata.csv: {unknown}")

        # Match completion reports to this branch's preprocessing outputs.
        task_cols = [c for c in success_df.columns if c != "name"]
        if not task_cols:
            raise ValueError("CRITICAL: Success reports contain no output columns")
        allowed_columns = set(BRANCH_COLUMNS[data_root.name])
        unexpected_columns = sorted(set(task_cols) - allowed_columns)
        if unexpected_columns:
            raise ValueError(
                f"CRITICAL: Rank reports contain outputs outside the metadata schema: "
                f"{unexpected_columns}"
            )
        if success_df[task_cols].isna().any().any():
            raise ValueError("CRITICAL: Success reports contain nullable output cells")

        successful_names = set(success_df["name"])
        # Products with a dedicated check retain errors until that check succeeds.
        # The branch schema defines which products have dedicated checks.
        resolved_error_columns = {
            column.removeprefix("check|") for column in task_cols
            if column.startswith("check|")
            or f"check|{column}" not in allowed_columns
        } & BRANCH_ERROR_COLUMNS[data_root.name]

        # Ensure these columns exist in the master metadata table, defaulted to False
        for col in task_cols:
            if col not in metadata.columns:
                values = success_df[col].dropna()
                is_boolean_report = (
                    values.empty
                    or pd.api.types.is_bool_dtype(values.dtype)
                    or values.map(lambda value: isinstance(value, bool)).all()
                )
                if is_boolean_report:
                    metadata[col] = False
                else:
                    metadata[col] = pd.NA

        # Set indices to allow pandas to align rows cleanly
        metadata.set_index("name", inplace=True)
        success_df.set_index("name", inplace=True)

        # Update metadata using the exact True/False values provided by the success files
        metadata.update(success_df[task_cols])
        metadata.reset_index(inplace=True)

        if error_master is not None and resolved_error_columns:
            resolved_names = error_master["name"].isin(successful_names)
            for column in resolved_error_columns & set(error_master.columns):
                error_master.loc[resolved_names, column] = pd.NA

        print(f"Merged successful records for columns: {task_cols}")

    # 4. Process Error Files (Preserving distinct task column errors)
    if error_files:
        error_frames = [pd.read_csv(f) for f in error_files]
        error_headers = {tuple(frame.columns) for frame in error_frames}
        if len(error_headers) != 1:
            raise ValueError(
                f"CRITICAL: Error report headers differ across ranks: {error_headers}"
            )
        error_df = pd.concat(error_frames, ignore_index=True)
        if "name" not in error_df.columns:
            raise ValueError("CRITICAL: Error reports must contain a name column")
        if error_df["name"].isna().any():
            raise ValueError("CRITICAL: Error reports contain empty names")
        if error_df["name"].duplicated().any():
            error_df = error_df.groupby("name", as_index=False, sort=True).first()

        overlap = successful_names & set(error_df["name"])
        if overlap:
            raise ValueError(
                "CRITICAL: Current reports mark the same objects successful and failed: "
                f"{sorted(overlap)[:20]}"
            )

        unknown = set(error_df["name"]) - valid_names
        if unknown:
            raise ValueError(f"CRITICAL: Found objects in error files NOT present in metadata.csv: {unknown}")

        unexpected_error_columns = sorted(
            set(error_df.columns) - {"name"} - BRANCH_ERROR_COLUMNS[data_root.name]
        )
        if unexpected_error_columns:
            raise ValueError(
                "CRITICAL: Error reports contain columns outside the metadata schema: "
                f"{unexpected_error_columns}"
            )

        if error_master is not None:
            error_df.set_index("name", inplace=True)
            error_master.set_index("name", inplace=True)

            error_master = error_df.combine_first(error_master)
            error_master.reset_index(inplace=True)
        else:
            error_master = error_df

        print(f"Merged {len(error_df)} error records into error.csv.")

    return metadata, error_master, success_files, error_files


def _archive_movements(data_root: Path, success_files, error_files):
    succ_dir = data_root / "merged_records" / "success"
    err_dir = data_root / "merged_records" / "error"
    return [
        *((f, succ_dir / f.name) for f in success_files),
        *((f, err_dir / f.name) for f in error_files),
    ]


def require_archive_targets_available(data_root: Path, success_files, error_files) -> None:
    movements = _archive_movements(data_root, success_files, error_files)
    for parent in {target.parent for _, target in movements}:
        parent.mkdir(parents=True, exist_ok=True)
    existing = [target for _, target in movements if target.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite archived rank reports: "
            + ", ".join(map(str, existing))
        )


def archive_batch_records(data_root: Path, success_files, error_files) -> None:
    """Archive reports after commit, rolling back a normal partial move."""
    movements = _archive_movements(data_root, success_files, error_files)
    if not movements:
        return
    require_archive_targets_available(data_root, success_files, error_files)
    moved: list[tuple[Path, Path]] = []
    try:
        for source, target in movements:
            source.replace(target)
            moved.append((source, target))
    except BaseException as exc:
        rollback_errors = []
        for source, target in reversed(moved):
            try:
                target.replace(source)
            except OSError as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        if rollback_errors:
            raise RuntimeError(
                "rank-report archive and rollback failed: "
                + "; ".join(rollback_errors)
            ) from exc
        raise

    print("Batch processing complete. Source files moved to merged_records/.")


def reorder_cols(df, preferred):
    ordered = [c for c in preferred if c in df.columns]
    remaining = [c for c in df.columns if c not in preferred]
    return df[ordered + remaining]


def load_errs(
        metadata: pd.DataFrame,
        error_df: pd.DataFrame | None,
        check_base_cols: set[str]
):
    result = {}
    if error_df is None:
        return result

    rendered_cache = {col: set(metadata.loc[metadata[col] == True, 'name'].values)
                      for col in check_base_cols if col in metadata.columns}
    for col in error_df.columns:
        if col == "name":
            continue
        names = set(error_df[error_df[col].notna()]["name"].values)
        if col in check_base_cols and col in metadata.columns:
            rendered = rendered_cache[col]
            result[col] = names - rendered
            result[f"check|{col}"] = names & rendered
        else:
            result[col] = names

    return result


def _infer_dependencies(col: str) -> list[str]:
    """Check retained products independently of retired PNGs and feature caches."""
    prefix = "norm|" if col.startswith("norm|") else ""
    if col.removeprefix(prefix) in {"enc_dinov2_feature", "enc_ss_latent", "enc_slat_latent"}:
        return [prefix + "voxelized"]
    m = re.match(r'^check\|(.+)$', col)
    if m:
        return [m.group(1)]

    return []


def _stat_denominator_names(
    col: str,
    metadata: pd.DataFrame,
    eligible_names: set[str] | None = None,
) -> set[str]:
    """Return the asset names represented by a statistics denominator."""
    if col.startswith('check|'):
        base = col.split('|', 1)[1]
        if base in metadata.columns:
            return set(metadata.loc[metadata[base] == True, 'name'])
        return set(metadata['name'])
    if eligible_names is not None and (col in JOINT_NORM_ROOT_COLUMNS or col.startswith("norm|")):
        return eligible_names
    return set(metadata['name'])


def _stat_error_names(col: str,
                      metadata: pd.DataFrame,
                      direct_errors: dict[str, set[str]],
                      eligible_names: set[str] | None = None) -> set[str]:
    """Count unresolved task errors within the product denominator."""
    denominator_names = _stat_denominator_names(col, metadata, eligible_names)
    errors = set(direct_errors.get(col, set())) & denominator_names
    # Completed retries and unresolved errors are disjoint in the statistics.
    if col in metadata.columns:
        if pd.api.types.is_bool_dtype(metadata[col]):
            completed = set(metadata.loc[metadata[col] == True, 'name'])
        else:
            completed = set(metadata.loc[metadata[col].notna(), 'name'])
        errors -= completed
    return errors


def format_stats(metadata: pd.DataFrame,
                 error_df: pd.DataFrame | None = None,
                 column_groups=None,
                 eligible_names: set[str] | None = None) -> str:
    # --- Statistics & Dependency Validation ---
    total = len(metadata)
    column_groups = column_groups or []

    non_stat_cols = set(IDENTITY_COLUMNS)
    all_grouped_cols = (
        non_stat_cols
        | {col for _, cols in column_groups for col in cols}
    )

    # Determine which base columns have their errors attributed to check columns
    check_base_cols = set()
    for _, cols in column_groups:
        for c in cols:
            if c.startswith('check|'):
                check_base_cols.add(c.split('|', 1)[1])

    error_names_grouped = load_errs(metadata, error_df, check_base_cols)

    if error_df is None:
        error_cells = 0
        error_assets = 0
    else:
        error_cols = [
            col
            for col in error_df.columns
            if col != 'name'
        ]
        present = error_df[error_cols].notna() if error_cols else pd.DataFrame(index=error_df.index)
        error_cells = int(present.sum().sum())
        # normalize_error_records removes rows with no remaining product error.
        error_assets = int(error_df["name"].dropna().nunique())

    with io.StringIO() as f:
        f.write(f"Assets: {total}  |  Errors: {error_cells} cells across {error_assets} assets\n")
        if eligible_names is not None:
            excluded = total - len(eligible_names)
            f.write(
                f"Joint-norm eligible: {len(eligible_names)} / {total}  "
                f"({excluded} missing canonical merged parent)\n"
            )
        f.write("  +N marks unresolved direct task errors.\n\n")

        for group_name, configured_cols in column_groups:
            f.write(f"[{group_name}]\n")
            for col in configured_cols:
                if col not in metadata.columns:
                    f.write(f"  {col:<48} {'-':>6} {'':>4} / {'-':>6}\n")
                    continue
                if col in NUMERIC_COLUMNS:
                    done = int(metadata[col].notna().sum())
                    denom = len(_stat_denominator_names(col, metadata, eligible_names))
                    f.write(f"  {col:<48} {done:>6} {'':>4} / {denom:>6}\n")
                elif pd.api.types.is_bool_dtype(metadata[col]):
                    done = metadata[col].sum()
                    err = len(_stat_error_names(
                        col, metadata, error_names_grouped, eligible_names,
                    ))
                    denom = len(_stat_denominator_names(col, metadata, eligible_names))
                    err_str = f"+{err}" if err > 0 else "   "
                    f.write(f"  {col:<48} {done:>6} {err_str:>4} / {denom:>6}\n")
                else:
                    raise ValueError(f"Column {col} exists but is not a bool column")
            f.write("\n")

        # Unlisted columns (in metadata but not in any group)
        unlisted = [col for col in metadata.columns if col not in all_grouped_cols]
        if unlisted:
            f.write("[Unlisted]\n")
            for col in unlisted:
                if pd.api.types.is_bool_dtype(metadata[col]):
                    done = metadata[col].sum()
                else:
                    done = metadata[col].notna().sum()
                err = len(_stat_error_names(
                    col, metadata, error_names_grouped, eligible_names,
                ))
                denom = len(_stat_denominator_names(col, metadata, eligible_names))
                err_str = f"+{err}" if err > 0 else "   "
                f.write(f"  {col:<48} {done:>6} {err_str:>4} / {denom:>6}\n")
            f.write("\n")

        # Dependency validation
        f.write("Dependency Validation:\n")
        violations_found = False
        for col in metadata.columns:
            if not pd.api.types.is_bool_dtype(metadata[col]):
                continue
            deps = _infer_dependencies(col)
            if not deps:
                continue
            completed = metadata[metadata[col] == True]
            for dep in deps:
                if dep not in metadata.columns:
                    continue
                bad = completed[completed[dep] != True]
                if len(bad) > 0:
                    msg = f"  {len(bad)} items have {col}=True but {dep}!=True"
                    f.write(msg + "\n")
                    violations_found = True
        if not violations_found:
            f.write("  All checks passed.\n")
        return f.getvalue()


def publish_control_files(
    data_root: Path,
    metadata: pd.DataFrame,
    error_df: pd.DataFrame | None,
) -> None:
    """Publish the metadata and error control files."""
    payloads: dict[Path, bytes] = {}
    if error_df is not None:
        payloads[data_root / "error.csv"] = error_df.to_csv(index=False).encode("utf-8")
    # metadata is the commit point and is replaced last.
    payloads[data_root / "metadata.csv"] = metadata.to_csv(index=False).encode("utf-8")
    publish_file_bundle(payloads)


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init-only", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--merge-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--expected-world-size", type=int, default=None,
        help="Require success reports for every rank in [0, W); mandatory when rank reports exist")
    parser.add_argument("--task", default=None,
                        help="merge only this exact report task (requires --report-id)")
    parser.add_argument("--report-id", default=None,
                        help="merge only this numeric launch id (requires --task)")
    args = parser.parse_args()
    if args.expected_world_size is not None and args.expected_world_size <= 0:
        parser.error("--expected-world-size must be positive")
    if (args.task is None) != (args.report_id is None):
        parser.error("--task and --report-id must be provided together")
    if args.report_id is not None and not args.report_id.isdigit():
        parser.error("--report-id must contain digits only")
    if args.init_only and args.task is not None:
        parser.error("report filters are not valid with metadata initialization")
    return args


def main():
    args = parse()

    data_root = args.data_root
    data_root.mkdir(parents=True, exist_ok=True)

    if args.merge_only and args.task == "split":
        merge_split_records(data_root, args.expected_world_size, args.report_id)
        return

    metadata_path = data_root / "metadata.csv"
    error_path = data_root / "error.csv"

    if args.init_only and metadata_path.exists():
        raise FileExistsError(f"metadata already exists: {metadata_path}")
    if args.merge_only and not metadata_path.exists():
        raise FileNotFoundError(f"metadata must be initialized before merging: {metadata_path}")

    if not metadata_path.exists():
        print(f"Build metadata from {data_root}")
        build_metadata_from_src(data_root)
    else:
        print(f"Read metadata from {metadata_path}")
    metadata = pd.read_csv(metadata_path)

    if not error_path.exists():
        error_df = None
    else:
        error_df = pd.read_csv(error_path)
        print(f"Read error from {error_path}")

    if args.init_only:
        success_files, error_files = [], []
    else:
        metadata, error_df, success_files, error_files = merge_batch_records(
            data_root, metadata, error_df,
            expected_world_size=args.expected_world_size,
            task_filter=args.task,
            run_id_filter=args.report_id,
        )

    allowed_columns = BRANCH_COLUMNS[data_root.name]
    metadata.drop(
        columns=[column for column in metadata.columns if column not in allowed_columns],
        errors="ignore",
        inplace=True,
    )
    eligible_names = joint_norm_eligible_names(data_root, metadata)
    if error_df is not None:
        error_df = normalize_error_records(data_root, error_df, eligible_names)
        unknown_error_names = set(error_df["name"]) - set(metadata["name"])
        if unknown_error_names:
            raise ValueError(
                "error.csv contains names outside metadata.csv: "
                f"{sorted(unknown_error_names)[:20]}"
            )

    metadata = reorder_cols(metadata, allowed_columns)
    if error_df is not None:
        error_df = reorder_cols(error_df, allowed_columns)
    require_archive_targets_available(data_root, success_files, error_files)
    statistics = format_stats(
        metadata, error_df, STATISTICS_GROUPS,
        eligible_names=eligible_names,
    )
    publish_control_files(data_root, metadata, error_df)
    print(statistics)
    archive_batch_records(data_root, success_files, error_files)


if __name__ == '__main__':
    main()
