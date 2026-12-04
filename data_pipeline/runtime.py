"""Shared correctness primitives for preprocessing stages.

The helpers in this module deliberately avoid product-specific policy.  They
standardize shard validation, metadata filtering, and durable rank reports so
individual producers cannot silently disagree on those mechanics.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


def add_shard_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument(
        "--report_id", type=str, default=None,
        help="shared numeric launch id; use the same value on every rank",
    )


def validate_shard_arguments(args: argparse.Namespace) -> None:
    validate_shard(args.world_size, args.rank)
    value = getattr(args, "report_id", None)
    if args.world_size > 1 and hasattr(args, "report_id") and value is None:
        raise ValueError("--report_id is required when world_size > 1")
    if value is not None:
        report_id(value)


def validate_shard(world_size: int, rank: int) -> None:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")


def require_columns(frame: pd.DataFrame, columns: Iterable[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} lacks required columns: {missing}")


def true_mask(frame: pd.DataFrame, column: str, source: Path) -> pd.Series:
    """Return a strict boolean mask; strings and missing values fail closed."""
    require_columns(frame, [column], source)
    values = frame[column]
    if not pd.api.types.is_bool_dtype(values.dtype) or values.isna().any():
        raise ValueError(
            f"{source} column {column!r} must be a non-null boolean column; "
            f"dtype={values.dtype} nulls={int(values.isna().sum())}"
        )
    return values


def filter_true(frame: pd.DataFrame, columns: Sequence[str], source: Path) -> pd.DataFrame:
    selected = frame
    for column in columns:
        selected = selected.loc[true_mask(selected, column, source)]
    return selected


def pair_instance(name: str) -> str:
    stem = str(name).removesuffix(".glb")
    try:
        instance, label = stem.rsplit("_", 1)
        int(label)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"edit-pair name must end in an integer label: {name!r}") from exc
    if not instance:
        raise ValueError(f"edit-pair name has an empty instance prefix: {name!r}")
    return instance


def apply_subset(frame: pd.DataFrame, data_root: Path, subset: int | None) -> pd.DataFrame:
    if subset is None:
        return frame
    if subset <= 0:
        raise ValueError("subset must be positive")
    if data_root.name == "mesh_merged":
        return frame.head(subset)
    merged_path = data_root.parent / "mesh_merged" / "metadata.csv"
    merged = pd.read_csv(merged_path)
    require_columns(merged, ["name"], merged_path)
    merged_names = set(merged.head(subset)["name"].astype(str).str.removesuffix(".glb"))
    instances = frame["name"].map(pair_instance)
    return frame.loc[instances.isin(merged_names)]


def load_stage_metadata(
    data_root: Path,
    *,
    subset: int | None = None,
    names: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, Path]:
    path = data_root / "metadata.csv"
    frame = pd.read_csv(path)
    require_columns(frame, ["name"], path)
    if frame["name"].isna().any() or frame["name"].duplicated().any():
        raise ValueError(f"{path} contains empty or duplicate names")
    if names is not None:
        if subset is not None:
            raise ValueError("--names and --subset cannot be combined")
        requested = tuple(names)
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("--names must be nonempty and unique")
        if any(Path(name).name != name or not name.endswith(".glb") for name in requested):
            raise ValueError("--names requires exact metadata .glb names")
        unknown = sorted(set(requested) - set(frame["name"]))
        if unknown:
            raise ValueError(f"{path} does not contain requested names: {unknown}")
        frame = frame.loc[frame["name"].isin(requested)]
    return apply_subset(frame, data_root, subset).copy(), path


def publish_file_bundle(files: Mapping[Path, bytes]) -> None:
    """Stage all files, then atomically replace each destination with rollback."""
    paths = list(files)
    invalid = [
        path for path in paths
        if path.is_symlink() or (path.exists() and not path.is_file())
    ]
    if invalid:
        raise ValueError(
            "bundle targets must be regular files: " + ", ".join(map(str, invalid))
        )

    staged: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for path, payload in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".bundle.tmp", dir=path.parent
            )
            temporary = Path(temporary_name)
            staged[path] = temporary
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())

        for path, temporary in staged.items():
            if path.exists():
                fd, backup_name = tempfile.mkstemp(
                    prefix=f".{path.name}.", suffix=".bundle.bak", dir=path.parent
                )
                os.close(fd)
                backup = Path(backup_name)
                os.replace(path, backup)
                backups[path] = backup
            os.replace(temporary, path)
            published.append(path)
            os.chmod(path, 0o644)
    except BaseException:
        for path in reversed(paths):
            backup = backups.get(path)
            if backup is not None and backup.exists():
                os.replace(backup, path)
            elif path in published:
                path.unlink(missing_ok=True)
        raise
    else:
        for backup in backups.values():
            backup.unlink(missing_ok=True)
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def atomic_write_dataframe(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_savez_compressed(path: Path, **arrays: object) -> None:
    """Write one NumPy archive durably without exposing a partial final file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp.npz", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def report_id(value: str | None = None) -> str:
    result = value or datetime.now().strftime("%Y%m%d%H%M%S")
    if not result.isdigit():
        raise ValueError("report id must contain digits only")
    return result


def write_rank_reports(
    root: Path,
    *,
    task: str,
    column: str,
    rank: int,
    success: Iterable[Mapping[str, object]],
    errors: Iterable[Mapping[str, object]] = (),
    error_column: str | None = None,
    run_id: str | None = None,
) -> tuple[Path, Path | None]:
    """Replace a rank's reports, publishing its success receipt last."""
    if not task or any(char in task for char in "/\\"):
        raise ValueError(f"invalid report task: {task!r}")
    if rank < 0:
        raise ValueError("report rank must be non-negative")
    current_id = report_id(run_id)
    success_rows = list(success)
    error_rows = list(errors)
    success_frame = pd.DataFrame(success_rows)
    if success_frame.empty:
        success_frame = pd.DataFrame(columns=["name", column])
    require_columns(success_frame, ["name", column], root / f"<{task}-success>")
    success_frame = success_frame[
        ["name", column, *sorted(set(success_frame.columns) - {"name", column})]
    ]
    if success_frame["name"].isna().any() or success_frame["name"].duplicated().any():
        raise ValueError(f"empty or duplicate names in success report for {task}")
    if not success_frame.empty:
        values = success_frame[column]
        if (
            not pd.api.types.is_bool_dtype(values.dtype)
            or values.isna().any()
            or not values.all()
        ):
            raise ValueError(
                f"success report column {column!r} must contain only boolean True"
            )
    success_path = root / f"{task}_rank{rank}_{current_id}.csv"
    error_path = root / f"error_{task}_rank{rank}_{current_id}.csv"
    if error_rows:
        error_column = error_column or column
        error_frame = pd.DataFrame(error_rows)
        require_columns(error_frame, ["name", error_column], root / f"<{task}-error>")
        if error_frame["name"].isna().any() or error_frame[error_column].isna().any():
            raise ValueError(f"error report for {task} contains empty names or errors")
        error_frame = error_frame[
            ["name", error_column, *sorted(set(error_frame.columns) - {"name", error_column})]
        ]
        if error_frame["name"].duplicated().any():
            # Multiple per-view failures are collapsed into one global item exclusion.
            error_frame = error_frame.groupby("name", as_index=False, sort=True).agg(
                {error_column: lambda values: "; ".join(map(str, values))}
            )
    # Validate both frames before replacing anything. A prior success receipt must
    # not advertise completion while the same rank's error report is being replaced.
    success_path.unlink(missing_ok=True)
    if error_rows:
        atomic_write_dataframe(error_frame, error_path)
    else:
        error_path.unlink(missing_ok=True)
    atomic_write_dataframe(success_frame, success_path)
    return success_path, error_path if error_rows else None


def write_stage_reports(
    args: argparse.Namespace,
    root: Path,
    *,
    task: str,
    column: str,
    success: Iterable[Mapping[str, object]],
    errors: Iterable[Mapping[str, object]] = (),
    error_column: str | None = None,
) -> tuple[Path, Path | None]:
    return write_rank_reports(
        root,
        task=task,
        column=column,
        rank=args.rank,
        success=success,
        errors=errors,
        error_column=error_column,
        run_id=getattr(args, "report_id", None),
    )
