"""Supported data sources and branch names for the active pipeline."""

SUPPORTED_DATASETS = ("partverse", "PartObjaverse-Tiny")
BRANCHES = ("mesh_merged", "mesh_remain", "mesh_isolated")


def require_dataset(value: str) -> str:
    if value not in SUPPORTED_DATASETS:
        choices = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(f"unsupported dataset {value!r}; expected one of: {choices}")
    return value

