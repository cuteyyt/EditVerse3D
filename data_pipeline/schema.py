"""Metadata fields and error records used by the release preprocessing branches."""

from pathlib import Path

import pandas as pd


IDENTITY_COLUMNS = ("name", "sha256")
NUMERIC_COLUMNS = ("num_voxels", "norm|num_voxels")
ENCODING_COLUMNS = (
    "voxelized", "enc_dinov2_feature", "enc_ss_latent", "enc_slat_latent",
)
BRANCH_COLUMNS = {
    "mesh_merged": (
        *IDENTITY_COLUMNS, "num_voxels", "renders150", "check|renders150",
        *ENCODING_COLUMNS,
    ),
    "mesh_remain": (
        *IDENTITY_COLUMNS, "norm|num_voxels", "renders150norm", "check|renders150norm",
        *(f"norm|{column}" for column in ENCODING_COLUMNS),
    ),
    "mesh_isolated": (
        *IDENTITY_COLUMNS, "norm|num_voxels", "renders24", "renders150norm",
        "check|renders24", "check|renders150norm", "norm|voxelized",
    ),
}
BRANCH_ERROR_COLUMNS = {
    branch: frozenset(column for column in columns
                      if column not in (*IDENTITY_COLUMNS, *NUMERIC_COLUMNS)
                      and not column.startswith("check|"))
    for branch, columns in BRANCH_COLUMNS.items()
}


def normalize_error_records(
    data_root: Path,
    error_df: pd.DataFrame,
    eligible_names: set[str] | None = None,
) -> pd.DataFrame:
    """Keep unresolved errors for tasks used by this preprocessing branch."""
    if "name" not in error_df.columns:
        raise ValueError(f"{data_root / 'error.csv'} has no 'name' column")
    if error_df["name"].isna().any() or error_df["name"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{data_root / 'error.csv'} contains empty names")

    error_columns = BRANCH_ERROR_COLUMNS[data_root.name]
    frame = error_df[[column for column in error_df.columns
                      if column == "name" or column in error_columns]].copy()
    value_columns = [column for column in frame.columns if column != "name"]
    if value_columns:
        frame[value_columns] = frame[value_columns].replace(r"^\s*$", pd.NA, regex=True)
        if eligible_names is not None:
            ineligible = ~frame["name"].isin(eligible_names)
            joint_columns = [column for column in value_columns
                             if column == "renders150norm" or column.startswith("norm|")]
            frame.loc[ineligible, joint_columns] = pd.NA
        # Combine nonempty product errors for each object.
        frame = frame.groupby("name", as_index=False, sort=True).first()
        frame = frame.loc[frame[value_columns].notna().any(axis=1)]
    else:
        frame = frame.iloc[0:0]
    return frame.reset_index(drop=True)
