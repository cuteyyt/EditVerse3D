"""Central path derivation without imposing local/server storage policy."""

from dataclasses import dataclass
from pathlib import Path

from data_pipeline.datasets import BRANCHES, require_dataset


@dataclass(frozen=True)
class DatasetPaths:
    datasets_root: Path
    dataset: str

    def __post_init__(self) -> None:
        require_dataset(self.dataset)

    @classmethod
    def from_branch(cls, branch_root: Path) -> "DatasetPaths":
        branch_root = branch_root.resolve()
        if branch_root.name not in BRANCHES:
            raise ValueError(f"expected a mesh_* branch root, got {branch_root}")
        return cls(branch_root.parent.parent, branch_root.parent.name)

    @property
    def root(self) -> Path:
        return self.datasets_root / self.dataset

    def branch(self, name: str) -> Path:
        if name not in BRANCHES:
            raise ValueError(f"unsupported data branch {name!r}")
        return self.root / name

    @property
    def merged(self) -> Path:
        return self.branch("mesh_merged")
