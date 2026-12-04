import os
from abc import abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import *

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_pipeline.schema import BRANCH_COLUMNS, normalize_error_records
from trellis.utils.custom import preprocess_cond_image


# Bound resampling when a candidate cannot produce a valid training sample.
_GETITEM_MAX_RETRIES = 20


def metadata_value_map(instances, metadata, column):
    """Map root-qualified instances to their aligned metadata values."""
    if len(instances) != len(metadata):
        raise ValueError("instances/metadata length mismatch")
    return {key: value for key, value in zip(instances, metadata[column].values)}


class StandardDatasetBase(Dataset):
    """
    Base class for standard datasets.

    Args:
        roots (str): paths to the dataset
    """

    def __init__(self,
                 roots: str,
                 subset: Optional[int] = None,
                 exclude_error: bool = True,
                 ):
        super().__init__()
        self.roots = roots.split(',')
        self.instances = []
        self.metadata = pd.DataFrame()
        self.exclude_error = exclude_error

        self._stats = defaultdict(dict)
        for root in self.roots:
            key = Path(*Path(root).parts[-2:])
            self._stats[key] = {}
            metadata = pd.read_csv(os.path.join(root, 'metadata.csv'))
            self._stats[key]['Total'] = len(metadata)

            if exclude_error:
                error_path = os.path.join(root, 'error.csv')
                if os.path.exists(error_path):
                    error_df = pd.read_csv(error_path)
                    if Path(root).name in BRANCH_COLUMNS:
                        error_df = normalize_error_records(Path(root), error_df)
                    error_names = set(error_df['name'].values)
                    before = len(metadata)
                    metadata = metadata[~metadata['name'].isin(error_names)]
                    self._stats[key]['Excluded by error.csv'] = before - len(metadata)

            metadata, stats = self.filter_metadata(metadata)
            self._stats[key].update(stats)

            instances = metadata['name'].str.removesuffix('.glb').to_list()

            if subset is not None:
                instances = instances[:subset]
                metadata = metadata.head(subset)
                self._stats[key]['Subset'] = len(instances)

            self.instances.extend([(root, sha256) for sha256 in instances])
            metadata.index = instances
            self.metadata = pd.concat([self.metadata, metadata])

    @abstractmethod
    def filter_metadata(self, metadata: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        pass

    @abstractmethod
    def get_instance(self, root: str, instance: str) -> Dict[str, Any]:
        pass

    def __len__(self):
        return len(self.instances)

    def _getitem_with_retry(self, load_fn, index):
        """Load an index, with bounded resampling for invalid training inputs."""
        idx = index
        last_exc = None
        for attempt in range(_GETITEM_MAX_RETRIES + 1):
            try:
                return load_fn(idx)
            except Exception as e:
                last_exc = e
                print(f"[{type(self).__name__}] __getitem__ idx={idx} failed "
                      f"(attempt {attempt + 1}/{_GETITEM_MAX_RETRIES + 1}): {e!r}")
                idx = np.random.randint(0, len(self))
        raise RuntimeError(
            f"[{type(self).__name__}] __getitem__ failed {_GETITEM_MAX_RETRIES + 1} times; "
            f"likely systematic data corruption. Last error: {last_exc!r}") from last_exc

    def __getitem__(self, index) -> Dict[str, Any]:
        def _load(i):
            root, instance = self.instances[i]
            return self.get_instance(root, instance)
        return self._getitem_with_retry(_load, index)

    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Total instances: {len(self)}')
        lines.append(f'  - Sources:')
        for key, stats in self._stats.items():
            lines.append(f'    - {key}:')
            for k, v in stats.items():
                lines.append(f'      - {k}: {v}')
        return '\n'.join(lines)


def crop_resize_image(image: Image.Image, image_size: int) -> torch.Tensor:
    """Apply TRELLIS's alpha-bbox crop, 1.2x dilation, resize, and alpha-multiplied RGB."""
    return preprocess_cond_image(image, image_size)[0]
