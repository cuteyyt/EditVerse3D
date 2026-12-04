import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data_pipeline.schema import normalize_error_records

from .components import crop_resize_image


def to_base_name(name: str) -> str:
    """Remove the optional .glb suffix and final edit-label segment.

    Example: object_with_underscores_3.glb -> object_with_underscores.
    Input must be an edit-pair name; an already unpaired object name is not
    a supported input, since its final underscore segment would also be removed.
    """
    return name.removesuffix('.glb').rsplit('_', 1)[0]


def load_branch_metadata(root, branch_name, required_flags, exclude_error, stats):
    """Read branch metadata.csv, filter by flags + error.csv, mutate stats in place.
    Returns (df, branch_root)."""
    branch_root = Path(root).parent / branch_name
    key = Path(*branch_root.parts[-2:])
    df = pd.read_csv(branch_root / 'metadata.csv')
    stats[key]['Total'] = len(df)
    for flag in required_flags:
        df = df[df[flag]]
        stats[key][f'With {flag}'] = len(df)
    if exclude_error:
        err_path = branch_root / 'error.csv'
        if err_path.exists():
            errors = normalize_error_records(branch_root, pd.read_csv(err_path))
            err = set(errors['name'].values)
            before = len(df)
            df = df[~df['name'].isin(err)]
            stats[key]['Excluded by error.csv'] = before - len(df)
    return df, branch_root


def build_data_pairs(instances, branch_data, edit_pair):
    """Pair merged objects with eligible remaining meshes and isolated parts.

    Lookups stay within each dataset root, including when roots share object IDs.
    """
    # Per-root base_name -> [remain_name, ...] map (never shared across roots).
    remain_maps = {}
    for root, data in branch_data.items():
        rmap = defaultdict(list)
        for n in data['remain']['name'].str.removesuffix('.glb'):
            rmap[to_base_name(n)].append(n)
        remain_maps[root] = rmap

    pairs = []
    for root, inst in instances:
        bp = branch_data[root]
        joint = [name for name in remain_maps[root].get(inst, []) if name in bp['iso_set']]
        if not joint:
            continue

        base = {'root': root, 'root_remain': bp['remain_path'],
                'root_iso': bp['iso_path'], 'inst': inst}

        if edit_pair == 'iter':
            pairs.extend({**base, 'remain_name': n} for n in joint)
        elif edit_pair == 'random':
            pairs.append({**base, 'remain_name': random.choice(joint)})
        else:
            raise NotImplementedError(f"edit_pair={edit_pair}")
    return pairs


def load_cond_image(root, instance, image_size):
    """Load a random 24-view reference and return its cropped tensor and view ID."""
    image_root = Path(root) / 'renders' / '24' / instance
    with open(image_root / 'transforms.json') as f:
        meta = json.load(f)
    view = np.random.randint(0, len(meta['frames']))
    frame = meta['frames'][view]
    with Image.open(image_root / frame['file_path']) as image:
        image_t = crop_resize_image(image, image_size)
    return image_t, view
