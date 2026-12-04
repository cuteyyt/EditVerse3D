"""Load portable example inputs without model weights or dataset access."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from demo.inputs import EXAMPLES_ROOT, box, read_json, validate_input_files


@dataclass(frozen=True)
class Example:
    label: str
    input_dir: Path
    seed: int
    bounds: np.ndarray

    @property
    def thumbnail(self):
        return self.input_dir / "thumbnail.jpg"

    @property
    def uid(self):
        return self.input_dir.name


def load_examples(root=EXAMPLES_ROOT):
    root = Path(root).resolve()
    entries = read_json(root / "examples.json")
    if not isinstance(entries, list):
        raise ValueError("examples.json must contain a list of examples")
    examples, names = [], set()
    for entry in entries:
        name, label = entry["id"], entry["label"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_]*", name) or name in names:
            raise ValueError("example IDs must be unique directory names")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("each example needs a display label")
        names.add(name)
        case_dir = (root / name).resolve()
        if not case_dir.is_relative_to(root):
            raise ValueError("example inputs must be inside the examples directory")
        if not (case_dir / "thumbnail.jpg").is_file():
            raise FileNotFoundError(case_dir / "thumbnail.jpg")
        seed = entry.get("seed", 42)
        if type(seed) is not int or not 0 <= seed < 2 ** 32:
            raise ValueError("example seeds must be integers in [0, 2**32)")
        requested, _ = validate_input_files(case_dir)
        if requested.get("space", "source") != "source":
            raise ValueError("example edit boxes must use source coordinates")
        bounds = box(requested)
        examples.append(Example(label, case_dir, seed, bounds))
    return examples
