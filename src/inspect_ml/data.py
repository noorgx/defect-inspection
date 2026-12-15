"""MVTec AD layout: <category>/train/good, <category>/test/<defect|good>, <category>/ground_truth/<defect>/<name>_mask.png."""

import pathlib
import random
import shutil
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Sample:
    image: pathlib.Path
    mask: pathlib.Path | None      # None for good parts
    defect: str                    # 'good' or the defect type


def category_dir(root: str | pathlib.Path, category: str) -> pathlib.Path:
    return pathlib.Path(root) / category


def train_good(root, category) -> list[pathlib.Path]:
    return sorted((category_dir(root, category) / "train" / "good").glob("*.png"))


def test_samples(root, category) -> list[Sample]:
    base = category_dir(root, category)
    out = []
    for d in sorted((base / "test").iterdir()):
        for img in sorted(d.glob("*.png")):
            mask = None if d.name == "good" else base / "ground_truth" / d.name / f"{img.stem}_mask.png"
            out.append(Sample(img, mask, d.name))
    return out


def k_shot_folder(root, category, k: int | None, out: pathlib.Path, seed: int = 0) -> pathlib.Path:
    """A copy of the category with only k training images (all test data kept), for Anomalib's Folder datamodule."""
    good = train_good(root, category)
    pick = good if k is None else random.Random(seed).sample(good, k)
    if out.exists():
        shutil.rmtree(out)
    (out / "train").mkdir(parents=True)
    for p in pick:
        shutil.copy(p, out / "train" / p.name)
    return out


def load(path: pathlib.Path, size: int, gray: bool = False) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST if gray else cv2.INTER_AREA)
    return img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def mask_or_empty(s: Sample, size: int) -> np.ndarray:
    return (load(s.mask, size, gray=True) > 127).astype(np.float32) if s.mask else np.zeros((size, size), np.float32)
