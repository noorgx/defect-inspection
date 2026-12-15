"""CPU smoke test of the real Anomalib pipeline (inspect_ml.anomaly.run) on generated images: 10 plain parts for training,
parts with a dark scratch as defects. Proves the Folder wiring, PatchCore fit/test and the metrics keys; no dataset needed."""

import pathlib

import cv2
import numpy as np
import pytest

anomalib = pytest.importorskip("anomalib")


def make(root: pathlib.Path):
    rng = np.random.default_rng(0)
    cat = root / "widget"
    for d in ("train/good", "test/good", "test/scratch", "ground_truth/scratch"):
        (cat / d).mkdir(parents=True)
    def part():
        img = np.full((128, 128, 3), 170, np.uint8)
        cv2.circle(img, (64, 64), 40, (120, 140, 160), -1)
        return np.clip(img.astype(int) + rng.integers(-6, 6, img.shape), 0, 255).astype(np.uint8)
    for i in range(10):
        cv2.imwrite(str(cat / f"train/good/{i:03d}.png"), part())
    for i in range(5):
        cv2.imwrite(str(cat / f"test/good/{i:03d}.png"), part())
        img, m = part(), np.zeros((128, 128), np.uint8)
        cv2.line(img, (40, 50), (90, 80), (20, 20, 20), 4)
        cv2.line(m, (40, 50), (90, 80), 255, 4)
        cv2.imwrite(str(cat / f"test/scratch/{i:03d}.png"), img)
        cv2.imwrite(str(cat / f"ground_truth/scratch/{i:03d}_mask.png"), m)


def test_patchcore_pipeline_on_synthetic_parts(tmp_path):
    from inspect_ml import anomaly

    make(tmp_path / "data")
    r = anomaly.run(str(tmp_path / "data"), "widget", 5, tmp_path / "work")
    assert r["k"] == 5 and "image_AUROC" in r and "pixel_AUROC" in r
    assert r["image_AUROC"] >= 0.9          # a 4-px dark scratch on a plain part is easy
