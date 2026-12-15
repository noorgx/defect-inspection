"""PatchCore (Anomalib 2.9) trained on k normal images: image- and pixel-level metrics for a few-shot curve."""

import pathlib
import time

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

from .data import category_dir, k_shot_folder


def run(root: str, category: str, k: int | None, work: pathlib.Path, seed: int = 0, export: pathlib.Path | None = None) -> dict:
    base = category_dir(root, category)
    train_dir = k_shot_folder(root, category, k, work / f"{category}-k{k or 'all'}-s{seed}", seed)
    abnormal = [p for p in sorted((base / "test").iterdir()) if p.name != "good"]
    dm = Folder(name=f"{category}-k{k or 'all'}", root=None, normal_dir=train_dir / "train", abnormal_dir=abnormal,
                normal_test_dir=base / "test" / "good", mask_dir=[base / "ground_truth" / p.name for p in abnormal],
                train_batch_size=8, eval_batch_size=16, num_workers=4, seed=seed)
    model = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), coreset_sampling_ratio=0.1 if (k or 999) > 20 else 1.0)
    import torch

    engine = Engine(max_epochs=1, accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1, default_root_dir=str(work / "runs"), logger=False, enable_progress_bar=False)
    t0 = time.time()
    engine.fit(model=model, datamodule=dm)
    fit_s = time.time() - t0
    t1 = time.time()
    metrics = engine.test(model=model, datamodule=dm, verbose=False)[0]
    test_s = time.time() - t1
    n_test = sum(1 for _ in (base / "test").rglob("*.png"))
    out = {"category": category, "k": k or len(list((train_dir / "train").glob("*.png"))), "seed": seed, "fit_s": round(fit_s, 1),
           "ms_per_image": round(1000 * test_s / n_test, 1), **{key: round(float(v), 4) for key, v in metrics.items()}}
    if export:
        from anomalib.deploy import ExportType

        engine.export(model=model, export_type=ExportType.ONNX, export_root=str(export))
    return out
