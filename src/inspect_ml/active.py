"""Active learning: label a few defect images, train, ask for the next labels where the model is least sure.
The annotator is simulated with MVTec's ground-truth masks, so random vs uncertainty sampling can be measured."""

import numpy as np

from . import seg
from .data import Sample, load, mask_or_empty


def loop(pool: list[Sample], test: list[Sample], strategy: str, start: int = 4, step: int = 4, rounds: int = 5,
         size: int = 256, epochs: int = 40, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    X = np.stack([load(s.image, size) for s in pool]).astype(np.float32)
    Y = np.stack([mask_or_empty(s, size) for s in pool])
    Xt = np.stack([load(s.image, size) for s in test]).astype(np.float32)
    Yt = np.stack([mask_or_empty(s, size) for s in test])
    labelled = list(rng.choice(len(pool), start, replace=False))
    history = []
    for r in range(rounds + 1):
        model = seg.train(X[labelled], Y[labelled], epochs=epochs, seed=seed, size=size)
        pred, _ = seg.predict_with_uncertainty(model, Xt, passes=1)
        ious = [seg.iou(p, t) for p, t in zip(pred, Yt, strict=True) if t.sum() > 0]
        history.append({"strategy": strategy, "round": r, "labels": len(labelled), "mean_iou": round(float(np.mean(ious)), 4)})
        if r == rounds:
            break
        rest = [i for i in range(len(pool)) if i not in labelled]
        if strategy == "random":
            nxt = list(rng.choice(rest, step, replace=False))
        else:
            _, unc = seg.predict_with_uncertainty(model, X[rest], passes=8)
            nxt = [rest[i] for i in np.argsort(-unc)[:step]]
        labelled += nxt
    return history
