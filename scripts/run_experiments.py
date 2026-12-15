"""All numbers in the README come from this script (GPU container):
  python scripts/run_experiments.py anomaly   # PatchCore few-shot curve, 3 categories x k in {1, 5, 10, all}
  python scripts/run_experiments.py active    # segmentation active learning, random vs uncertainty, 3 seeds
  python scripts/run_experiments.py export    # ONNX export + CPU latency with onnxruntime
"""

import json
import pathlib
import random
import sys
import time

ROOT = "data/MVTecAD"
OUT = pathlib.Path("results")
WORK = pathlib.Path("data/work")
CATS = ["bottle", "metal_nut", "screw"]


def anomaly():
    from inspect_ml.anomaly import run

    rows = []
    for cat in CATS:
        for k in (1, 5, 10, None):
            for seed in ((0, 1, 2) if k in (1, 5) else (0,)):
                r = run(ROOT, cat, k, WORK, seed=seed)
                print(json.dumps(r), flush=True)
                rows.append(r)
    (OUT / "anomaly_fewshot.json").write_text(json.dumps(rows, indent=1))


def active():
    from inspect_ml.active import loop
    from inspect_ml.data import test_samples

    defects = [s for s in test_samples(ROOT, "metal_nut") if s.defect != "good"]
    rows = []
    for seed in (0, 1, 2):
        rng = random.Random(seed)
        by_type: dict[str, list] = {}
        for s in defects:
            by_type.setdefault(s.defect, []).append(s)
        pool, test = [], []
        for items in by_type.values():                  # stratified 60/40 split per defect type
            rng.shuffle(items)
            cut = int(len(items) * 0.6)
            pool += items[:cut]
            test += items[cut:]
        for strategy in ("random", "uncertainty"):
            t0 = time.time()
            h = loop(pool, test, strategy, start=4, step=4, rounds=5, seed=seed)
            for row in h:
                row.update(seed=seed, pool=len(pool), test=len(test))
                print(json.dumps(row), flush=True)
            rows += h
            print(f"{strategy} seed {seed}: {time.time() - t0:.0f} s", flush=True)
    (OUT / "active_learning.json").write_text(json.dumps(rows, indent=1))


def export(k: int | None = None):
    import numpy as np
    import onnxruntime as ort

    from inspect_ml.anomaly import run

    dest = pathlib.Path("data/export" if k is None else f"data/export-k{k}")
    r = run(ROOT, "bottle", k, WORK, seed=0, export=dest)
    onnx = next(dest.rglob("*.onnx"))
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [1, 3, 256, 256]                                   # dynamic batch/height/width: time a real 256 x 256 image
    x = np.random.rand(*shape).astype(np.float32)
    for _ in range(3):
        sess.run(None, {inp.name: x})
    t = []
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        t.append((time.perf_counter() - t0) * 1000)
    out = {"model": f"patchcore bottle ({'all normals' if k is None else f'k={k}'})", "onnx": str(onnx),
           "files_mb": round(sum(p.stat().st_size for p in onnx.parent.iterdir()) / 1e6, 1), "onnx_mb": round(onnx.stat().st_size / 1e6, 1), "input": shape,
           "cpu_ms_p50": round(float(np.percentile(t, 50)), 1), "cpu_ms_p95": round(float(np.percentile(t, 95)), 1), "image_AUROC": r.get("image_AUROC")}
    print(json.dumps(out))
    (OUT / ("export.json" if k is None else f"export_k{k}.json")).write_text(json.dumps(out, indent=1))


def latency():
    """CPU latency of the exported model only (no retraining)."""
    import numpy as np
    import onnxruntime as ort

    onnx = next(pathlib.Path("data/export").rglob("*.onnx"))
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, 256, 256).astype(np.float32)
    for _ in range(5):
        sess.run(None, {name: x})
    t = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        t.append((time.perf_counter() - t0) * 1000)
    size_mb = sum(p.stat().st_size for p in onnx.parent.iterdir()) / 1e6
    prev = json.loads((OUT / "export.json").read_text()) if (OUT / "export.json").exists() else {}
    out = {**prev, "input": [1, 3, 256, 256], "files_mb": round(size_mb, 1), "cpu_ms_p50": round(float(np.percentile(t, 50)), 1),
           "cpu_ms_p95": round(float(np.percentile(t, 95)), 1), "cpu_threads": sess.get_session_options().intra_op_num_threads or "default"}
    print(json.dumps(out))
    (OUT / "export.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "export" and len(sys.argv) > 2:
        export(int(sys.argv[2]))
    else:
        {"anomaly": anomaly, "active": active, "export": export, "latency": latency}[sys.argv[1]]()
