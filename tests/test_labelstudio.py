"""Against a running Label Studio (docker compose up label-studio): project, import, annotate a brush mask via the API,
export, decode -> the same mask. Skipped when LABEL_STUDIO_TOKEN is not set."""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("LABEL_STUDIO_TOKEN"), reason="needs Label Studio")


def test_round_trip_brush_mask():
    from label_studio_sdk.converter.brush import mask2rle

    from inspect_ml.labelstudio import LabelStudio, png

    ls = LabelStudio()
    pid = ls.project("CI round trip")
    img = np.zeros((40, 60, 3), np.uint8)
    assert ls.push(pid, [{"name": "part-001", "png_bytes": png(img), "score": 0.91, "uncertainty": 0.3}]) == 1
    task = ls.http.get("/api/tasks", params={"project": pid}).json()["tasks"][-1]
    mask = np.zeros((40, 60), np.uint8)
    mask[10:20, 15:45] = 255
    rgba = np.zeros((40, 60, 4), np.uint8)
    rgba[..., 3] = mask
    result = [{"from_name": "defect", "to_name": "image", "type": "brushlabels", "original_width": 60, "original_height": 40,
               "value": {"format": "rle", "rle": mask2rle(mask), "brushlabels": ["defect"]}}]
    r = ls.http.post(f"/api/tasks/{task['id']}/annotations", json={"result": result})
    assert r.status_code == 201, r.text
    got = ls.pull(pid)["part-001"]
    assert got.shape == (40, 60) and int(got.sum()) == 10 * 30 and got[15, 30] and not got[0, 0]
