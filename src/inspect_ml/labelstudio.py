"""Human review through Label Studio: push uncertain images for brush-mask labelling, pull finished masks back.

Uses the REST API (token auth). Brush masks travel in Label Studio's RLE format; the SDK's converter encodes/decodes it.
"""

import base64
import io
import os

import httpx
import numpy as np

LABEL_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true"/>
  <BrushLabels name="defect" toName="image">
    <Label value="defect" background="#E8590C"/>
  </BrushLabels>
  <Choices name="verdict" toName="image" choice="single">
    <Choice value="defect"/><Choice value="good"/>
  </Choices>
</View>"""


class LabelStudio:
    def __init__(self, url: str | None = None, token: str | None = None):
        self.url = (url or os.environ.get("LABEL_STUDIO_URL", "http://localhost:8081")).rstrip("/")
        self.http = httpx.Client(base_url=self.url, timeout=30,
                                 headers={"Authorization": f"Token {token or os.environ['LABEL_STUDIO_TOKEN']}"})

    def project(self, title: str = "Defect review") -> int:
        found = [p for p in self.http.get("/api/projects", params={"title": title}).json().get("results", []) if p["title"] == title]
        if found:
            return found[0]["id"]
        r = self.http.post("/api/projects", json={"title": title, "label_config": LABEL_CONFIG,
                                                  "description": "Images the model is least sure about. Paint the defect, or mark good."})
        r.raise_for_status()
        return r.json()["id"]

    def push(self, project: int, items: list[dict]) -> int:
        """items: {name, png_bytes, score, uncertainty}. Images go in as data URLs, so no shared storage is needed."""
        tasks = [{"data": {"image": "data:image/png;base64," + base64.b64encode(i["png_bytes"]).decode(), "name": i["name"],
                           "score": i.get("score"), "uncertainty": i.get("uncertainty")}} for i in items]
        r = self.http.post(f"/api/projects/{project}/import", json=tasks)
        r.raise_for_status()
        return r.json()["task_count"]

    def pull(self, project: int) -> dict[str, np.ndarray]:
        """name -> binary mask (H, W) for every task with a finished annotation; 'good' verdicts give an empty mask."""
        from label_studio_sdk.converter.brush import decode_rle

        out = {}
        tasks = self.http.get(f"/api/projects/{project}/export", params={"exportType": "JSON"}).json()
        for t in tasks:
            anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
            if not anns:
                continue
            res = anns[-1]["result"]
            mask = None
            for r in res:
                if r["type"] == "brushlabels":
                    h, w = r["original_height"], r["original_width"]
                    m = decode_rle(r["value"]["rle"]).reshape(h, w, 4)[..., 3] > 0
                    mask = m if mask is None else (mask | m)
            if mask is None and any(r["type"] == "choices" and r["value"]["choices"] == ["good"] for r in res):
                h, w = res[0].get("original_height", 0), res[0].get("original_width", 0)
                mask = np.zeros((h, w), bool)
            if mask is not None:
                out[t["data"]["name"]] = mask
        return out


def png(arr: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr.astype(np.uint8))
    assert ok
    return io.BytesIO(buf.tobytes()).getvalue()
