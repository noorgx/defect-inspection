"""Inspection station: upload a part photo -> anomaly score, heatmap, defect mask, verdict. Borderline parts can be sent to
Label Studio for a person to paint the defect (those labels retrain the segmentation model)."""

import os
import pathlib

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort

MODEL = pathlib.Path(os.environ.get("MODEL_PATH", "data/export/weights/onnx/model.onnx"))
PASS_BELOW, REJECT_ABOVE = float(os.environ.get("PASS_BELOW", "0.35")), float(os.environ.get("REJECT_ABOVE", "0.65"))
sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
INPUT = sess.get_inputs()[0].name


def preprocess(img: np.ndarray) -> np.ndarray:
    x = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return x.transpose(2, 0, 1)[None]


def verdict(score: float) -> str:
    """Two thresholds, not one: the band in between goes to a person instead of being guessed."""
    return "PASS" if score < PASS_BELOW else "REJECT" if score > REJECT_ABOVE else "REVIEW"


def inspect(img: np.ndarray):
    if img is None:
        return None, None, "upload an image"
    out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {INPUT: preprocess(img)}), strict=True))
    score = float(out["pred_score"][0])
    amap = out["anomaly_map"][0, 0]
    amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
    base = cv2.resize(img, (256, 256))
    heat = cv2.addWeighted(base, 0.55, cv2.cvtColor(cv2.applyColorMap((amap * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB), 0.45, 0)
    mask = out["pred_mask"][0, 0].astype(bool)
    outline = base.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, contours, -1, (232, 89, 12), 2)
    v = verdict(score)
    return heat, outline, f"{v}  ·  anomaly score {score:.3f}  ·  defect area {100 * mask.mean():.1f}% of the image"


def send_for_review(img: np.ndarray, summary: str):
    if img is None:
        return "nothing to send"
    if not os.environ.get("LABEL_STUDIO_TOKEN"):
        return "Label Studio is not configured (LABEL_STUDIO_URL, LABEL_STUDIO_TOKEN)"
    from inspect_ml.labelstudio import LabelStudio, png

    ls = LabelStudio()
    n = ls.push(ls.project(), [{"name": f"station-{abs(hash(img.tobytes())) % 10**8}", "png_bytes": png(img), "score": summary}])
    return f"sent {n} image to Label Studio for labelling"


with gr.Blocks(title="Defect inspection") as demo:
    gr.Markdown("## Defect inspection\nPatchCore anomaly detection (Anomalib), trained on good parts only.")
    with gr.Row():
        inp = gr.Image(type="numpy", label="Part photo")
        heat = gr.Image(label="Anomaly heatmap")
        outl = gr.Image(label="Detected defect")
    summary = gr.Textbox(label="Verdict")
    with gr.Row():
        gr.Button("Inspect", variant="primary").click(inspect, inp, [heat, outl, summary])
        status = gr.Textbox(label="Review queue", interactive=False)
        gr.Button("Send to review").click(send_for_review, [inp, summary], status)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
