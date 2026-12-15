# 2. Serve the exported ONNX model on CPU; few-shot models are also faster

Date: 2026-12-15. Status: accepted.

## Decision
- Anomalib exports PatchCore to ONNX (outputs pred_score, pred_label, anomaly_map, pred_mask). The serving image has
  ONNX Runtime, Gradio and the Label Studio SDK only: no PyTorch.
- CPU latency on 4 cores, 256 x 256: full memory bank 900 ms p50, k = 10 model 598 ms p50 (-33%) with the same image
  AUROC (1.00 on bottle). On the GPU: about 60 ms per image including the backbone.
- Above ~1 part per second per station, serve on a small GPU or with OpenVINO; below that, CPU is enough.
