# Visual Defect Inspection (few-shot)

Showcase project (not client work). Inspection that learns from good parts: Anomalib PatchCore detects and localises
defects after seeing 5 to 10 good images, a Keras 3 segmentation model draws defect masks from a handful of labels,
borderline parts go to Label Studio for a person to paint, and those masks feed the next training round.
Evaluated on MVTec AD, the standard industrial inspection benchmark, on a local RTX 5060 Ti.

Anomalib 2.9 (PatchCore) · PyTorch 2.11 (CUDA 12.8) · Keras 3 (TensorFlow or PyTorch backend) · ONNX Runtime · Gradio · Label Studio 1.23

![Inspection station: broken bottle rejected, defect outlined](docs/inspection.png)

## Results (MVTec AD, all numbers from `scripts/run_experiments.py`)

**Few-shot detection: image AUROC by number of good training images (k)**

| Category | k = 1 | k = 5 | k = 10 | all normals |
|---|---|---|---|---|
| bottle | 0.98 | 0.999 (3 seeds) | 1.00 | 1.00 (209) |
| metal nut | 0.76 (3 seeds) | 0.965 (3 seeds) | 0.996 | 1.00 (220) |
| screw | 0.52 | 0.56 | 0.74 | 0.98 (320) |

Pixel AUROC at k = 10: 0.98 (bottle), 0.98 (metal nut), 0.95 (screw). Screws appear at any rotation, so a few good
images do not cover them: the curve says to collect the full set there, and 5 to 10 images are enough elsewhere.

| What | Number |
|---|---|
| Training time | 5 to 9 s at k <= 10, 56 to 127 s on all normals (RTX 5060 Ti) |
| Inference | ~50 to 70 ms per image on the GPU; ONNX on 4 CPU cores: **598 ms p50 for the k = 10 model** vs 900 ms for the full model (same AUROC 1.00 on bottle) |
| Segmentation, metal nut (39 held-out defects) | mean IoU 0.45 with 4 labelled masks -> 0.77 with 24 (pretrained MobileNetV2 encoder); a U-Net from scratch stayed at IoU 0 up to 8 labels |
| Active learning (3 seeds) | uncertainty sampling vs random: 0.76 vs 0.73 IoU at 16 labels, equal (0.77) at 24. A modest mid-curve gain, reported as measured |
| Review loop | image pushed to Label Studio, brush mask annotated through the API, exported and decoded back to the exact mask (CI) |

## Screenshots
Inspection station on the exported ONNX model (PatchCore, bottle, k = 10) and Label Studio, both from `compose.yaml`.

| | |
|---|---|
| ![Pass](docs/screenshots/01-good-part-pass.png) **Good bottle:** PASS, anomaly score 0.225, no defect area | ![Review](docs/screenshots/02-contamination-review.png) **Contaminated bottle:** REVIEW, score 0.592, defect outlined, sent to the review queue |
| ![Queue](docs/screenshots/03-label-studio-queue.png) **Label Studio queue:** the part arrives with the model's score | ![Brush](docs/screenshots/04-label-studio-brush.png) **Reviewer paints the mask**; exported masks feed the next training round |

## How it works

```
good images (k) --PatchCore fit--> memory bank --export--> ONNX (score, anomaly map, mask)
station photo --> ONNX Runtime (CPU) --> score < 0.35 PASS | 0.35..0.65 REVIEW | > 0.65 REJECT
REVIEW --> Label Studio (brush mask) --> decode RLE --> labelled set --> retrain U-Net
           next images to label = highest MC-dropout uncertainty
```

## Run it

```bash
docker build -t defect-train:1 -f docker/train.Dockerfile docker
# MVTec AD categories into data/MVTecAD/ (bottle, metal_nut, screw from mvtec-datasets.com)
docker run --rm --gpus all -v "$PWD:/work" defect-train:1 python scripts/run_experiments.py anomaly   # or: active, export 10, latency
docker compose up -d && bash scripts/setup_labelstudio.sh     # station UI :7860, Label Studio :8081
```

## Data licence

MVTec AD (Bergmann et al., CVPR 2019), CC BY-NC-SA 4.0: used for evaluation only, not redistributed in this repository.

## Cost (estimate)

| Item | Monthly |
|---|---|
| Station PC (CPU serving, existing hardware) | $0 |
| Training GPU (on demand, e.g. a cloud L4 ~ $0.80/h for 1 h per new product) | ~$1 per product |
| Label Studio Community, self-hosted | $0 |

## Docs

- Diagrams: [docs/diagrams/architecture.drawio](docs/diagrams/architecture.drawio), 9 pages (context, containers,
  deployment, data flow, sequence with failure paths, use cases, modules, data, state machine).
- ADRs: [docs/adr](docs/adr).
