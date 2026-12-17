# Visual Defect Inspection: few-shot, learns from good parts

Showcase project (not client work). Inspection that learns from good parts, evaluated on MVTec AD, the standard industrial inspection benchmark, on a local RTX 5060 Ti.

- **Detection:** Anomalib PatchCore detects and localises defects after 5 to 10 good images (bottle image AUROC 0.999 at k = 5).
- **Segmentation:** a Keras 3 model draws defect masks from a handful of labels (IoU 0.77 with 24 masks).
- **Review:** borderline parts go to Label Studio for a person to paint.
- **Loop:** those masks feed the next training round.
- **Serving:** ONNX Runtime on 4 CPU cores, 598 ms p50.

![Contaminated bottle: REVIEW, score 0.592, defect outlined](docs/screenshots/02-contamination-review.png)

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

## What testing found

1. **Screws do not work few-shot.** Image AUROC is 0.52 at k = 1, 0.56 at k = 5 and 0.74 at k = 10, against 0.98 on all 320 normals. Screws appear at any rotation, so a few good images do not cover them: the curve says to collect the full set there, and 5 to 10 images are enough elsewhere.
2. **A U-Net from scratch fails on few labels.** It stayed at IoU 0 up to 8 labels; the pretrained MobileNetV2 encoder reached 0.45 with 4 masks and 0.77 with 24.
3. **Active learning gain is modest.** Uncertainty sampling vs random: 0.76 vs 0.73 IoU at 16 labels, equal (0.77) at 24, reported as measured.

## How it works

```
good images (k) --PatchCore fit--> memory bank --export--> ONNX (score, anomaly map, mask)
station photo --> ONNX Runtime (CPU) --> score < 0.35 PASS | 0.35..0.65 REVIEW | > 0.65 REJECT
REVIEW --> Label Studio (brush mask) --> decode RLE --> labelled set --> retrain U-Net
           next images to label = highest MC-dropout uncertainty
```

Stack: Anomalib 2.9 (PatchCore) · PyTorch 2.11 (CUDA 12.8) · Keras 3 (TensorFlow or PyTorch backend) · ONNX Runtime · Gradio · Label Studio 1.23

Inspection station on the exported ONNX model (PatchCore, bottle, k = 10) and Label Studio, both from `compose.yaml`.

## Screenshots

<!-- gallery:screenshots:start -->
4 screenshots from local runs (showcase, not client data).

<table>
<tr><td width="50%" valign="top"><a href="docs/screenshots/01-good-part-pass.png"><img src="docs/screenshots/01-good-part-pass.png" alt="Good bottle: PASS, anomaly score 0.225, no defect area"></a><br><sub>Good bottle: PASS, anomaly score 0.225, no defect area</sub></td><td width="50%" valign="top"><a href="docs/screenshots/02-contamination-review.png"><img src="docs/screenshots/02-contamination-review.png" alt="Contaminated bottle: REVIEW, score 0.592, defect outlined, sent to the review queue"></a><br><sub>Contaminated bottle: REVIEW, score 0.592, defect outlined, sent to the review queue</sub></td></tr>
<tr><td width="50%" valign="top"><a href="docs/screenshots/03-label-studio-queue.png"><img src="docs/screenshots/03-label-studio-queue.png" alt="Label Studio queue: the part arrives with the model's score"></a><br><sub>Label Studio queue: the part arrives with the model's score</sub></td><td width="50%" valign="top"><a href="docs/screenshots/04-label-studio-brush.png"><img src="docs/screenshots/04-label-studio-brush.png" alt="Reviewer paints the mask; exported masks feed the next training round"></a><br><sub>Reviewer paints the mask; exported masks feed the next training round</sub></td></tr>
</table>
<!-- gallery:screenshots:end -->

## Architecture

<!-- gallery:architecture:start -->
Nine draw.io diagrams; source in `docs/diagrams/architecture.drawio`. Click for full size.

<table>
<tr><td width="33%" valign="top"><a href="docs/diagrams/1-context.png"><img src="docs/diagrams/1-context.png" alt="1. System context"></a><br><sub>1. System context</sub></td><td width="33%" valign="top"><a href="docs/diagrams/2-containers.png"><img src="docs/diagrams/2-containers.png" alt="2. Containers"></a><br><sub>2. Containers</sub></td><td width="33%" valign="top"><a href="docs/diagrams/3-deployment.png"><img src="docs/diagrams/3-deployment.png" alt="3. Deployment"></a><br><sub>3. Deployment</sub></td></tr>
<tr><td width="33%" valign="top"><a href="docs/diagrams/4-data-flow.png"><img src="docs/diagrams/4-data-flow.png" alt="4. Data flow"></a><br><sub>4. Data flow</sub></td><td width="33%" valign="top"><a href="docs/diagrams/5-sequence.png"><img src="docs/diagrams/5-sequence.png" alt="5. Sequence"></a><br><sub>5. Sequence</sub></td><td width="33%" valign="top"><a href="docs/diagrams/6-use-cases.png"><img src="docs/diagrams/6-use-cases.png" alt="6. Use cases"></a><br><sub>6. Use cases</sub></td></tr>
<tr><td width="33%" valign="top"><a href="docs/diagrams/7-modules.png"><img src="docs/diagrams/7-modules.png" alt="7. Modules"></a><br><sub>7. Modules</sub></td><td width="33%" valign="top"><a href="docs/diagrams/8-data-model.png"><img src="docs/diagrams/8-data-model.png" alt="8. ERD"></a><br><sub>8. ERD</sub></td><td width="33%" valign="top"><a href="docs/diagrams/9-state-machines.png"><img src="docs/diagrams/9-state-machines.png" alt="9. State machine"></a><br><sub>9. State machine</sub></td></tr>
</table>
<!-- gallery:architecture:end -->

## Run it

```bash
docker build -t defect-train:1 -f docker/train.Dockerfile docker
# MVTec AD categories into data/MVTecAD/ (bottle, metal_nut, screw from mvtec-datasets.com)
docker run --rm --gpus all -v "$PWD:/work" defect-train:1 python scripts/run_experiments.py anomaly   # or: active, export 10, latency
docker compose up -d && bash scripts/setup_labelstudio.sh     # station UI :7860, Label Studio :8081
```

## Cloud version

Not deployed to a cloud. Cost estimate:

| Item | Monthly |
|---|---|
| Station PC (CPU serving, existing hardware) | $0 |
| Training GPU (on demand, e.g. a cloud L4 ~ $0.80/h for 1 h per new product) | ~$1 per product |
| Label Studio Community, self-hosted | $0 |

## Decisions

<!-- gallery:decisions:start -->
- [1. PatchCore (Anomalib) for detection, trained on good parts only](docs/adr/0001-patchcore-few-shot.md)
- [2. Serve the exported ONNX model on CPU; few-shot models are also faster](docs/adr/0002-serving-onnx.md)
- [3. Keras 3 segmentation with a pretrained encoder; active learning measured, not assumed](docs/adr/0003-segmentation-and-active-learning.md)
- [4. Human review in Label Studio; two thresholds instead of one](docs/adr/0004-label-studio-review.md)
<!-- gallery:decisions:end -->

## Limits

- Evaluated on 3 MVTec AD categories (bottle, metal nut, screw), not on a production line.
- Few-shot does not cover rotation-heavy parts such as screws.
- Data licence: MVTec AD (Bergmann et al., CVPR 2019), CC BY-NC-SA 4.0: used for evaluation only, not redistributed in this repository.
