# 3. Keras 3 segmentation with a pretrained encoder; active learning measured, not assumed

Date: 2026-12-15. Status: accepted.

## Decision
- Defect masks: U-Net decoder on an ImageNet MobileNetV2 encoder, Keras 3 (runs on TensorFlow or PyTorch; CI tests
  both backends). A U-Net from scratch collapsed to "no defect" with 4 to 24 masks (IoU 0 at 4 and 8 labels): the
  pretrained encoder is what makes few-label training work.
- Active learning: MC-dropout uncertainty sampling vs random, 4 labels to start, 4 more per round, 3 seeds, metal nut
  (54-image pool, 39 held out, stratified by defect type). The annotator is simulated with MVTec's ground-truth masks.
- Report the curve as measured, including where uncertainty sampling does not beat random.
