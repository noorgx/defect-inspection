# 1. PatchCore (Anomalib) for detection, trained on good parts only

Date: 2026-12-15. Status: accepted.

## Context
- Defects are rare and varied; good parts are plentiful. Labelling defect masks is the expensive step.

## Decision
- Anomalib 2.9 PatchCore (wide_resnet50_2, layers 2+3, coreset 10%; full memory bank below 20 images): needs only good
  images, gives an image score and a pixel anomaly map.
- Measured the few-shot curve on MVTec AD (bottle, metal nut, screw) for k = 1, 5, 10 and all normals, 3 seeds at
  k = 1 and 5. Bottle and metal nut reach image AUROC 0.97 to 1.00 from 5 to 10 normals; screw needs the full set
  (0.74 at k = 10, 0.98 with 320) because screws appear at any rotation.
- Recommendation per product: start with 10 good images, check the curve, collect more only where it is flat (screws).

## Consequences
- A new product line can go live in minutes (fit 5 to 9 s at k <= 10 on an RTX 5060 Ti).
