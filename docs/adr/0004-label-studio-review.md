# 4. Human review in Label Studio; two thresholds instead of one

Date: 2026-12-15. Status: accepted.

## Decision
- The station gives PASS below 0.35, REJECT above 0.65 and REVIEW in between: borderline parts go to a person.
- "Send to review" pushes the image to a self-hosted Label Studio project (brush labels + good/defect choice) as a data
  URL (no shared storage). Finished annotations are exported and decoded from Label Studio's brush RLE into masks that
  feed the next segmentation training round.
- Label Studio 1.19+ creates organisations with legacy API tokens off; `scripts/setup_labelstudio.sh` enables them for
  the integration user's organisation (found in testing). CI runs the round trip against a real container.
