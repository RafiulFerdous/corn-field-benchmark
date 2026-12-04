# External validation on CD&S (field maize, Purdue)

> Zero-shot evaluation of the frozen 224 px EfficientNet-B0 + cwls + TTA model.
> No CD&S image was used for training, threshold selection, or model selection.

## Dataset

- Images: 1571 raw field images (1020 known GLS/NLB, 551 unknown NLS).
- CD&S source split: train 786 / test 785.
- Checkpoints: 5 folds, TTA=True.
- Leakage audit: 0 exact SHA-256 matches, 0 perceptual matches.
- Images excluded by leakage audit: 0.

## Closed-set (GLS + NLB)

| Metric | In-distribution 5-fold (pooled) | CD&S external (5-model ensemble) |
|---|---|---|
| Accuracy | 96.92% | 50.98% [95% CI 48.0–54.0] |
| Macro-F1 | 96.03% | 42.65% [95% CI 40.4–44.9] |

The **full 4-class argmax** is the deployment-relevant number: the model may predict `common_rust` or `healthy`, which are absent from CD&S and therefore wrong. The **restricted 2-class argmax** is an upper bound that assumes the system already knows only GLS/NLB are possible.

- Full 4-class accuracy: **50.98%** (macro-F1 42.65%).
- Restricted 2-class accuracy: **56.86%** (macro-F1 48.35%).

| Class | Recall | F1 | Support |
|---|---|---|---|
| gray_leaf_spot | 15.9% | 27.4% | 523 |
| northern_leaf_blight | 100.0% | 69.3% | 497 |

## Open-set (NLS as unknown)

- AUROC (unknown score = 1 − max softmax): **0.673** [95% CI 0.647–0.699].
- AUPR: 0.441.
- **Unknown recall when 95% of known images are accepted: 2.9%** (deployment-relevant).
- Known acceptance when 95% of unknown images are rejected: 28.6%.
- NLS predicted as a known CD&S class (GLS or NLB): **57.2%**.
- NLS predicted specifically as NLB: 56.8%; as GLS: 0.4%.

NLS is an unseen class that is visually similar to NLB. A high NLS→NLB rate is the expected failure mode; AUROC and risk-coverage quantify whether confidence can still separate the two.

## Calibration

- ECE (15 bins): **21.4%**; MCE 67.2%.
- Brier score: 0.6207; NLL: 1.1332.
- Cross-validated temperature scaling: mean T = 1.59, post-temperature ECE = 18.7% ± 4.6 pp.

> The temperature is fitted on CD&S known images with 5-fold cross-validation, so the post-temperature ECE is a **target-domain** calibration estimate, not a source-only result.

## Fold variability

| Metric | Mean ± SD across 5 fold models |
|---|---|
| Accuracy (4-class) | 51.71% ± 1.71 pp |
| Accuracy (restricted) | 58.63% ± 1.05 pp |
| Macro-F1 (restricted) | 51.30% ± 1.72 pp |
| AUROC (open-set) | 0.615 ± 0.033 |
| ECE | 22.1% ± 2.6 pp |

## Files

- `external_cds_metrics.json` — full metrics and bins.
- `external_cds_per_fold.csv` — per-checkpoint metrics.
- `external_cds_predictions.csv` — per-image ensemble probabilities.
- `external_cds_risk_coverage.csv` — risk-coverage curve for known classes.
- `external_cds_rejection_curve.csv` — NLS rejection at matched known coverage.
- `external_cds_review_sample.csv` — 5 images per class for manual label verification.
- `external_cds_interpretation.md` — literature comparison and preprocessing checks.
- `docs/figures/external_cds_*.png` — confusion, reliability, risk-coverage, scores, samples.

## Caveats

- CD&S contains only GLS, NLB, and NLS; it has no `common_rust` or `healthy` images.
- The external set is from one US site (Purdue ACRE, July 2020), not from South Asia.
- The labels are the dataset authors' field labels; the 15-image review sheet is a spot check, not a full re-annotation.
- The five fold models share the same training data distribution; their errors are correlated.
