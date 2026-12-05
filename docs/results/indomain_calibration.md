# In-distribution calibration (final model, 5-fold)

Computed 5 Dec 2026 from the saved TTA probabilities of the five final
`efficientnet_b0_fold*_cwls` checkpoints (`probs_cal.npz`), i.e. the exact
predictions behind the 96.92 ± 0.33% headline. No retraining, no re-selection.

Script: `src/calibrate_indomain.py`. Raw output: `indomain_calibration.json`.

| Fold | n | Accuracy | ECE | MCE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 838 | 97.26% | 8.19% | 13.21% | — | 0.1607 |
| 1 | 838 | 97.26% | 9.12% | 34.68% | — | 0.1643 |
| 2 | 838 | 96.54% | 7.85% | 24.55% | — | 0.1773 |
| 3 | 837 | 96.89% | 7.93% | 35.11% | — | 0.1650 |
| 4 | 837 | 96.65% | 8.84% | 37.41% | — | 0.1667 |
| **Pooled** | **4,188** | **96.92%** | **7.93%** | **9.27%** | **0.0573** | **0.1668** |

Per-fold ECE: **8.38 ± 0.56 pp** (mean ± SD, n = 5 folds).
Brier and NLL are reported pooled only; the per-fold columns are omitted rather
than recomputed because Brier is not part of the stored per-fold evaluation.

## Reading

The in-distribution error is **under-confidence**, not over-confidence. 3,063 of
4,188 predictions fall in the 0.87–0.93 confidence bin at 99.5% accuracy, because
label smoothing (0.1) and four-view flip averaging both compress confidence. So a
7.9% ECE here is the mirror image of the 21.4% (CD&S) and 50.6% (BD-SC) field
values, where the model is confidently wrong.

That contrast is the point worth making in the paper: calibration does not just get
worse out of domain, it flips direction. A single temperature fitted on the field
set corrects the average but not the per-class structure.

## Why this table used to be blank

The original key-results table left the lab ECE cell as "—" because ECE was only
computed inside the external-evaluation scripts. The in-distribution predictions
were saved, but the calibration function was never pointed at them. The other two
"n/a" cells are structurally undefined: restricted accuracy requires an external
set with absent classes, and unknown-disease rejection requires unknown images.
