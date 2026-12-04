# Cross-country field test: BD-SC (Bangladesh)

> Zero-shot evaluation of the frozen 224 px EfficientNet-B0 + cwls + TTA
> model. No BD-SC image was used for training, threshold selection, or
> model selection. This is an additional field test; the CD&S headline
> (50.98% full / 56.86% restricted) is unchanged.

## Dataset

- Images: 2942 original field images from Gurudaspur, Natore, Bangladesh.
- Known: GLS 1497, common rust 128, healthy 1038.
- Unknown: bacterial leaf streak 190, MCMV 89.
- Images excluded by leakage audit: 1.
- NLB is absent from this field set, so an NLB prediction is an error in
  closed-set evaluation even though NLB exists in the model.

## Archive data-quality audit

- Files at exactly 200x200 px: **1311 of 2942** (Common_rust 129, Gray_leaf_spot 288, Healthy 894).
- The dataset description calls all 2,943 files high-resolution field
  images and says 7,500 augmented images exist separately. The public
  archive contains **no augmented files** but does contain these 200x200
  PNGs, so the archive does not match its own description.
- Within-set pHash near-duplicate pairs (Hamming <= 10): **1168**, of which **20** pair different classes.
- Images excluded because they matched a training image: 1.

Resolution probe (post-hoc):

- CD&S known images downscaled to 200 px: restricted 59.1% vs 59.8% at full resolution.
- Large BD healthy photos downscaled to 200 px: restricted 96.5% vs 88.2%.
- Native 200 px BD healthy files, even upscaled 4x: restricted 13.5%. Resolution is therefore not the
  cause; those files have different content/capture style.

Preprocessing control (post-hoc): replaying the CD&S headline through
the same 1024 px cache gives 50.88% full / 56.86% restricted versus 50.98% / 56.86% on originals (delta -0.10 / +0.00 pp).

## Post-hoc robustness views

> The pre-specified result is the full set. These views exist only
> because of the archive inconsistency above and must not replace it.

| View | n | Acc full | Acc restricted | Macro-F1 | AUROC | Unknown rej. @95% |
|---|---:|---:|---:|---:|---:|---:|
| full_set | 2942 | 10.97% | 24.60% | 24.57% | 0.659 | 11.1% |
| high_res_only | 1632 | 10.13% | 30.01% | 47.35% | 0.643 | 8.6% |
| small_200px_only | 1310 | 11.83% | 19.01% | 21.76% | n/a | n/a |

See `external_bd_sc_robustness.md` for per-class recall and
duplicate-cluster-weighted metrics.

## Closed-set (known images only)

| View | Accuracy | 95% CI | Macro-F1 |
|---|---:|---|---:|
| Full 4-class argmax (deployment) | 10.97% | 9.7-12.2% | 18.81% |
| Restricted 3-class argmax (upper bound) | 24.60% | 22.9-26.3% | 24.57% |

| Known class | Recall (restricted) | F1 (restricted) | Support |
|---|---:|---:|---:|
| gray_leaf_spot | 24.3% | 37.1% | 1497 |
| common_rust | 97.7% | 12.6% | 128 |
| healthy | 16.0% | 24.0% | 1038 |

## Open-set (BLS + MCMV as unknown)

| Score | AUROC | AUPR | BLS+MCMV rejected @95% known | Known accepted @95% unknown |
|---|---:|---:|---:|---:|
| MSP over all 4 classes | 0.659 | 0.154 | 11.1% | 17.9% |
| MSP over 3 known classes | 0.305 | 0.063 | 0.0% | 4.5% |

Per-unknown-class rejection at the 95% known-acceptance point (MSP all):

| Unknown class | Rejection |
|---|---:|
| Bacterial Leaf Streak | 7.9% |
| Maize Chlorotic Mottle Virus | 18.0% |

## Calibration (known images)

- ECE (15 bins): 50.6%; MCE 93.8%.
- Brier: 1.1439; NLL: 2.2258.
- Cross-validated temperature: T = 10.00; post-T ECE = 17.6% ± 1.2 pp.
- Predictions of known images: {'gray_leaf_spot': 42, 'common_rust': 662, 'healthy': 218, 'northern_leaf_blight': 1741}.

## Fold variability

| Metric | Mean ± SD across 5 fold checkpoints |
|---|---|
| Accuracy (full 4-class) | 11.61% ± 1.59 pp |
| Accuracy (restricted 3-class) | 29.65% ± 7.59 pp |
| Macro-F1 (restricted) | 27.98% ± 4.86 pp |
| AUROC (MSP all) | 61.10% ± 6.21 pp |
| ECE | 53.50% ± 4.79 pp |

## Caveats

- This is a post-hoc, cross-country field test, not the pre-registered
  headline. The CD&S zero-shot result remains the primary external number.
- The Mendeley contributor is MD Hasan Ahmad, the same lead name as CD&S.
  It is a different country, site, season and disease set, but not a fully
  independent third-party collection.
- Labels are the dataset authors' field labels; no re-annotation was done.
- The five fold checkpoints share training data, so fold SD is not an
  independent confidence interval.
- BLS and MCMV are genuinely unseen classes, but they are still field
  images from one site; this is not a test of arbitrary novel diseases.
- Aggregate accuracy is composition-sensitive: the BD-SC known set is
  56% GLS and contains no NLB, while the CD&S known set is ~49% NLB with
  NLB recall near 100%. Compare per-class recall, not just the headline.
- The 1,311 files at 200x200 px are retained in the pre-specified full-set
  result; the high-resolution-only view is post-hoc and is reported only
  as a data-quality sensitivity check.

## Files

- `external_bd_sc_metrics.json` - full metrics.
- `external_bd_sc_per_fold.csv` - per-checkpoint metrics.
- `external_bd_sc_predictions.csv` - per-image ensemble probabilities.
- `external_bd_sc_risk_coverage.csv` and `_rejection_curve.csv`.
- `docs/figures/external_bd_sc_*.png`.