# External validation protocol — CD&S (pre-registered)

**Status:** protocol fixed before running the external evaluation.
**Model:** EfficientNet-B0, 224 px, class weights + label smoothing + 4-view TTA,
five fold checkpoints from the leakage-controlled benchmark.
**Date fixed:** 3 December 2026.

## 1. Question

The in-distribution benchmark is near its annotation ceiling (96.92% ± 0.33%,
with 97 of 129 errors being Gray leaf spot ↔ Northern leaf blight). The
scientific question is not “can we get another 0.3 pp on the same Kaggle data?”
but:

> How much of the laboratory accuracy survives on independent field imagery,
> and can the model tell when it is looking at a disease it was never trained on?

## 2. Dataset

**CD&S (Corn Disease and Severity)**, Purdue University, Agronomy Center for
Research and Education (ACRE), West Lafayette, Indiana, July 2020.

- Source: <https://osf.io/s6ru5/>
- Paper: Ahmad et al. (2021), arXiv:2110.12084
- Raw field images only (`Dataset_Original`); the augmented black/white/no-background
  copies are excluded because they are synthetic duplicates.
- Counts in the OSF copy: **1,571** images
  - Gray leaf spot (GLS): 523
  - Northern leaf blight (NLB): 497
  - Northern leaf spot (NLS): 551
- The paper reports 1,597 raw images (NLB 511, GLS 524, NLS 562); the public OSF
  copy is 26 images smaller. The measured counts above come from the downloaded
  files and are the ones used in this study.
- The original `train`/`test` folders are retained as metadata, but **both are
  used** because the model is frozen and no CD&S image is used for fitting.

### Why CD&S and not PlantDoc

The Kaggle training dataset was built from **PlantVillage + PlantDoc** (its data
card says so). PlantDoc is therefore not independent: some of its images may be
in the training set. CD&S was collected separately at Purdue and is not part of
that source. This is the key leakage-safety argument.

### Label mapping

| CD&S folder | Canonical label | Model class index | Role |
|---|---|---|---|
| `gls` | `gray_leaf_spot` | 0 | known |
| `nlb` | `northern_leaf_blight` | 3 | known |
| `nls` | `northern_leaf_spot` | −1 | unknown / open-set |

CD&S contains no `common_rust` or `healthy` images. A prediction of either class
is therefore wrong in closed-set evaluation. This is intentional and is reported.

## 3. Leakage audit

Before evaluation:

1. Compute SHA-256 for every external image and compare with the 4,188 training
   images.
2. Compute the same 64-bit perceptual hash used in the original deduplication
   (`src/dedup.py`) and flag any external image within Hamming distance ≤ 8 of a
   training image.
3. Report every match in `data/external/cds/leakage_report.json`.
4. If any exact or perceptual match is found, inspect it manually and exclude it
   from the external test set before computing the final metrics.

## 4. Evaluation protocol

### 4.1 Closed-set (GLS + NLB)

- Full 4-class argmax (deployment-style): the model may predict `common_rust` or
  `healthy`; those count as errors.
- Restricted 2-class argmax (upper bound): assume the system knows only GLS/NLB
  are possible.
- Report accuracy, macro-F1, per-class precision/recall/F1, a 2×4 confusion
  matrix (true GLS/NLB × predicted 0–3), and a 2×2 restricted confusion matrix.
- 95% confidence intervals from 1,000 bootstrap resamples of the external images.

### 4.2 Open-set (NLS as unknown)

- Unknown score: `1 − max softmax` over the four model classes.
- Threshold-free metrics: AUROC and AUPR for NLS-vs-known.
- Operating points:
  - **Deployment-relevant:** accept 95% of known (GLS/NLB) images, then report
    the fraction of NLS rejected. The threshold is computed on the CD&S known
    images and is therefore an *oracle target-domain threshold*, not a source-only
    deployment threshold.
  - Opposite point: reject 95% of NLS, then report how many known images are
    still accepted.
- Report the NLS prediction distribution (how often NLS is called NLB, GLS,
  common rust, or healthy).
- Report risk–coverage for known images and the NLS rejection curve at matched
  known coverage.

### 4.3 Calibration

- ECE and MCE with 15 equal-width confidence bins.
- Reliability diagram, Brier score, NLL.
- Cross-validated temperature scaling: fit `T` on 4/5 of the CD&S known images
  and evaluate ECE on the held-out 1/5. This is **target-domain calibration** and
  is labelled as such; it is not a source-only result.

### 4.4 Aggregation

- Report each fold model separately (5 rows) and the 5-model probability
  ensemble.
- The ensemble is the headline external result; per-fold SD shows model-to-model
  variability, not sampling variability.

## 5. Decision rules fixed in advance

1. **No retraining on CD&S** for the primary result. The model is frozen.
2. **No model selection on CD&S.** The 224 px cwls model remains the model under
   test regardless of the external result.
3. **No threshold tuning for the headline AUROC/AUPR.** Operating points are
   reported as target-domain oracle thresholds with an explicit label.
4. **No hiding the drop.** If external accuracy is low, that is the result; the
   paper reports the lab-to-field gap honestly.
5. Adaptation experiments (BatchNorm adaptation, 5/10/20-shot fine-tuning) are a
   separate stage and must be labelled as using CD&S data.

## 6. Expected outcome and interpretation

A substantial drop is expected. Published reviews report 95–99% in controlled
conditions versus roughly 70–85% in the field. The value of this experiment is
the size and structure of the gap, not a new state-of-the-art number.

The most likely failure modes are:

- GLS ↔ NLB confusion, the same pair that dominates the in-distribution errors.
- NLS being absorbed into NLB because the lesions are visually similar.
- Overconfident errors, i.e. high ECE, which motivates abstention.

## 7. Reproduction

```powershell
$py='C:\Users\DFIT\Downloads\corn\.venv\Scripts\python.exe'

& $py src\download_external.py
& $py src\build_external_manifest.py
& $py src\evaluate_external.py

# or the wrapper:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_external_cds.ps1
```

Outputs:

- `data/external/cds/manifest.csv`
- `data/external/cds/leakage_report.json`
- `docs/results/external_cds_metrics.json`
- `docs/results/external_cds_summary.md`
- `docs/results/external_cds_per_fold.csv`
- `docs/results/external_cds_predictions.csv`
- `docs/results/external_cds_review_sample.csv`
- `docs/figures/external_cds_*.png`

## 8. Caveats

- One US field site, one season (July 2020), one handheld phone. This is external
  to the Kaggle source but not to US Midwest agriculture.
- CD&S labels are the dataset authors' field labels. A 15-image review sheet is a
  spot check, not a full re-annotation.
- The five fold models share the same training distribution, so their errors are
  correlated.
- CD&S has no `healthy` or `common_rust` images; the 4-class model is being
  evaluated outside its full label space by design.

---

## 9. Addendum: post-hoc cross-country test (BD-SC)

Added **after** the CD&S headline was reported. This section is a record of a
post-hoc extension, not a change to the pre-registered CD&S protocol.

- **Dataset:** Mendeley Data `10.17632/vy629dngm8.1` (Bangladesh; 2,943 files).
  Not used for training, threshold selection, or model selection.
- **Mapping:** GLS → 0, common rust → 1, healthy → 2; bacterial leaf streak and
  MCMV are unknown. NLB is absent.
- **Audit:** SHA-256 and pHash (Hamming ≤ 10) against the 4,188 training images
  and the 1,571 CD&S images. One training pHash match (common rust, Hamming 10)
  is excluded, leaving 2,942.
- **Pre-specified result:** the full 2,942-image set. Resolution subsets and
  duplicate-cluster weighting are post-hoc sensitivity analyses.
- **Operating point:** 95% known acceptance for unknown rejection.
- **Cache control:** the 1024 px download cache changes the CD&S headline by
  −0.10 pp full / 0.00 pp restricted.

Result: 10.97% full-frame / 24.60% restricted. The archive contains 1,311 files
at exactly 200×200 px, 1,168 within-set near-duplicate pairs (20 cross-class),
and none of the advertised augmented images, so it is reported with an explicit
data-quality caveat. See `docs/results/external_bd_sc_interpretation.md`.

