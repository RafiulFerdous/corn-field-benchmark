# BD-SC cross-country field test — interpretation

**Status:** post-hoc, additional external test. It does **not** replace the
pre-registered CD&S headline (50.98% full / 56.86% restricted).
**Data:** Mendeley Data, DOI `10.17632/vy629dngm8.1`, 2,943 original files.
**Model:** frozen 5-fold EfficientNet-B0 ensemble, 224 px, class weights +
label smoothing + 4-view TTA. No BD-SC image was used for training, threshold
selection, or model selection.

---

## 1. What was fixed before looking at any BD-SC accuracy

Written into `src/download_external_bd.py` and `src/evaluate_external_bd.py`
before the download finished:

1. All five archive classes are evaluated; no size or quality filtering.
2. Known for the frozen model: gray leaf spot (0), common rust (1), healthy (2).
   NLB (3) does not occur in this field set.
3. Unknown: bacterial leaf streak and MCMV. Neither exists in training.
4. Leakage audit uses SHA-256 and pHash (Hamming ≤ 10) on the **original**
   archive bytes, against both the 4,188 training images and all 1,571 CD&S
   images. Flagged BD images are excluded by default.
5. Primary operating point for unknown rejection: 95% known acceptance.
6. Full 2,943-image set is the pre-specified result. Subsets are post-hoc.

The 1024 px download cache was chosen for disk space. It was validated by
replaying the CD&S headline through the identical cache:
**50.88% full / 56.86% restricted vs 50.98% / 56.86% on originals**
(Δ −0.10 / 0.00 pp). This control is in
`docs/results/external_cds_cache1024_control.json`.

---

## 2. The archive does not match its own description

The Mendeley page says:

- 2,943 **high-resolution** field images from Gurudaspur, Natore, Bangladesh;
- 7,500 augmented images exist **separately**.

What the public zip actually contains:

| Finding | Count |
|---|---:|
| Files in archive | 2,943 |
| Files at exactly **200×200 px** (all PNG) | **1,311** |
| — common rust | 129 / 129 |
| — gray leaf spot | 288 / 1,497 |
| — healthy | 894 / 1,038 |
| Augmented files | **0** |
| Within-set pHash pairs (Hamming ≤ 10) | 1,168 |
| — pairs spanning different classes | 20 |
| Exact SHA-256 matches with training / CD&S | 0 / 0 |
| pHash matches with training / CD&S | 1 / 0 |

The one training match is a common-rust image at Hamming 10; it is excluded,
leaving 2,942 images. This is the only training-overlap exclusion.

The 200×200 files are not thumbnails of the large photos: **no small–large
near-duplicate pair exists** in the archive (all 1,168 pairs are small–small or
large–large). They are a separate capture/source population.

### Resolution is not the explanation

Post-hoc probe on the same frozen fold-0 checkpoint + TTA
(`docs/results/external_bd_sc_resolution_probe.json`):

| Images | Normal pipeline | Downscaled to 200 px |
|---|---:|---:|
| CD&S known (1,020) restricted acc. | 59.8% | **59.1%** |
| BD large healthy (144) restricted acc. | 88.2% | **96.5%** |
| BD native-200 healthy (894), upscaled 4× | **13.5%** | — |

Downscaling does not hurt CD&S or the large BD photos. The native-200 healthy
files stay at ~13% even when upscaled 4×. Therefore the collapse on that subset
is **content / capture style, not pixel count**.

---

## 3. Pre-specified full-set result (n = 2,942)

### Closed set (known images, n = 2,663)

| View | Accuracy | 95% CI | Macro-F1 |
|---|---:|---|---:|
| Full 4-class argmax | **10.97%** | 9.7–12.2% | 18.81% |
| Restricted 3-class argmax | **24.60%** | 22.9–26.3% | 24.57% |

| Known class | Support | Recall (restricted) | F1 (restricted) |
|---|---:|---:|---:|
| Gray leaf spot | 1,497 | 24.3% | 37.1% |
| Common rust | 128 | 97.7% | 12.6% |
| Healthy | 1,038 | 16.0% | 24.0% |

Predictions on the 2,663 known images: GLS 42, rust 662, healthy 218,
**NLB 1,741 (65%)**. The model uses NLB as a general field-image attractor,
exactly the failure seen on CD&S.

### Open set (BLS 190 + MCMV 89 as unknown)

| Score | AUROC | AUPR | Unknown rejected @95% known | Known accepted @95% unknown |
|---|---:|---:|---:|---:|
| MSP over all 4 classes | 0.659 | 0.154 | 11.1% | 17.9% |
| MSP over 3 known classes | 0.305 | 0.063 | 0.0% | 4.5% |

Per unknown class at the 95% known-acceptance point: BLS 7.9%, MCMV 18.0%.
The model has almost no ability to reject genuinely novel diseases in this
field population.

### Calibration

ECE **50.6%**, MCE 93.8%, Brier 1.1439, NLL 2.2258. The temperature search hits
its upper bound T = 10.0; post-temperature ECE is still 17.6 ± 1.2%. The model
is severely over-confident on BD-SC.

### Fold spread

Per-checkpoint means: full 11.61 ± 1.59%, restricted 29.65 ± 7.59%, AUROC
0.611 ± 0.062. The ensemble is more conservative than individual checkpoints
(24.60% restricted), because averaging shrinks the dominant NLB logit. Fold SD
is not an independent CI: the five checkpoints share most of their training data.

---

## 4. Why the aggregate is not directly comparable to CD&S

The class composition differs:

| | CD&S known | BD-SC known |
|---|---:|---:|
| NLB share | 48.7% (recall ≈ 100%) | 0% |
| GLS share | 51.3% (recall 15.9%) | 56.2% (recall 24.3%) |
| Healthy share | 0% | 39.0% (recall 16.0%) |

CD&S restricted accuracy is inflated by NLB, a class the model detects almost
perfectly on field images. BD-SC has no NLB ground truth, so every NLB
prediction is an error, and its known set is dominated by GLS, the class the
model fails on in both datasets.

A fairer comparison is **balanced recall** over shared behaviour:

- CD&S: mean(15.9% GLS, 100% NLB) = **57.9%**
- BD-SC full set: mean(24.3% GLS, 97.7% rust, 16.0% healthy) = **46.0%**
- BD-SC high-resolution subset: mean(22.8% GLS, 90.3% healthy) = **56.6%**

So the model's two-class field behaviour is stable across countries
(~57–58% balanced recall); the headline drop from 56.9% to 24.6% is mostly
composition plus a real healthy failure on the 200 px population.

---

## 5. Post-hoc robustness views

Full table in `docs/results/external_bd_sc_robustness.md`.

| View | n | Acc full | Acc restricted | Macro-F1 | AUROC | Unknown rej. @95% |
|---|---:|---:|---:|---:|---:|---:|
| Full set (pre-specified) | 2,942 | 10.97% | 24.60% | 24.57% | 0.659 | 11.1% |
| High-resolution only (≥1000 px) | 1,632 | 10.13% | 30.01% | 47.35% | 0.643 | 8.6% |
| 200 px files only | 1,310 | 11.83% | 19.01% | 21.76% | n/a | n/a |

High-resolution macro-F1 is over GLS and healthy only (all rust images are in the
200 px subset); the full-set and 200 px macro-F1 cover all three known classes.

Per-class restricted recall:

| View | GLS | Rust | Healthy |
|---|---:|---:|---:|
| Full set | 24.3% | 97.7% | 16.0% |
| High-resolution | 22.8% | n/a (no large rust files) | 90.3% |
| 200 px | 30.6% | 97.7% | 4.0% |

Duplicate-cluster-weighted (each pHash cluster total weight 1):

| View | Acc full | Acc restricted | AUROC |
|---|---:|---:|---:|
| Full set | 17.31% | 30.72% | 0.671 |
| High-resolution | 17.44% | 35.69% | 0.651 |
| 200 px | 17.19% | 26.02% | n/a |

The conclusions survive cluster weighting: GLS fails, healthy succeeds only on
close-up high-resolution photos, and rust succeeds only on the 200 px subset
(the only place it exists).

---

## 6. What this does and does not show

**Shows**

- The lab-to-field gap is not a single-site artefact: on a different country,
  site, season and disease set, the frozen model still collapses on GLS and
  still uses NLB as a field-image attractor.
- Healthy maize is recognisable in close-up field photos (90% restricted
  recall), but not in the 200 px capture population (4%).
- Unknown-disease rejection remains near-useless: 11% of BLS/MCMV rejected at
  95% known acceptance, AUROC 0.659.
- Calibration degrades severely out of domain (ECE 50.6%).
- Public agricultural datasets can be internally inconsistent; the archive
  contradicts its own description (1,311 files at 200×200 px, no augmented
  files, 20 cross-class near-duplicate pairs). This is itself a
  research-relevant finding for dataset curation.

**Does not show**

- That the model is useless everywhere: rust and close-up healthy transfer.
- That BD-SC is a clean independent benchmark. It is a stress test.
- That the 200 px images are mislabelled. They are a different capture style;
  labels were not re-annotated.
- An estimate of performance on arbitrary novel diseases: BLS and MCMV come
  from one site and one season.

---

## 7. Honest claim for the application

> A leakage-safe, in-distribution benchmark (96.92%) does not survive the
> field. On CD&S the frozen model reaches 50.98% full-frame, and on a
> different-country Bangladeshi archive only 10.97% full-frame / 24.60% restricted.
> The failure is structured, not random: NLB acts as a field-image attractor,
> GLS recall stays near 20–25%, and unknown-disease rejection is weak. The
> cross-country archive also exposes dataset-quality problems (inconsistent
> resolution subsets and cross-class duplicates) that are usually invisible in
> papers reporting only clean accuracy.

This supports the planned contribution: **leakage-safe evaluation plus
explicit field-shift characterisation**, not another leaderboard number.

---

## 8. Reproduction

```powershell
# download originals only + leakage audit (resume-safe)
.\.venv\Scripts\python.exe src\download_external_bd.py --workers 8

# frozen 5-fold zero-shot evaluation
.\.venv\Scripts\python.exe src\evaluate_external_bd.py --folds 5

# summary only (no inference)
.\.venv\Scripts\python.exe src\evaluate_external_bd.py --summary-only

# post-hoc robustness views and resolution probe
.\.venv\Scripts\python.exe src\analyze_bd_robustness.py
.\.venv\Scripts\python.exe src\probe_bd_resolution.py
```

Outputs: `docs/results/external_bd_sc_*` (metrics, per-fold, predictions,
summary, robustness, resolution probe, run log) and
`docs/figures/external_bd_sc_*.png`.
