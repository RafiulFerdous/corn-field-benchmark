# Model Card — Maize Leaf Disease Classifier

Version 1.5 · December 2026 · PyTorch 2.11 / torchvision, CUDA 12.8

## Model details

- **Architecture:** EfficientNet-B0 (`torchvision`, ImageNet-1k pre-trained), classifier replaced with `Dropout(0.3) → Linear(1280, 4)`.
- **Input:** 224 × 224 RGB, ImageNet normalization (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`).
- **Output:** softmax over 4 classes, ordered:
  `gray_leaf_spot`, `common_rust`, `healthy`, `northern_leaf_blight`.
- **Parameters:** 4,012,672 trainable.
- **Inference:** 4-view test-time augmentation (identity, horizontal flip, vertical flip, both), probabilities averaged.
- **Checkpoint:** `experiments/runs/efficientnet_b0_fold<k>_cwls/best.pt` (one per fold; fold 0 is the default demo model).

## Training recipe

- **Loss:** cross-entropy with inverse-frequency class weights and label smoothing 0.1.
- **Optimizer:** Adam, learning rate 1e-4; `ReduceLROnPlateau(factor=0.5, patience=3)` on validation loss.
- **Batch size:** 32; **epochs:** 30 max; **early stopping:** patience 8 on validation loss.
- **Precision:** AMP fp16; deterministic seed 42.
- **Augmentation (train only):** resize 224, horizontal flip, vertical flip, rotation ±12°, colour jitter (brightness 0.2, contrast 0.2).
- **Selection:** checkpoint with the lowest validation loss (never selected on test).

## Data

- **Source:** Kaggle `smaranjitghose/corn-or-maize-leaf-disease-dataset`.
- **Images:** 4,188 (Blight 1,146; Common Rust 1,306; Gray Leaf Spot 574; Healthy 1,162).
- **Deduplication:** perceptual hash (pHash, 64-bit, Hamming ≤ 10) → 4,123 groups; largest group has 6 images.
- **Splits:** stratified group 5-fold CV (`StratifiedGroupKFold`, seed 42). Within each fold: 60% train, 20% validation, 20% test. No pHash group crosses splits.
- **Coverage:** every image is in exactly one test fold; pooled results use all 4,188 out-of-fold predictions once.

## Evaluation protocol

- Accuracy with 95% bootstrap CI (per fold) and 95% t-CI of the 5-fold mean.
- Macro-F1, per-class precision/recall/F1, pooled confusion matrix.
- Paired McNemar test and paired bootstrap for model comparisons.
- Improvements were specified before training (class weights for imbalance, label smoothing, TTA); the test folds were not used for model selection.

## Results (5-fold test, `cwls + TTA`)

| Metric | Value |
|---|---|
| Accuracy (mean ± SD) | **96.92 ± 0.33%** |
| 95% CI of mean | 96.51–97.33% |
| Macro-F1 | 96.03% |
| Pooled accuracy (n = 4,188) | 96.92% |
| Total errors | 129 |

Per class (pooled):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Gray leaf spot | 91.0% | 89.9% | **90.4%** | 574 |
| Common rust | 98.8% | 98.5% | 98.8% | 1,306 |
| Healthy | 99.8% | 100.0% | 99.9% | 1,162 |
| Northern leaf blight | 94.8% | 95.1% | 95.0% | 1,146 |

Error structure: 97 of 129 errors (75%) are Gray leaf spot ↔ Northern leaf
blight; 3 errors fall on images whose near-duplicate carries the opposite label
(see `docs/findings_label_noise.md`).

### Ablation / comparison

| Variant | Accuracy | Macro-F1 |
|---|---|---|
| EfficientNet-B0 baseline (no TTA) | 96.61 ± 0.78% | 95.66% |
| EfficientNet-B0 baseline + TTA | 96.73 ± 0.31% | 95.79% |
| + class weights + label smoothing (no TTA) | 96.78 ± 0.19% | 95.88% |
| + class weights + label smoothing + TTA | **96.92 ± 0.33%** | **96.03%** |
| + 288 px fine-tune + TTA | 97.02 ± 0.45% | 96.15% |
| 3-model ensemble (TTA) | 96.90 ± 0.71% | 96.04% |

The gain over the baseline is **+0.19 pp and not statistically significant**
(McNemar p = 0.33). The main benefit is stability (fold SD 0.78% → 0.33%).
Ensembles do not beat the best single model on this dataset.

### Stage B — resolution ablation (not promoted)

Fine-tuning each fold at 288 px (warm-started from its 224 px cwls checkpoint)
reaches 97.02 ± 0.45% with macro-F1 96.15%. The difference from the 224 px model
is **+0.10 pp (95% CI −0.26 to +0.45), McNemar p = 0.70 — not significant**,
while variance increases (SD 0.33% → 0.45%) and inference is ~3× slower. The
promotion rule was fixed before training, so the 224 px model stays final and
288 px is reported as a negative result.

An earlier 288 px pass was discarded because training and evaluation used
different input normalization (a code bug). Reported Stage B numbers are from the
corrected rerun; checkpoints now record their normalization setting.

### External validation — CD&S field images (zero-shot)

The five frozen 224 px `cwls + TTA` checkpoints were evaluated on the **CD&S**
dataset (Purdue ACRE, July 2020): 1,571 raw field images, **0 exact SHA-256 and
0 pHash matches** against the 4,188 training images. No CD&S image was used for
training, calibration, threshold selection, or model selection. Both the original
CD&S `train` and `test` folders were used because the model is frozen.

| Metric | In-distribution | CD&S field |
|---|---|---|
| Accuracy (full 4-class argmax) | 96.92% | **50.98%** [95% CI 48.0–54.0] |
| Accuracy (restricted to GLS/NLB) | n/a | **56.86%** |
| Macro-F1 (restricted) | 96.03% (4-class) | 48.35% |
| GLS recall | 89.9% | **15.9%** |
| NLB recall | 95.1% | **100.0%** |
| ECE (15 bins) | 7.9% (MCE 9.3%) | 21.4% (MCE 67.2%) |
| Brier / NLL | 0.057 / 0.167 | 0.621 / 1.133 |
| Open-set AUROC (NLS unknown) | n/a | 0.673 |

`n/a` = undefined for that column (restricted accuracy needs missing classes;
open-set AUROC needs unknown-disease images). The in-distribution ECE/Brier/NLL are
computed from the same 4,188 held-out TTA predictions (per-fold ECE 8.4 ± 0.6 pp;
`docs/results/indomain_calibration.md`). The lab error is **under**-confidence
(median confidence ≈ 0.90 at 99.5% accuracy in that bin), the field error is
over-confidence — calibration flips direction, not just magnitude.

Failure structure: the model predicts **NLB for 81% of all known images**
(826/1,020), GLS for only 3%, and `common_rust` for 16% even though CD&S has no
rust. GLS recall collapses to 15.9%, while the 100% NLB recall is explained by
the model calling almost everything NLB. Of 551 unseen NLS images, 56.8% are
called NLB and 42.8% common rust. At 95% acceptance of known images, only 2.9%
of NLS is rejected (AUROC 0.673); temperature scaling lowers ECE only from 21.4%
to 18.7%, so the overconfidence is structural, not a single scalar.

The CD&S original `test` and `train` halves behave identically (51.3% vs 50.7%),
so this is not a split artefact. The result reproduces the published
PlantVillage→CD&S collapse (Ahmad et al., 2023: 47–67%; an independent
PlantVillage study reports GLS 15.25% / NLB 99.60%), which is strong evidence
that the pipeline is correct and the gap is real domain shift.

**Conclusion:** laboratory accuracy does not transfer. GLS is the class that
fails; NLB “success” is a prior collapse. This is the main scientific finding of
the project, not a bug to hide.

### Post-hoc adaptation on CD&S (separate protocol)

This study is **not** a change to the zero-shot headline above. The CD&S `train`
split (786 images) is used only for fitting; all metrics below are computed on
the CD&S `test` split (785 images: 509 known, 276 NLS). No TTA. Five fold
checkpoints are adapted independently; each probe is re-drawn 10 times.

| Setting | Full 4-class | Restricted 2-class | GLS recall | NLB recall | AUROC | NLS rejected @95% |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot (no TTA) | 51.5 ± 1.8% | 59.2 ± 1.7% | 20.6% | 99.8% | 0.597 | 5.1% |
| BN-adapted | 24.7 ± 3.9% | 63.2 ± 2.7% | 77.8% | 47.8% | 0.400 | 3.2% |

Label-free BatchNorm adaptation rebalances GLS/NLB but starts predicting
`healthy` (118/509 known images), so full 4-class accuracy falls sharply. It is
not a deployable fix.

| Features | k/class | 2-class accuracy | GLS recall | NLB recall | AUROC | NLS rejected @95% |
|---|---:|---:|---:|---:|---:|---:|
| Original | 5 | 80.7 ± 2.6% | 75.6% | 86.0% | 0.568 | 6.7% |
| Original | 10 | 84.6 ± 1.8% | 80.3% | 89.1% | 0.575 | 6.9% |
| Original | 20 | 87.1 ± 0.9% | 83.9% | 90.4% | 0.576 | 7.1% |
| BN-adapted | 5 | 76.0 ± 2.7% | 72.7% | 79.5% | 0.599 | 7.3% |
| BN-adapted | 10 | 82.5 ± 1.7% | 78.0% | 87.2% | 0.626 | 8.2% |
| BN-adapted | 20 | 86.2 ± 0.7% | 84.1% | 88.3% | 0.641 | 8.3% |

A few labelled field images largely recover closed-set performance, but NLS
rejection stays near 8%. The frozen features are therefore usable; the missing
piece is an explicitly trained rejection mechanism. The 2-class probe cannot
emit `common_rust` or `healthy`, and the CD&S `test` split was already reported
in the zero-shot analysis, so these numbers are exploratory.

Full results: `docs/results/adaptation_cds_summary.md`,
`docs/results/adaptation_cds_metrics.json`, `docs/results/adaptation_cds_probe.csv`,
`docs/figures/adaptation_cds_curve.png`.

### Post-hoc explicit unknown-class experiment (known-unknown)

This is a second post-hoc follow-up; the zero-shot headline is still unchanged.
A 3-class logistic head is fitted on frozen, L2-normalised features for GLS,
NLB, and **NLS-as-unknown** (`C = 1.0`, fixed before the run). The adaptation
pool is the CD&S `train` split, reduced from 786 to 784 images by removing two
train images that the CD&S internal pHash audit found to be near-duplicates of
test images (Hamming 6 and 8). Metrics are on CD&S `test`, no TTA, 5 fold
checkpoints × 10 support draws. Rejection is evaluated at the 95%
known-acceptance operating point, and known accuracy is conditioned on the
accepted set.

| Features | Known support | NLS support | Known acc (accepted) | GLS recall (accepted) | AUROC | NLS rejected @95% | Unknown precision |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | 5/class | 5 | 81.1% | 73.5% | 0.848 | 42.7% | 80.4% |
| Original | 20/class | 20 | **87.1%** | 81.5% | 0.927 | 67.7% | 87.5% |
| Original | 20/class | all 275 | 86.9% | 80.6% | 0.962 | 81.3% | 89.5% |
| BN-adapted | 5/class | 5 | 77.6% | 75.4% | 0.907 | 61.5% | 86.3% |
| BN-adapted | 20/class | 20 | 86.2% | 83.1% | 0.965 | 83.2% | 89.8% |
| BN-adapted | 20/class | all 275 | 86.1% | 82.4% | **0.983** | **91.0%** | **90.6%** |

Labelling the unknown is the effective fix for this gate: rejection rises from
~8% (2-class probe) to 43–91% at unchanged known acceptance, and accepted known
accuracy stays 77.6–87.1%. Two caveats matter. First, NLS is a *seen unknown*
from the same field site, and the CD&S `test` split was already used for the
headline, so this is a known-unknown result, not open-world OOD. Second, the
`all_unknown` heads are only usable after threshold calibration: at p(unknown) >
0.5 they mark 73–100% of known images as unknown as well. The balanced heads are
better behaved at 0.5 (≤0.25% known rejected, 42–84% NLS rejected) but have lower
AUROC. Accepted-known ECE remains 36–75%, so p(unknown) is useful as a ranking,
not as an absolute risk.

Removing the two cross-split near-duplicates from the adaptation pool changed
AUROC by at most 0.002 and the largest rejection change by 6.3 pp, so
near-duplicate leakage does not drive the result.

Full results: `docs/results/openset_cds_summary.md`,
`docs/results/openset_cds_metrics.json`, `docs/results/openset_cds_probe.csv`,
`docs/figures/openset_cds_curve.png`.

### Post-hoc cross-country field test — BD-SC (Bangladesh)

A second, different-country field set was added after the CD&S results:
Mendeley Data `10.17632/vy629dngm8.1` (Gurudaspur, Natore, Bangladesh; 2,943
original files). It was not used for training, threshold selection, or model
selection. Known classes are GLS, common rust and healthy; bacterial leaf streak
(BLS) and MCMV are treated as unknown. NLB is absent. Leakage audit: 0 exact
matches, 1 pHash match (common rust, Hamming 10) with training, 0 with CD&S;
the one match is excluded, leaving 2,942 images. The 1024 px download cache was
validated on CD&S (−0.10 pp full, 0.00 pp restricted).

| Metric | CD&S | BD-SC full set | BD-SC high-res only (post-hoc) |
|---|---:|---:|---:|
| Images / known | 1,571 / 1,020 | 2,942 / 2,663 | 1,632 / 1,353 |
| Accuracy (full 4-class) | 50.98% | **10.97%** [9.7–12.2] | 10.13% |
| Accuracy (restricted) | 56.86% | **24.60%** [22.9–26.3] | 30.01% |
| Macro-F1 (restricted) | 48.35% | 24.57% | 47.35%* |
| GLS recall (restricted) | 15.9% | 24.3% | 22.8% |
| Rust / healthy recall | — / — | 97.7% / 16.0% | n/a / 90.3% |
| Unknown AUROC | 0.673 | 0.659 | 0.643 |
| Unknown rejected @95% known | 2.9% | 11.1% | 8.6% |
| ECE | 21.4% | 50.6% | — |

\*High-resolution macro-F1 is over GLS and healthy only; rust occurs exclusively
in the 200 px subset. A dash in the high-res column means the metric was not
computed for that view.

The aggregate drop is mostly class composition, not a uniform collapse: CD&S
known images are ~49% NLB (recall ≈ 100%) while BD-SC has no NLB at all and is
56% GLS. Comparable **balanced recall** over shared behaviour is 57.9% on CD&S,
46.0% on the BD-SC full set, and 56.6% on the high-resolution subset. NLB again
acts as the field-image attractor (65% of known BD-SC images predicted NLB), and
GLS recall stays at 23–24%. Healthy is recognised in close-up high-resolution
photos (90.3%) but not in the archive's 200 px population (4.0%).

Important data-quality caveat: the archive contradicts its own description.
1,311 of 2,943 files are exactly **200×200 px PNGs** (129 rust, 288 GLS, 894
healthy), although the page calls all images high-resolution and lists 7,500
augmented images that are absent from the zip. There are 1,168 within-set pHash
pairs (20 spanning different classes). A resolution probe shows downscaling does
not explain the failure: CD&S and large BD healthy photos keep 59.1% and 96.5%
restricted accuracy at 200 px, while the native-200 healthy files stay at 13.5%
even when upscaled 4×. The 200 px subset is therefore a different capture
population, not a thumbnail artefact.

Full analysis: `docs/results/external_bd_sc_summary.md`,
`docs/results/external_bd_sc_interpretation.md`,
`docs/results/external_bd_sc_robustness.md`,
`docs/results/external_bd_sc_resolution_probe.json`.

## Intended use

- **Intended:** research benchmark and decision-support demo for identifying
  maize leaf disease from a single leaf photo.
- **Not intended:** autonomous diagnosis, pesticide recommendation without
  agronomist review, use on other crops, or use on severely blurred/occluded
  images.

## Limitations

1. **Label noise:** the Kaggle copy contains byte-identical images with different
   labels and 5 pHash groups with contradictory labels, so ~97% is near the
   annotation ceiling of this dataset.
2. **Curated domain:** leaf-centred images on clean backgrounds; field
   performance will be lower.
3. **No severity estimate:** predicts disease identity, not severity.
4. **Calibration / OOD:** softmax confidence is badly calibrated in the field
   (ECE 21.4%) and does not separate unseen NLS from NLB (AUROC 0.673). Do not
   use confidence as a safety gate without an explicit rejection layer. A
   post-hoc rejection head trained with NLS as an unknown class reaches 43–91%
   rejection at 95% known acceptance, but only for a *seen* unknown from the same
   field site; truly novel diseases remain untested.
5. **Field accuracy is low:** on independent CD&S field images, full 4-class
   accuracy is 50.98% and restricted GLS/NLB accuracy is 56.86%; GLS recall is
   only 15.9%. On a second, different-country archive (BD-SC, Bangladesh) the
   pre-specified full set gives 10.97% full-frame and 24.60% restricted, with
   healthy 90.3% on close-up high-resolution photos but 4.0% on the archive's
   200 px subset. The model is a laboratory benchmark, not a field-ready
   product. A few-shot field probe reaches 87.1% restricted accuracy, and adding
   NLS as an explicit unknown class raises rejection to 83.2–91.0% in the
   known-unknown setting.
6. **Single geography / single source, and messy public data:** training is
   Kaggle (PlantVillage + PlantDoc); external validation is one US site and one
   season plus one Bangladeshi archive. Neither is field data we collected
   ourselves, and neither represents the full target deployment population. The BD-SC archive also contains inconsistent 200×200 px
   files and cross-class near-duplicates, so it is a stress test rather than a
   clean benchmark.
7. **Class imbalance:** Gray leaf spot has 574 images vs 1,306 for Common rust.

## Ethics

- Farmer photos require informed consent; strip GPS metadata before sharing.
- Treatment guidance must come from reviewed agricultural sources.
- Always present the output as decision support, not a replacement for expert
  diagnosis.

## How to use

```bash
# train one fold
python src/train_torch.py --config configs/efficientnet_b0.yaml --class-weights --label-smoothing 0.1

# evaluate with TTA
python src/evaluate_torch.py --model experiments/runs/efficientnet_b0_fold0_cwls/best.pt \
    --split data/splits/split_fold_0.csv --tta

# full 5-fold reproduction
powershell -ExecutionPolicy Bypass -File scripts/run_stage_a.ps1

# post-hoc CD&S adaptation study
python src/adapt_external.py

# post-hoc CD&S explicit unknown-class experiment
python src/openset_external.py --folds 5 --repeats 10 --k-values 5,10,20
```

## Hardware / runtime

NVIDIA GTX 1650 Super (4 GB), AMD/Intel host, Windows 11. EfficientNet-B0
trains at roughly 40 s/epoch (224 px, batch 32, AMP); one fold stops in
15–25 min. Full Stage A (5 folds + TTA + ensembles) took about 2.5 h.
The 288 px ablation (batch 16) adds about 2 h for training plus 15 min for
evaluation.
