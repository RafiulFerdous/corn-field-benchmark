# Leakage-Safe Evaluation of Deep Learning Models for Maize Leaf Disease Classification: A Five-Fold Benchmark, Label-Noise Audit, and Field Validation

> Draft for an MS application / short paper. Numbers match
> `docs/results/final_comparison.csv`, `docs/results/external_cds_summary.md`,
> `docs/results/adaptation_cds_summary.md`,
> `docs/results/openset_cds_summary.md`, and
> `docs/results/external_bd_sc_summary.md` (post-hoc cross-country test).
> Placeholders have been replaced with verified references; re-check page
> numbers and author initials before submission.

## Abstract

Deep-learning papers on maize leaf disease routinely report accuracies above 99%,
but those numbers are often obtained with random image-level splits on curated
datasets, where near-duplicate photographs appear in both training and test sets.
We rebuild a 2020 undergraduate project as a leakage-controlled benchmark on the
Kaggle *Corn or Maize Leaf Disease* dataset (4,188 images, four classes). Images
are deduplicated with perceptual hashing, splits are produced with stratified
grouped 5-fold cross-validation, and every image is tested exactly once. We
benchmark a custom CNN, EfficientNet-B0, and MobileNetV3-Small, then evaluate
class weighting, label smoothing, test-time augmentation (TTA), and probability
ensembling. EfficientNet-B0 with class weights, label smoothing, and TTA reaches
**96.92 ± 0.33% accuracy** (95% CI of the mean 96.51–97.33%) and **96.03%
macro-F1**. The gain over the unweighted baseline is +0.19 pp and not
statistically significant (McNemar p = 0.33). A 288 px fine-tune adds only
+0.10 pp (p = 0.70), so the simpler 224 px model is retained. Error analysis
shows that 97 of 129
errors are Gray leaf spot ↔ Northern leaf blight, and that the dataset contains
byte-identical images with contradictory labels. We argue that ~97% is close to
the annotation ceiling of this dataset, and that label auditing—not further
architecture search—is the appropriate next step. Finally, we freeze the model
and test it zero-shot on the independent CD&S field dataset (1,571 images, 0
exact and 0 perceptual-hash matches with training). Full 4-class accuracy falls
from 96.92% to **50.98%** (restricted GLS/NLB: 56.86%), Gray leaf spot recall
collapses from 89.9% to **15.9%**, and confidence is severely miscalibrated
(ECE 21.4%). A second, different-country field test on a Bangladeshi archive
(BD-SC; 2,942 files after leakage audit) gives 10.97% full-frame and 24.60%
restricted accuracy, but this aggregate is dominated by class composition: the
balanced recall over shared behaviour is 46.0% (56.6% on high-resolution photos),
and the archive itself is inconsistent, with 1,311 of 2,943 files at exactly
200×200 px despite being described as high-resolution. The collapse reproduces
published controlled-to-field results, and shows that the headline benchmark
measures dataset difficulty rather than field readiness. In a separate post-hoc adaptation study that uses the CD&S `train`
split for fitting and `test` for reporting, label-free BatchNorm re-estimation
only rebalances the class prior (GLS recall 20.6% → 77.8% but full 4-class
accuracy 51.5% → 24.7%), whereas a frozen-backbone probe trained on 20 labelled
field images per class reaches **87.1%** GLS/NLB accuracy and **83.9%** GLS
recall. That probe still rejects only ~8% of NLS at 95% known acceptance. Adding
NLS as an explicit unknown class raises rejection to **43–62%** with five
labelled NLS images and **68–83%** with twenty, while accepted known accuracy
remains 78–87%. Because NLS is a *seen unknown* from the same field site, this
is a known-unknown result, not proof of general out-of-distribution rejection.

## 1. Introduction

Maize is a staple crop for smallholder farmers, and foliar diseases such as
Northern leaf blight, Gray leaf spot, and Common rust cause substantial yield
losses; pathogens and pests remove an estimated 22.5% of attainable global
maize yield (Savary et al., 2019). Smartphone-based diagnosis could
support timely treatment, and convolutional neural networks have repeatedly
shown high accuracy on curated leaf datasets (Mohanty et al., 2016; Ferentinos,
2018; Too et al., 2019).

However, reported accuracies are difficult to compare. Datasets are small and
curated, augmentation is sometimes applied before splitting, and near-duplicate
images can cross train/test boundaries, inflating scores. The original version of
this project followed that pattern: it reported 99.68% on a single random split
with an architecture/loss mismatch. Rebuilding it rigorously is therefore both a
methodological exercise and a test of how much of the headline number survives.

**Contributions.**

1. A leakage-controlled protocol: pHash deduplication, grouped stratification,
   and five disjoint test folds covering all 4,188 images exactly once.
2. A fair comparison of three architectures under identical splits, with
   bootstrap confidence intervals and paired significance tests.
3. An honest ceiling analysis: class weighting, label smoothing, TTA, ensembles,
   and a 288 px resolution ablation are tested; a label-noise audit explains why
   accuracy saturates.
4. A leakage-audited external validation on CD&S field imagery, quantifying the
   lab-to-field gap and the open-set behaviour on an unseen disease.
5. A post-hoc adaptation study showing that a few labelled field images recover
   closed-set performance.
6. A post-hoc explicit unknown-class experiment showing that 5–20 labelled NLS
   examples raise rejection at 95% known acceptance from ~8% to 43–83%, while
   preserving 78–87% accepted known accuracy.

## 2. Related work

PlantVillage-style datasets enabled early CNN results above 95% (Hughes &
Salathé, 2015; Mohanty et al., 2016). Transfer learning from ImageNet then
became standard, with fine-tuned VGG/Inception/ResNet models dominating
(Ferentinos, 2018; Too et al., 2019). Barbedo argued that dataset size,
background variation, and annotation quality—not architecture—often limit
field performance (Barbedo, 2018). Our work follows that critique:
we hold the architecture comparison fixed and quantify the effect of evaluation
protocol and label quality.

## 3. Data and methods

### 3.1 Dataset and deduplication

The Kaggle *Corn or Maize Leaf Disease* dataset contains 4,188 images in four
classes: Northern leaf blight (1,146), Common rust (1,306), Gray leaf spot (574),
and Healthy (1,162). Class imbalance is moderate (2.3:1).

We compute a 64-bit perceptual hash (pHash) for every image and union images with
Hamming distance ≤ 10. This yields 67 duplicate pairs, 4,123 groups, and a
largest group of 6 images. Two pairs are byte-identical (same SHA-256) yet carry
different labels—direct evidence of annotation noise.

### 3.2 Split protocol

We use `StratifiedGroupKFold` (5 folds, seed 42) with groups defined by pHash.
Within each fold, images are split 60/20/20 into train/validation/test. No group
crosses a split boundary, and every image appears in exactly one test fold, so
pooled results are computed over all 4,188 out-of-fold predictions.

### 3.3 Models and training

Three models are compared: a three-block custom CNN (110K parameters),
EfficientNet-B0 (4.0M), and MobileNetV3-Small (1.5M), the latter two pre-trained
on ImageNet. Inputs are 224 × 224; training uses Adam (lr 1e-4), batch size 32,
at most 30 epochs, early stopping on validation loss (patience 8), and
`ReduceLROnPlateau` (factor 0.5, patience 3). Augmentation is horizontal/vertical
flip, rotation ±12°, and colour jitter. The custom CNN uses lr 1e-3 and 40 epochs.

Two training variants are evaluated:

- **Baseline:** unweighted cross-entropy.
- **cwls:** class weights proportional to inverse frequency plus label smoothing
  0.1, motivated a priori by the class imbalance.

At inference we average softmax probabilities over four views (identity,
horizontal flip, vertical flip, both). Ensembles average the probabilities of
the three models per fold. To isolate the effect of input resolution, we also
fine-tune each fold's cwls checkpoint at 288 × 288 for up to 8 epochs
(lr 5e-5, batch 16, same loss); the promotion rule required a significant
McNemar test (p < 0.05) before this variant could replace the 224 px model.

### 3.4 Metrics and statistics

We report accuracy, macro-F1, per-class precision/recall/F1, and a pooled
confusion matrix. Per-fold 95% CIs use the bootstrap (1,000 resamples); the
5-fold mean CI uses a t-distribution. Model differences are tested with a paired
bootstrap and McNemar's test on pooled predictions.

### 3.5 External validation protocol (fixed before evaluation)

The Kaggle source was built from PlantVillage and PlantDoc, so PlantDoc is not
independent. We therefore use **CD&S** (Corn Disease and Severity; Purdue ACRE,
July 2020), which was collected separately and is not part of the Kaggle source
(Ahmad et al., 2021, 2023). We use only `Dataset_Original` raw field
images: 1,571 images (GLS 523, NLB 497, NLS 551; the paper reports 1,597 and the
public OSF copy is 26 smaller). The original CD&S `train`/`test` folders are
retained as metadata but both are evaluated, because the model is frozen and no
CD&S image is used for fitting.

GLS maps to class 0 and NLB to class 3. NLS is absent from training and is
treated as an unknown class in an open-set analysis. CD&S has no `common_rust`
or `healthy` images, so those predictions count as errors in the full 4-class
view; we additionally report a restricted GLS/NLB argmax as an upper bound.

Before scoring, every external image is SHA-256-hashed and compared with the
4,188 training images, and a 64-bit pHash comparison uses Hamming ≤ 8. Any match
would be inspected and excluded. Zero exact and zero perceptual matches were
found. The five frozen 224 px `cwls + TTA` checkpoints are applied without any
retraining, threshold tuning, or model selection. We report full and restricted
accuracy with bootstrap CIs, per-class recall, a 2×4 confusion matrix, open-set
AUROC and rejection at a 95% known-acceptance operating point, and calibration
(ECE, MCE, Brier, NLL, cross-validated temperature scaling).

### 3.6 Post-hoc adaptation protocol

The zero-shot protocol above was fixed before evaluation and is not changed.
A separate, explicitly post-hoc study asks how much field data is required to
recover the collapsed class. The CD&S `train` split (786 images) is the
adaptation pool; the `test` split (785 images) is the evaluation set and is
never fitted. All five frozen checkpoints are adapted independently, without
TTA, so the zero-shot baseline is recomputed with the same pipeline.

Two methods are compared. (i) **BatchNorm adaptation**: running statistics are
reset and re-estimated on unlabeled target images; weights and the 4-class head
are unchanged. (ii) **Few-shot probe**: the backbone is frozen and an L2 logistic
head is fitted on *k* ∈ {5, 10, 20} labelled field images per known class;
the regularisation constant is chosen by leave-one-out on the support set only.
NLS is excluded from the support set, so it remains the open-set unknown. Each
probe is re-drawn 10 times with different support images, and results are
aggregated first within folds, then across folds. The 2-class probe cannot emit
`common_rust` or `healthy`, so it is compared only with the restricted baseline;
its remaining deployment question is NLS rejection.

### 3.7 Post-hoc explicit unknown-class protocol

This follow-up is also post-hoc and does not alter the zero-shot headline.
It asks whether *labelling the unknown* fixes the safety gate. The adaptation
pool is the CD&S `train` split, reduced from 786 to 784 images by removing two
train images that the CD&S internal pHash audit found to be near-duplicates of
test images (Hamming 6 and 8); the test split is unchanged. A 3-class logistic
head is fitted on frozen, L2-normalised features for GLS (0), NLB (3), and
NLS-as-unknown (4). The regularisation strength is fixed at C = 1.0, so no
target-domain hyperparameter search is performed.

Two label regimes are compared: **balanced**, with *k* ∈ {5, 10, 20} images per
class including NLS; and **all_unknown**, with *k* GLS/NLB images plus all 275
NLS train images. Each support set is re-drawn 10 times; five fold checkpoints
and both original and BN-adapted features are evaluated, without TTA. The
unknown score is p(NLS), and AUROC, unknown precision, and rejection are computed
on all 785 test images. Rejection is reported at the 95% known-acceptance
operating point, and known accuracy is additionally conditioned on the accepted
set, because a gate that rejects most known images can otherwise look accurate.

### 3.8 Post-hoc cross-country protocol

This second external test was added after the CD&S analyses and is explicitly
post-hoc. It uses the Mendeley *Seasonal Corn Leaf Disease Dataset*
(DOI 10.17632/vy629dngm8.1; Gurudaspur, Natore, Rajshahi, Bangladesh; 2,943
files) (Ahmad, 2025). No image from this archive was used for training,
threshold selection, or model selection. Known classes are Gray leaf spot (0),
Common rust (1), and Healthy (2); Bacterial Leaf Streak and Maize Chlorotic
Mottle Virus are treated as unknown. NLB is absent, so any NLB prediction is an
error in the closed-set view.

The protocol was fixed before scoring: all five archive classes, no size or
quality filtering; SHA-256 and pHash (Hamming ≤ 10) audits against both the
4,188 training images and 1,571 CD&S images; flagged images excluded; the 95%
known-acceptance operating point for rejection. The full 2,943-image set is the
pre-specified result. The archive was downloaded as original files only (the
description mentions 7,500 augmented images, but none are in the public zip).
A 1024 px download cache was validated by replaying the CD&S headline through
the same pipeline (−0.10 pp full, 0.00 pp restricted).

Subgroup analyses by resolution and pHash cluster are reported only as post-hoc
data-quality sensitivity checks, because the archive contains 1,311 files at
exactly 200×200 px even though the description calls all images
high-resolution. A resolution probe (downscaling CD&S and large BD-SC photos to
200 px) tests whether the cache or pixel count explains any failure.

## 4. Results

### 4.1 Main comparison

| Model / variant | Accuracy (mean ± SD) | 95% CI of mean | Macro-F1 |
|---|---|---|---|
| **EfficientNet-B0 + cwls + TTA** | **96.92 ± 0.33%** | 96.51–97.33% | **96.03%** |
| EfficientNet-B0 + cwls + TTA @ 288 px | 97.02 ± 0.45% | 96.45–97.58% | 96.15% |
| 3-model ensemble (TTA) | 96.90 ± 0.71% | 96.01–97.78% | 96.04% |
| EfficientNet-B0 + TTA | 96.73 ± 0.31% | 96.34–97.12% | 95.79% |
| EfficientNet-B0 baseline | 96.61 ± 0.78% | 95.64–97.58% | 95.66% |
| MobileNetV3-Small + TTA | 95.75 ± 0.88% | 94.65–96.85% | 94.61% |
| Custom CNN baseline | 93.65 ± 0.84% | 92.60–94.70% | 91.81% |

EfficientNet-B0 is significantly better than MobileNetV3-Small (+1.17 pp,
p = 1.5 × 10⁻⁵) and the custom CNN (+3.41 pp, p = 1.2 × 10⁻¹⁹). The cwls
improvement over the unweighted baseline, however, is +0.19 pp with a 95% CI of
−0.14 to +0.53 pp and McNemar p = 0.33: **not significant**. TTA contributes a
small, consistent gain; the ensemble does not beat the best single model.

### 4.2 Per-class behaviour

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Gray leaf spot | 91.0% | 89.9% | 90.4% | 574 |
| Common rust | 98.8% | 98.5% | 98.8% | 1,306 |
| Healthy | 99.8% | 100.0% | 99.9% | 1,162 |
| Northern leaf blight | 94.8% | 95.1% | 95.0% | 1,146 |

Gray leaf spot is the bottleneck. It is also the smallest class, but class
weighting moves its F1 only from 89.7% to 90.4%, which suggests that imbalance is
not the main cause.

### 4.3 Error and label-noise analysis

The final model makes 129 errors on 4,188 images. 97 (75%) are Gray leaf spot ↔
Northern leaf blight; the remaining errors are scattered. Five pHash groups
contain images labeled as two different classes, and two pairs are byte-identical
with conflicting labels. Three of the model's 129 errors fall on images whose
duplicate carries the opposite label—including `Corn_Gray_Spot (564).jpg`, which
the model confidently calls Northern leaf blight. In these cases the model's
prediction is at least as plausible as the dataset annotation.

### 4.4 Resolution ablation (288 px)

Fine-tuning each fold at 288 px raises accuracy to 97.02 ± 0.45% (macro-F1
96.15%), a gain of +0.10 pp over 224 px (95% CI −0.26 to +0.45; McNemar
p = 0.70). The gain is not significant, fold-to-fold variance increases
(0.33% → 0.45%), and inference cost roughly triples. The promotion rule fixed
before the experiment therefore keeps the 224 px model as final; the 288 px
result is reported as a negative ablation. An earlier 288 px pass was discarded
after a normalization mismatch between training and evaluation was found, so the
reported numbers come from the corrected rerun.

### 4.5 Training behaviour

The custom CNN reached the 40-epoch cap in every fold, so its result is a lower
bound rather than a converged baseline. MobileNetV3-Small selected its best
checkpoint at epoch 6–9. EfficientNet-B0 was less stable: the best validation
epoch ranged from 4 to 30 across folds, and the larger fold-to-fold variance of the baseline
(σ = 0.78%) is reduced by class weighting and label smoothing (σ = 0.33%), even
though mean accuracy barely changes.

### 4.6 External validation on CD&S

Under the leakage-audited, zero-shot protocol, the frozen model retains little of
its laboratory accuracy (Table 4).

| Metric | In-distribution | CD&S field |
|---|---|---|
| Accuracy, full 4-class argmax | 96.92% | **50.98%** (95% CI 48.0–54.0) |
| Accuracy, restricted GLS/NLB | n/a | **56.86%** |
| Macro-F1, restricted | 96.03% (4-class) | 48.35% |
| Gray leaf spot recall | 89.9% | **15.9%** (83/523) |
| Northern leaf blight recall | 95.1% | **100.0%** (497/497) |
| ECE (15 bins) / MCE | 7.9% / 9.3% | 21.4% / 67.2% |
| Brier / NLL | 0.057 / 0.167 | 0.621 / 1.133 |
| Open-set AUROC (NLS unknown) | n/a | 0.673 (95% CI 0.647–0.699) |

`n/a`: not defined for the in-distribution column — restricted accuracy requires an
external set with absent classes, and open-set AUROC requires unknown-disease
images, neither of which the internal test contains. In-distribution calibration is
computed from the same 4,188 held-out TTA predictions used for the 96.92% headline
(per-fold ECE 8.4 ± 0.6 pp).

The failure is structured, not diffuse. The model predicts NLB for 826 of 1,020
known images (81%), GLS for 32 (3%), and `common_rust` for 162 (16%), although
CD&S contains no rust. Of 523 GLS images, 153 are called rust and 338 NLB; only
83 are correct. NLB recall is 100% only because almost everything is called NLB.
The original CD&S `test` and `train` halves behave almost identically (51.3% vs
50.7%), so the result is not a split artefact.

Calibration shifts direction as well as magnitude. In distribution the model is
**under**-confident (ECE 7.9%): label smoothing and four-view averaging place 73%
of predictions in a 0.87–0.93 confidence bin where accuracy is 99.5%. On CD&S it is
over-confident (ECE 21.4%), and temperature scaling moves ECE only to 18.7%, so the
error is per-class structure rather than a single scale factor.

Open-set behaviour is equally weak. NLS is an unseen class visually similar to
NLB: 56.8% of NLS images are called NLB and 42.8% `common_rust`. AUROC is 0.673,
and at an operating point that accepts 95% of known images only 2.9% of NLS is
rejected. Conversely, rejecting 95% of NLS would require accepting only 28.6% of
known images. Calibration is poor: ECE is 21.4% and MCE 67.2% (Brier 0.621, NLL
1.133). Cross-validated temperature scaling (T = 1.59) lowers ECE only to 18.7%
± 4.6 pp, so the overconfidence is structural rather than a single scale error.

Across the five checkpoints, full accuracy is 51.71 ± 1.71%, restricted accuracy
58.63 ± 1.05%, AUROC 0.615 ± 0.033, and ECE 22.1 ± 2.6 pp. The five-model
ensemble does not improve over the mean checkpoint (50.98% vs 51.71%),
consistent with correlated errors.

### 4.7 Post-hoc adaptation on CD&S

Label-free BatchNorm adaptation shifts the class prior but does not produce a
usable model (Table 5). It raises GLS recall from 20.6% to 77.8% at the cost of
NLB recall (99.8% → 47.8%) and full 4-class accuracy (51.5% → 24.7%): the
adapted model assigns 118 of 509 known test images to `healthy`, a class absent
from CD&S. Restricted accuracy improves only +4.0 pp (59.2% → 63.2%), and
open-set AUROC falls from 0.597 to 0.400. BN adaptation therefore confirms that
appearance shift is real but cannot be fixed by statistics alone.

| Setting | Full 4-class | Restricted 2-class | GLS recall | NLB recall | AUROC | NLS rejected @95% |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot (no TTA) | 51.5 ± 1.8% | 59.2 ± 1.7% | 20.6% | 99.8% | 0.597 | 5.1% |
| BN-adapted | 24.7 ± 3.9% | 63.2 ± 2.7% | 77.8% | 47.8% | 0.400 | 3.2% |

The few-shot probe is much more effective (Table 6). With only five labelled
field images per class, restricted accuracy rises from 59.2% to 80.7% and GLS
recall from 20.6% to 75.6%; at 20 shots the model reaches 87.1% accuracy and
83.9% GLS recall. Original features are slightly stronger on accuracy, while
BN-adapted features give better open-set separation (AUROC 0.641 vs 0.576 at
k = 20). Crucially, neither variant solves rejection: at 95% known acceptance
only 6.7–8.3% of NLS is rejected, barely above the zero-shot rate.

| Features | k/class | 2-class accuracy | Balanced accuracy | GLS recall | NLB recall | AUROC | NLS rejected @95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 5 | 80.7 ± 2.6% | 80.8% | 75.6% | 86.0% | 0.568 | 6.7% |
| Original | 10 | 84.6 ± 1.8% | 84.7% | 80.3% | 89.1% | 0.575 | 6.9% |
| Original | 20 | 87.1 ± 0.9% | 87.2% | 83.9% | 90.4% | 0.576 | 7.1% |
| BN-adapted | 5 | 76.0 ± 2.7% | 76.1% | 72.7% | 79.5% | 0.599 | 7.3% |
| BN-adapted | 10 | 82.5 ± 1.7% | 82.6% | 78.0% | 87.2% | 0.626 | 8.2% |
| BN-adapted | 20 | 86.2 ± 0.7% | 86.2% | 84.1% | 88.3% | 0.641 | 8.3% |

These results localise the failure: the frozen features already separate GLS
from NLB in the field domain, so the zero-shot collapse is primarily a
decision-boundary and class-prior error. Safe deployment is a different problem
and requires a model trained to recognise unknown classes.

### 4.8 Post-hoc explicit unknown-class experiment

Labelling the unknown changes the safety picture sharply (Table 7). The same
frozen features and the same 95% known-acceptance operating point now separate
NLS much better: AUROC rises from 0.576–0.641 in the 2-class probe to
0.848–0.983, and the fraction of NLS rejected rises from ~7–8% to 42.7–91.0%.
Accepted known accuracy does not collapse—87.1% for the best original-feature
model and 86.2% for the best BN-adapted model—because the gate removes only 5%
of known images by construction, and the accepted set is not systematically
enriched in errors. Adding unknown examples is therefore the missing piece the
adaptation study pointed to.

| Features | Known support | NLS support | Known acc (accepted) | GLS recall (accepted) | AUROC | NLS rejected @95% | Unknown precision |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | 5/class | 5 | 81.1% | 73.5% | 0.848 | 42.7% | 80.4% |
| Original | 20/class | 20 | **87.1%** | 81.5% | 0.927 | 67.7% | 87.5% |
| Original | 20/class | all 275 | 86.9% | 80.6% | 0.962 | 81.3% | 89.5% |
| BN-adapted | 5/class | 5 | 77.6% | 75.4% | 0.907 | 61.5% | 86.3% |
| BN-adapted | 20/class | 20 | 86.2% | **83.1%** | 0.965 | 83.2% | 89.8% |
| BN-adapted | 20/class | all 275 | 86.1% | 82.4% | **0.983** | **91.0%** | **90.6%** |

Two design choices matter. First, the amount of *unknown* support dominates:
with five known images per class, rejection is 42.7% (original) or 61.5% (BN),
but adding all 275 NLS train images lifts it to 60.2% and 80.0% at the same known
budget. Second, the operating threshold is essential. At a naive p(unknown) > 0.5
rule, the `all_unknown` heads label 73–100% of known images as unknown as well,
because their scores are shifted upward; they are only usable after calibrating
the gate to a known-acceptance target. The `balanced` heads are better behaved at
0.5 (≤0.25% of known rejected, 42–84% of NLS rejected), but their AUROC is lower.

The rejection gain is not an artefact of near-duplicates. Two CD&S `train` images
were pHash neighbours of test images (Hamming 6 and 8) and were removed from the
adaptation pool before this run. Comparing with the unfiltered run, AUROC changes
by at most 0.002 and the largest change in rejection is 6.3 pp in the noisiest
cell; the ranking and conclusions are unchanged.

The residual problem is calibration: accepted-known ECE is 36–75% because the
3-class head is overconfident even when it is correct, so its probability cannot
be read as a risk estimate. The *ranking* of p(unknown) is useful; the absolute
value is not. More importantly, NLS is a *seen unknown* from the same field site,
and the CD&S `test` split was already used for the zero-shot headline. This
experiment therefore establishes that explicit unknown examples fix a
known-unknown gate, not that the model rejects arbitrary novel diseases or a new
farm's images.

### 4.9 Post-hoc cross-country field test (BD-SC, Bangladesh)

The frozen model transfers even less to the Bangladeshi archive (Table 8). On
the pre-specified full set (2,942 images after excluding one training
near-duplicate) full 4-class accuracy is **10.97%** (95% CI 9.7–12.2) and
restricted GLS/rust/healthy accuracy is **24.60%** (22.9–26.3). Per-class
restricted recall is 24.3% for GLS, 97.7% for common rust, and 16.0% for
healthy. The model predicts NLB for 1,741 of 2,663 known images (65%), so the
NLB attractor seen on CD&S is not site-specific.

| Metric | CD&S | BD-SC full set | BD-SC high-res only (post-hoc) |
|---|---:|---:|---:|
| Images / known | 1,571 / 1,020 | 2,942 / 2,663 | 1,632 / 1,353 |
| Accuracy (full 4-class) | 50.98% | **10.97%** | 10.13% |
| Accuracy (restricted) | 56.86% | **24.60%** | 30.01% |
| Macro-F1 (restricted) | 48.35% | 24.57% | 47.35%* |
| GLS recall (restricted) | 15.9% | 24.3% | 22.8% |
| Rust / healthy recall | — / — | 97.7% / 16.0% | n/a / 90.3% |
| Unknown AUROC | 0.673 | 0.659 | 0.643 |
| Unknown rejected @95% known | 2.9% | 11.1% | 8.6% |
| ECE (15 bins) | 21.4% | 50.6% | — |

\*High-resolution macro-F1 is over GLS and healthy only; rust occurs exclusively
in the 200 px subset. A dash in the high-res column means the metric was not
computed for that view.

The aggregate drop from 56.86% to 24.60% is mostly class composition, not a
uniform collapse. CD&S known images are ~49% NLB, a class the model detects
almost perfectly on field images, whereas BD-SC has no NLB and is 56% GLS.
Balanced recall over shared behaviour is 57.9% on CD&S, 46.0% on the BD-SC full
set, and 56.6% on the high-resolution subset. GLS remains the failing class, and
healthy is recognised in close-up high-resolution photos (90.3% restricted
recall) but not in the archive's 200 px population (4.0%).

Rejection of the genuinely unseen classes is weak: AUROC 0.659, AUPR 0.154, and
only 11.1% of BLS/MCMV rejected at 95% known acceptance (BLS 7.9%, MCMV 18.0%).
Calibration degrades further than on CD&S (ECE 50.6%; temperature search hits
its upper bound T = 10.0 and post-temperature ECE is still 17.6%). Per-fold
means are 11.61 ± 1.59% full and 29.65 ± 7.59% restricted; the ensemble is more
conservative than individual checkpoints because averaging shrinks the dominant
NLB logit.

**Archive quality is itself a finding.** Of 2,943 files, 1,311 are exactly
200×200 px PNGs (all 129 rust images, 288 GLS, 894 healthy), although the
dataset description calls all images high-resolution and lists 7,500 augmented
images that are absent from the public zip. The audit also finds 1,168
within-set pHash pairs (20 spanning different classes) and one pHash match to
training (common rust, Hamming 10, excluded). The 200 px files are not
thumbnails: no small–large near-duplicate pair exists. A resolution probe shows
that downscaling does not explain the failure—CD&S known images keep 59.1%
restricted accuracy at 200 px (vs 59.8%), and large BD-SC healthy photos reach
96.5% (vs 88.2%)—whereas the native-200 healthy files stay at 13.5% even when
upscaled 4×. They are a different capture population, not a resampling artefact.

Post-hoc high-resolution and duplicate-cluster-weighted views raise restricted
accuracy to 30.01% and 30.72% respectively, but do not change the conclusion:
GLS fails, NLB dominates predictions, and unknown rejection stays low. The full
set remains the pre-specified number.

## 5. Discussion

**Why does accuracy saturate?** Three observations point to the data rather than
the optimizer. First, the hardest class pair is visually similar and mixed-
severity leaves are common. Second, the dataset contains contradictory labels,
including identical pixels assigned to different classes. Third, all reasonable
variants—TTA, class weights, smoothing, ensembles of three architectures, and a
288 px fine-tune—land within ~0.3 pp of each other. Under these conditions,
another architecture search is unlikely to produce a defensible gain.

**Why does the ensemble fail?** The three models are trained on the same splits
and make correlated errors, especially on the Gray leaf spot / Northern leaf
blight pair. Averaging therefore reduces variance only slightly and cannot fix a
shared blind spot.

**The lab-to-field gap is the real result.** The external test is not a small
perturbation: full accuracy drops by 45.9 pp and restricted accuracy by 40.1 pp.
The structure of the failure is the same one reported in the literature. Ahmad et
al. (2023) trained five ImageNet-pretrained models on PlantVillage and obtained
only 32.5–45.4% when tested across field datasets, while adding 10% field images
raised cross-dataset accuracy to about 79.5%. Independently, Mahapatra et al.
(2026) report 15.25% GLS and 99.60% NLB recall on PlantVillage→CD&S, essentially
identical to our 15.9% and 100%. This
agreement is important: it means the collapse is a property of the source
dataset and the domain, not of our training code. PlantVillage leaves are
centred, uniform-background specimens; CD&S images are field canopies with soil,
senescence, overlapping leaves, and different illumination. A model can reach
96.9% by exploiting source-specific cues that do not exist in the field.

A post-hoc framing diagnostic on fold 0 shows that a 2,200 px center crop
raises restricted accuracy from 60.8% to 72.9% (full accuracy 51.1% → 60.9%),
while rotations have no effect. The border/background of field canopies is
therefore part of the failure. We report this only as a sensitivity check: the
pre-registered headline uses the full frame, and no cropping rule was selected
from CD&S for the primary result.

**NLB “recall” is a prior collapse, not skill.** Because 81% of all known images
are predicted NLB, its 100% recall is uninformative. The informative number is
GLS recall, 15.9%, and the fact that 16% of known images are assigned to a class
that is absent from CD&S. Any field deployment must therefore report per-class
recall and the full confusion matrix, not a single accuracy.

**Confidence cannot be used as a safety gate out of the box.** AUROC for
NLS-vs-known is only 0.673, and at 95% known acceptance the zero-shot system
rejects 2.9% of the unseen disease. Temperature scaling barely improves ECE, so
selective prediction needs a model trained with explicit rejection or an
ensemble of independent sources, not post-hoc calibration of this classifier.
Once NLS is supplied as a labelled unknown, the same features reach AUROC
0.85–0.98 and reject 43–91% of NLS at the same known-acceptance target; the
missing ingredient is unknown-class supervision, not a better scalar
temperature.

**A few labels fix the classifier; a few unknown labels fix the gate.** The
adaptation curve separates two problems that the zero-shot number conflates.
Re-labelling the field head fixes GLS recall (20.6% → 83.9% at 20 shots), but
the same probes still accept ~92% of unseen NLS. Adding NLS as an explicit
unknown class raises rejection to 83.2% at 20 NLS images and 91.0% when all 275
NLS train images are used, while accepted known accuracy stays at 86.1–86.2%.
BN adaptation moves the model away from the degenerate NLB prior yet makes
open-set scores *worse* in the 2-class probe, so appearance normalisation is not
a substitute for explicit unknown modelling. A practical field system therefore
needs both a small local label budget—including unknown examples—and a gate
validated on held-out fields, not just a new classifier head.

**The cross-country test confirms the failure mode, not a single-site artefact.**
On BD-SC the frozen model again predicts NLB as a field-image attractor (65% of
known images) and again fails on GLS (24.3% restricted recall). Rust and
close-up healthy photos do transfer (97.7% and 90.3%), so the model is not
uniformly broken; the failure is class- and capture-specific. Two caveats limit
the headline. First, BD-SC has no NLB ground truth and is 56% GLS, so its
restricted accuracy (24.60%) is not directly comparable to CD&S's (56.86%),
which is ~49% NLB with near-perfect recall; balanced recall over shared
behaviour is much closer (57.9% vs 46.0%). Second, the archive contradicts its
own documentation: 1,311 files are exactly 200×200 px, there are 1,168
within-set near-duplicate pairs, and the advertised augmented images are absent.
A resolution probe rules out resampling as the explanation. We therefore treat
BD-SC as a stress test and a data-quality finding, not as a replacement for the
pre-registered CD&S headline.

**Implications for reporting.** A single random split would likely yield a higher
number than 96.92%, but that number would not be comparable across papers. We
recommend reporting grouped or deduplicated splits, macro-F1 alongside accuracy,
confidence intervals, and a confusion matrix. Where possible, label audits should
accompany benchmark results, and every laboratory result should be paired with a
leakage-audited field test.

## 6. Limitations

- Curated, leaf-centred training images; field accuracy is only 50.98%.
- External validation covers one US site and one season, plus one Bangladeshi
  archive from a single site; no field data collected by us, no held-out
  target-country field set, and CD&S has no healthy or common-rust images.
- The BD-SC archive is inconsistent (1,311/2,943 files at exactly 200×200 px,
  1,168 within-set near-duplicate pairs, advertised augmented images missing),
  so its 10.97%/24.60% result is a stress test rather than a clean benchmark.
  The resolution-subset and duplicate-cluster analyses are post-hoc; the
  pre-specified result remains the full 2,942-image set.
- Approximate labels: no relabeling by a plant pathologist; CD&S labels are the
  authors' field labels, spot-checked but not re-annotated.
- No severity estimation. A post-hoc rejection layer trained with NLS as an
  explicit unknown class reaches 43–91% NLS rejection at 95% known acceptance,
  but this is a *known-unknown* result: NLS is a seen class from the same field
  site, and the CD&S `test` split was already used for the headline. Truly novel
  diseases, new farms, and new sensors remain untested.
- The open-set head is poorly calibrated in absolute terms (accepted-known ECE
  36–72%), and its `all_unknown` variant is only usable after threshold
  calibration; the raw 0.5 cut-off rejects most known images too.
- The adaptation study is post-hoc: the CD&S `test` split was already reported
  for the zero-shot headline, so its numbers are exploratory rather than a new
  pre-registered confirmation. The 2-class probe cannot predict rust or healthy,
  and the 3-class open-set head cannot predict rust or healthy either.
- The custom CNN is undertrained, so its gap to transfer learning is a lower bound.
- The five fold models share the same training distribution, so external errors
  are correlated and the ensemble does not rescue them.

## 7. Conclusion and future work

A leakage-controlled rebuild of a maize disease classifier reaches 96.92%
accuracy and 96.03% macro-F1 with EfficientNet-B0, class weighting, label
smoothing, and TTA. Neither the improvement over the baseline (+0.19 pp) nor a
288 px fine-tune (+0.10 pp) is statistically significant; the main value of the
in-distribution study is the protocol and the ceiling analysis. More importantly,
the frozen model reaches only 50.98% on independent CD&S field images (56.86%
restricted to GLS/NLB), with GLS recall of 15.9% and poor calibration, and only
10.97% full-frame / 24.60% restricted on a Bangladeshi archive (balanced recall
46.0–56.6%, with explicit data-quality caveats). The headline laboratory number
therefore measures dataset difficulty, not field readiness. A post-hoc adaptation
experiment shows that 20 labelled field images
per class recover 87.1% GLS/NLB accuracy and 83.9% GLS recall, while open-set
rejection remains at ~8%. Adding NLS as an explicit unknown class is the
effective fix for this known-unknown setting: rejection at 95% known acceptance
rises to 83.2% with 20 NLS images and 91.0% with all 275, at 86.1–86.2% accepted
known accuracy. Future work should (i) audit and relabel ambiguous images,
(ii) validate explicit unknown training on a *held-out* field or farm with
diseases not seen during adaptation, (iii) extend the system from disease
identity to severity, (iv) audit dataset quality (resolution, duplicates,
cross-class pairs) before publishing cross-country benchmarks, and (v) build a
target-country field set so the lab-to-field gap is measured on the target
population rather than borrowed from US and Bangladeshi archives.

## References (verify before submission)

1. Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health. arXiv:1511.08060.
2. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419.
3. Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*, 145, 311–318.
4. Too, E. C., Yujian, L., Njuki, S., & Yingchun, L. (2019). A comparative study of fine-tuning deep learning models for plant disease identification. *Computers and Electronics in Agriculture*, 161, 272–279.
5. Barbedo, J. G. A. (2018). Impact of dataset size and variety on the effectiveness of deep learning and transfer learning for plant disease classification. *Computers and Electronics in Agriculture*, 153, 46–53.
6. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
7. Howard, A. et al. (2019). Searching for MobileNetV3. *ICCV*.
8. Ahmad, A., Saraswat, D., El Gamal, A., & Johal, G. (2021). CD&S Dataset: Handheld imagery dataset acquired under field conditions for corn disease identification and severity estimation. arXiv:2110.12084.
9. Ahmad, A., El Gamal, A., & Saraswat, D. (2023). Toward generalization of deep learning-based plant disease identification under controlled and field conditions. *IEEE Access*, 11, 9042–9057. https://doi.org/10.1109/ACCESS.2023.3240100
10. Mahapatra, P., Panda, M., Dash, S. K., & Sahu, U. K. (2026). Advancing plant disease classification using an attention-based CNN for intra-dataset and cross-dataset training. *Scientific Reports*, 16. https://doi.org/10.1038/s41598-026-45464-7
11. Ahmad, M. D. H. (2025). Seasonal Corn Leaf Disease Dataset: A Multi-Year Collection for Robust Analysis. *Mendeley Data*, V1. https://doi.org/10.17632/vy629dngm8.1
12. Savary, S., Willocquet, L., Pethybridge, S. J., Esker, P., McRoberts, N., & Nelson, A. (2019). The global burden of pathogens and pests on major food crops. *Nature Ecology & Evolution*, 3, 430–439. https://doi.org/10.1038/s41559-018-0793-y

## Reproducibility

```bash
python src/build_manifest.py
python src/dedup.py --threshold 10
python src/make_splits.py --n-splits 5 --seed 42
python src/run_all_folds.py --skip-existing
powershell -ExecutionPolicy Bypass -File scripts/run_stage_a.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_stage_b.ps1
python src/collect_results.py
python src/make_final_figures.py
python src/download_external.py
python src/build_external_manifest.py
python src/evaluate_external.py --folds 5
python src/adapt_external.py
python src/openset_external.py --folds 5 --repeats 10 --k-values 5,10,20
python src/download_external_bd.py --workers 8
python src/evaluate_external_bd.py --folds 5
python src/analyze_bd_robustness.py
python src/probe_bd_resolution.py
```

All splits, per-fold metrics, probability files, and figures are stored under
`data/splits/`, `docs/results/`, `experiments/runs/`, and `docs/figures/`.
