# CD&S external validation — interpretation and sanity checks

Companion to `external_cds_summary.md` (numbers) and
`docs/external_validation_protocol.md` (pre-registered protocol).

## One-paragraph result

The frozen 224 px EfficientNet-B0 + class weights + label smoothing + TTA model
falls from **96.92%** in-distribution to **50.98%** full 4-class accuracy on
1,571 independent CD&S field images (**56.86%** when restricted to GLS/NLB).
Gray leaf spot recall collapses from 89.9% to **15.9%**; northern leaf blight
recall is 100% only because 81% of all known images are predicted NLB. The unseen
NLS class is rarely rejected (AUROC 0.673; 2.9% rejected at 95% known
acceptance), and confidence is badly calibrated (ECE 21.4%). There are **zero
exact SHA-256 and zero pHash matches** between CD&S and the 4,188 training
images.

## Is this a pipeline bug or real domain shift?

Three independent checks say real domain shift:

1. **Leakage audit is clean.** 0 exact and 0 perceptual matches against training,
   using the same 64-bit pHash as the original deduplication.
2. **Orientation is ruled out.** All 1,571 images have EXIF orientation 1.
   Rotating every image by 90°, 180°, or 270° changes full accuracy by less than
   2 pp (49.5–51.7% across rotations), so the model is not seeing sideways
   leaves.
3. **The result reproduces the literature almost exactly.**

| Source | Setting | GLS recall | NLB recall | Overall |
|---|---|---|---|---|
| This study | 4-class Kaggle → CD&S, zero-shot | 15.9% | 100.0% | 50.98% full / 56.86% restricted |
| Ahmad et al. 2023 (IEEE Access) | PlantVillage/PlantDoc → CD&S | — | — | 47.1–66.8% |
| Mahapatra et al. 2026 (Sci. Rep.) | PlantVillage → CD&S original | 15.25% | 99.60% | — |

The GLS/NLB asymmetry is therefore a property of PlantVillage-style training,
not of this particular checkpoint. The model learns source-specific cues
(centred leaf, uniform background, lesion texture at a particular scale) that do
not transfer to field canopies.

## Sensitivity diagnostic (not a protocol change)

A one-checkpoint diagnostic on fold 0 without TTA shows that **framing matters**:
resizing the full frame gives 51.1% full / 60.8% restricted accuracy, while a
center crop (2,200 of 3,024 px, removing the outer border) gives **60.9% / 72.9%**.
Rotations remain at 49.5–51.7% full. So the loss is partly driven by the
background/border of field canopies, consistent with the CD&S paper's own finding
that background-removal variants are much easier. This is a post-hoc sensitivity
check on one checkpoint: the pre-registered headline remains the full-frame
50.98% / 56.86%, and no cropping rule was tuned on CD&S for the primary result.
If a follow-up study wants a field pipeline, cropping or lesion segmentation
should be specified and validated on separate data, not chosen from this probe.

## What the failure structure means

- **NLB “recall” is a prior collapse.** Predicting NLB for almost everything
  guarantees NLB recall while destroying GLS recall. Single-number accuracy hides
  this; per-class recall and the full 2×4 confusion matrix expose it.
- **Absent classes are predicted.** 162 of 1,020 known images (16%) are called
  `common_rust`, which does not exist in CD&S. The model is not merely uncertain;
  it is confidently assigning an impossible label.
- **TTA and ensembling do not fix domain shift.** Fold 0 restricted accuracy is
  59.8% with TTA versus 60.8% without, and the five-model ensemble (50.98%) is
  slightly worse than the mean single checkpoint (51.71%). Averaging correlated
  NLB-biased probabilities reinforces the majority prediction.
- **Post-hoc calibration is insufficient.** Temperature scaling (T = 1.59) lowers
  ECE only from 21.4% to 18.7%. The confidence is structurally wrong, so a
  deployable system needs explicit open-set training or a rejection head, not
  temperature scaling alone.

## Post-hoc explicit unknown-class follow-up

A separate, explicitly post-hoc experiment (zero-shot headline unchanged) adds
NLS as a labelled unknown class: a 3-class logistic head on frozen features for
GLS, NLB, and NLS-as-unknown. It uses CD&S `train` for fitting (784 images after
removing two train images that are pHash near-duplicates of test images) and
reports on CD&S `test` only, without TTA. At the 95% known-acceptance operating
point, NLS rejection rises from ~7–8% in the 2-class probe to:

| Features | Known / NLS support | Accepted known acc | GLS recall | AUROC | NLS rejected @95% |
|---|---|---:|---:|---:|---:|
| Original | 5 / 5 | 81.1% | 73.5% | 0.848 | 42.7% |
| Original | 20 / 20 | 87.1% | 81.5% | 0.927 | 67.7% |
| Original | 20 / all 275 | 86.9% | 80.6% | 0.962 | 81.3% |
| BN-adapted | 5 / 5 | 77.6% | 75.4% | 0.907 | 61.5% |
| BN-adapted | 20 / 20 | 86.2% | 83.1% | 0.965 | 83.2% |
| BN-adapted | 20 / all 275 | 86.1% | 82.4% | 0.983 | 91.0% |

This confirms that the missing piece was explicit unknown-class supervision, not
more labelled known images. It does **not** demonstrate open-world rejection:
NLS is a *seen unknown* from the same field site, and the CD&S `test` split was
already used for the headline. The `all_unknown` heads also require threshold
calibration—at p(unknown) > 0.5 they reject 73–100% of known images too. The
near-duplicate sensitivity check changes AUROC by at most 0.002, so leakage is
not the explanation. Full numbers and caveats:
`openset_cds_summary.md`.

## Consequence for the research plan

This experiment converts the project from “another high-accuracy classifier” into
a measured lab-to-field study. The natural next experiments, in order:

1. **Adaptation curve:** BatchNorm adaptation and 5/10/20-shot fine-tuning on
   CD&S, reporting GLS recall separately. This measures how much field data is
   needed to recover the class the model currently ignores. *Completed post-hoc:
   20 shots reach 87.1% restricted accuracy and 83.9% GLS recall.*
2. **Open-set training:** add an explicit unknown class or energy-based
   rejection, evaluated on NLS, with risk–coverage as the headline metric.
   *Completed post-hoc in the known-unknown setting: 83.2–91.0% NLS rejection at
   95% known acceptance. The next step is a held-out farm/site or a new-country
   field set, so the unknown is genuinely unseen.*
3. **Target-domain data:** a target deployment should include a small local
   field set, because CD&S is one US site and one season; it establishes the
   existence of the gap, not its size at a new site.

## Caveats

- CD&S has no `healthy` or `common_rust` images; the 4-class model is evaluated
  outside its full label space by design, and the restricted 2-class number is an
  upper bound.
- The labels are the CD&S authors' field labels. A 15-image review sheet
  (`external_cds_review_sample.csv`) is a spot check, not a re-annotation.
- Both original CD&S `train` and `test` folders are used; the model is frozen, so
  neither is training data. Results are nearly identical by split (51.3% vs
  50.7% full accuracy).
- Five fold models share the same training distribution; their errors are
  correlated, which is why the ensemble does not help.
