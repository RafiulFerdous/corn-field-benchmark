# Explicit open-set adaptation on CD&S (post-hoc)

> Follow-up to the adaptation study. The zero-shot headline
> (50.98% full / 56.86% restricted) is unchanged. Adaptation uses CD&S
> `train`; all metrics below are on CD&S `test`. No TTA.

## Design

- Checkpoints: 5; support draws per setting: 10.
- Adaptation pool: 784 train images (2 cross-split pHash neighbour(s) removed).
- k values: [5, 10, 20]; regimes: balanced k per class vs. all 275 train NLS.
- Head: 3-class logistic regression on frozen L2-normalised features, C = 1.0.
- Unknown score = p(NLS-as-unknown). AUROC and rejection are computed on all 785 test images.
- `Known acc (accepted)` conditions on the 95%-known-acceptance threshold, i.e. the images a deployed gate would classify.

## Results

| Features | Regime | k | Known acc (all) | Known acc (accepted) | GLS recall (accepted) | AUROC | NLS rejected @95% | Unknown precision @95% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BN-adapted | all_unknown | 10 | 82.1 ± 1.3 | 82.3 | 75.0 | 0.973 | 86.8 | 90.2 |
| BN-adapted | all_unknown | 20 | 85.9 ± 1.0 | 86.1 | 82.4 | 0.983 | 91.0 | 90.6 |
| BN-adapted | all_unknown | 5 | 77.1 ± 2.0 | 77.3 | 73.2 | 0.958 | 80.0 | 89.4 |
| BN-adapted | balanced | 10 | 82.5 ± 1.3 | 82.9 | 77.3 | 0.937 | 72.1 | 88.3 |
| BN-adapted | balanced | 20 | 86.0 ± 0.9 | 86.2 | 83.1 | 0.965 | 83.2 | 89.8 |
| BN-adapted | balanced | 5 | 77.4 ± 2.1 | 77.6 | 75.4 | 0.907 | 61.5 | 86.3 |
| Original | all_unknown | 10 | 83.5 ± 1.3 | 83.4 | 73.3 | 0.941 | 71.5 | 88.0 |
| Original | all_unknown | 20 | 87.2 ± 0.9 | 86.9 | 80.6 | 0.962 | 81.3 | 89.5 |
| Original | all_unknown | 5 | 80.2 ± 1.5 | 79.9 | 67.8 | 0.912 | 60.2 | 85.9 |
| Original | balanced | 10 | 84.3 ± 1.2 | 84.2 | 76.6 | 0.896 | 56.5 | 84.4 |
| Original | balanced | 20 | 87.4 ± 0.8 | 87.1 | 81.5 | 0.927 | 67.7 | 87.5 |
| Original | balanced | 5 | 81.4 ± 1.7 | 81.1 | 73.5 | 0.848 | 42.7 | 80.4 |

## Reference points (2-class probe, no unknown labels)

| Features | k | Known 2-class acc | GLS recall | AUROC | NLS rejected @95% |
|---|---:|---:|---:|---:|---:|
| Original | 20 | 87.1 | 83.9 | 0.576 | 7.1 |
| BN-adapted | 20 | 86.2 | 84.1 | 0.641 | 8.3 |

## Key takeaway

Explicit unknown labels raise NLS rejection from ~7–8% to 43–91% at the
same 95% known-acceptance point, while accepted known accuracy stays at
78–87%. This is a known-unknown result (NLS is a seen class from the same
field site), not open-world OOD rejection.

## How to read this

A useful open-set model must keep known accuracy high **and** reject NLS.
Compare each row with the 2-class reference above: labelling the unknown
class should raise AUROC and rejection without destroying GLS/NLB accuracy.
`Known acc (all)` ignores rejection; `Known acc (accepted)` is the accuracy
among the 95% of known images the gate accepts, which is the deployment-relevant number.
Mean ± SD is across 5 folds, each fold being the mean of 10 support draws.

## Caveats

- Post-hoc and exploratory: the CD&S `test` split was already reported in
  the zero-shot analysis, and the labelled unknown comes from the same field
  site. Generalisation to a new farm or country is not established.
- NLS is a *seen unknown* here (it is in the adaptation set). This measures
  rejection of a known-unknown disease, not truly novel out-of-distribution input.
- The 3-class head cannot predict rust or healthy, so its known-set accuracy
  is the restricted 2-class number only.
- Five fold checkpoints share training data; fold SD is not an independent CI.
- Two cross-split pHash near-duplicate pairs exist in the CD&S split; the train
  members are removed from the adaptation pool. The test split is unchanged.
