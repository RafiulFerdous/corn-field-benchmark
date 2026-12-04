# CD&S adaptation experiment (post-hoc)

> Separate from the pre-registered zero-shot protocol. Adaptation uses the
> CD&S `train` split only; every number below is computed on the CD&S `test`
> split. No TTA. The official headline remains 50.98% full / 56.86%
> restricted in `external_cds_summary.md`.

## Design

- Adaptation pool: CD&S `train`, 786 images (unlabeled for BN; k per class for the probe).
- Evaluation: CD&S `test`, 785 images (509 known GLS/NLB, 276 NLS).
- Checkpoints: 5 fold models, adapted independently.
- Probe draws: 10 random support sets per k.

## 1. Label-free BatchNorm adaptation (4-class head unchanged)

| Setting | Full 4-class acc | Restricted acc | GLS recall | NLB recall | AUROC | NLS rejected @95% | ECE |
|---|---|---|---|---|---|---|---|
| Zero-shot (no TTA) | 51.5 ± 1.8 | 59.2 ± 1.7 | 20.6 | 99.8 | 0.597 | 5.1 | 15.4 |
| BN-adapted | 24.7 ± 3.9 | 63.2 ± 2.7 | 77.8 | 47.8 | 0.400 | 3.2 | 14.9 |

BN adaptation changes restricted accuracy by +4.0 pp (full 4-class -26.8 pp).

## 2. Few-shot field probe (frozen backbone, 2 known classes)

Mean ± SD across the 5 fold models; each fold value is the mean of 10 random support draws. The probe is trained on field images from the CD&S `train` split and tested on `test`.

| Features | k/class | 2-class acc | Balanced acc | GLS recall | NLB recall | AUROC | NLS rejected @95% |
|---|---|---|---|---|---|---|---|
| Original | 5 | 80.7 ± 2.6 | 80.8 ± 2.5 | 75.6 | 86.0 | 0.568 | 6.7 |
| Original | 10 | 84.6 ± 1.8 | 84.7 ± 1.8 | 80.3 | 89.1 | 0.575 | 6.9 |
| Original | 20 | 87.1 ± 0.9 | 87.2 ± 0.9 | 83.9 | 90.4 | 0.576 | 7.1 |
| BN-adapted | 5 | 76.0 ± 2.7 | 76.1 ± 2.7 | 72.7 | 79.5 | 0.599 | 7.3 |
| BN-adapted | 10 | 82.5 ± 1.7 | 82.6 ± 1.7 | 78.0 | 87.2 | 0.626 | 8.2 |
| BN-adapted | 20 | 86.2 ± 0.7 | 86.2 ± 0.7 | 84.1 | 88.3 | 0.641 | 8.3 |

## How to read this

- **BN adaptation** answers: how much of the gap is pure appearance shift (lighting, colour, scale) that can be fixed without a single label?
- **Probe at k** answers: how many labelled field images per class are needed before GLS becomes detectable again?
- **NLS rejected @95%** is the open-set test: a probe that suddenly predicts GLS everywhere but still accepts NLS is not deployable.

## Caveats

- This is a post-hoc experiment. Hyperparameters (BatchNorm momentum, probe regularisation) were fixed before running, and model selection uses only the adaptation pool, but the CD&S `test` split was already reported in the zero-shot headline. Results are therefore exploratory, not a new pre-registered confirmation.
- The 2-class probe cannot predict `common_rust` or `healthy`; its head is not comparable to the 4-class head, only to the restricted 2-class baseline.
- CD&S is one US site and one season. These curves estimate the *shape* of the adaptation cost, not its value for a new country or site.
- Five fold checkpoints share the same training distribution; their errors are correlated, so fold SD is not an independent-sample confidence interval.
