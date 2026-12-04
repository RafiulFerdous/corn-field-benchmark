# Paired model comparison (pooled 5-fold test set, n = 4,188)

> **Decision:** Stage B (288 px) is **not promoted**. It beats the final 224 px
> model by +0.10 pp, which is not significant (McNemar p = 0.70). The 224 px
> `cwls` model remains final; see `docs/model_card.md`.
>
> An initial Stage B pass was discarded after a train/eval normalization mismatch
> was found (a code bug). The numbers below are from the corrected rerun.

| Comparison | Acc A | Acc B | Δ (A − B) | 95% CI | McNemar p |
|---|---|---|---|---|---|
| efficientnet_b0_288 vs EfficientNet-B0 (cwls) | 97.02% | 96.92% | +0.10 pp | -0.26 to +0.45 pp | 0.703 |
| efficientnet_b0_288 vs EfficientNet-B0 | 97.02% | 96.73% | +0.29 pp | -0.10 to +0.67 pp | 0.182 |
| efficientnet_b0_288 vs MobileNetV3-Small | 97.02% | 95.75% | +1.27 pp | +0.76 to +1.77 pp | 2.75e-06 |
| efficientnet_b0_288 vs Custom CNN | 97.02% | 93.51% | +3.51 pp | +2.79 to +4.27 pp | 3e-19 |
| EfficientNet-B0 (cwls) vs EfficientNet-B0 | 96.92% | 96.73% | +0.19 pp | -0.14 to +0.53 pp | 0.332 |
| EfficientNet-B0 (cwls) vs MobileNetV3-Small | 96.92% | 95.75% | +1.17 pp | +0.67 to +1.70 pp | 1.5e-05 |
| EfficientNet-B0 (cwls) vs Custom CNN | 96.92% | 93.51% | +3.41 pp | +2.72 to +4.13 pp | 1.17e-19 |
| EfficientNet-B0 vs MobileNetV3-Small | 96.73% | 95.75% | +0.98 pp | +0.48 to +1.50 pp | 0.000246 |
| EfficientNet-B0 vs Custom CNN | 96.73% | 93.51% | +3.22 pp | +2.51 to +3.99 pp | 1.09e-16 |
| MobileNetV3-Small vs Custom CNN | 95.75% | 93.51% | +2.24 pp | +1.50 to +2.98 pp | 5.37e-09 |
