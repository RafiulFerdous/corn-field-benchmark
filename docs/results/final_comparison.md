# Final comparison — 5-fold grouped CV, pooled test set (n = 4,188)

Each image is tested exactly once across the five folds. `mean`/`std` are across folds;
`pooled` metrics are computed on all 4,188 out-of-fold predictions.

> **Final model:** `efficientnet_b0 + cwls (TTA)` at 224 px (96.92%). The 288 px row
> is an ablation that was **not promoted** (+0.10 pp, McNemar p = 0.70).

| Experiment | Accuracy (mean ± SD) | 95% CI of mean | Macro F1 | Pooled acc | GLS F1 |
|---|---|---|---|---|---|
| efficientnet_b0 + cwls + 288px (TTA) | 97.02 ± 0.45% | 96.45–97.58% | 96.15% | 97.02% | 90.7% |
| efficientnet_b0 + cwls (TTA) | 96.92 ± 0.33% | 96.51–97.33% | 96.03% | 96.92% | 90.4% |
| Custom CNN + EfficientNet + MobileNetV3 (TTA) | 96.90 ± 0.71% | 96.01–97.78% | 96.04% | 96.90% | 90.7% |
| EfficientNet cwls + MobileNetV3 + CNN (TTA) | 96.87 ± 0.73% | 95.96–97.78% | 96.06% | 96.87% | 90.9% |
| EfficientNet + MobileNetV3 (TTA) | 96.85 ± 0.52% | 96.20–97.50% | 95.95% | 96.85% | 90.4% |
| Custom CNN + EfficientNet + MobileNetV3 (no TTA) | 96.82 ± 0.73% | 95.92–97.73% | 95.97% | 96.82% | 90.7% |
| efficientnet_b0 (TTA) | 96.73 ± 0.31% | 96.34–97.12% | 95.79% | 96.73% | 90.0% |
| efficientnet_b0 (no TTA) | 96.61 ± 0.78% | 95.64–97.58% | 95.66% | 96.61% | 89.7% |
| mobilenetv3small (TTA) | 95.75 ± 0.88% | 94.65–96.85% | 94.61% | 95.75% | 87.6% |
| mobilenetv3small (no TTA) | 95.51 ± 0.68% | 94.66–96.36% | 94.33% | 95.51% | 87.0% |
| custom_cnn (no TTA) | 93.65 ± 0.84% | 92.60–94.70% | 91.81% | 93.65% | 80.6% |
| custom_cnn (TTA) | 93.50 ± 0.91% | 92.37–94.64% | 91.60% | 93.51% | 80.0% |
