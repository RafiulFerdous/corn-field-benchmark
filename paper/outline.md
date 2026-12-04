# Paper / Report Outline (IMRaD)

> **Draft written:** see `paper/draft.md` (all result numbers filled from `docs/results/final_comparison.csv`; citations still need verification).

Target: 4–6 page short paper or poster for an MS application (and later a preprint).
Use this structure when writing. Replace every placeholder with real numbers from `docs/results/`.

---

## Title
**Leakage-Safe Evaluation of Deep Models for Maize Leaf Disease Classification**
(alternative, if field data is collected: *From Lab to Field: Robust Maize Leaf Disease Detection with Calibrated Uncertainty*)

## Abstract (150–200 words)
- Problem + why it matters (maize, smallholders, yield loss)
- Gap: high reported accuracies often come from curated images and leaked splits
- Method: deduplicated dataset, grouped 5-fold CV, 4 models, macro-F1 + CIs
- Result: best model = ___ , accuracy ___ (95% CI ___–___), macro-F1 ___
- Conclusion / next step: field validation and severity estimation

## 1. Introduction
- Context: agriculture in Bangladesh, maize importance (cite FAOSTAT / BBS, recent)
- Why leaf disease detection matters
- Prior work (short: CNN, VGG, Inception, raspberry-Pi works) — cite 5–8 papers
- **Contribution list** (3 bullets):
  1. Leakage audit + grouped CV protocol
  2. Fair benchmark of modern baselines with confidence intervals
  3. (If done) field dataset + severity/OOD extension
- Paper organization

## 2. Data and Method
### 2.1 Dataset
- Source, licence, 4,188 images, class table, imbalance note
- Dedup: pHash, threshold, number of clusters found
### 2.2 Split protocol
- StratifiedGroupKFold, 5 folds, seed, train/val/test rule
- Diagram of fold assignment
### 2.3 Models
- Custom CNN, EfficientNet-B0, MobileNetV3-Small, HOG+SVM baseline
- Loss: categorical crossentropy (justify: mutually exclusive classes)
- Augmentation, optimizer, epochs, early stopping
### 2.4 Metrics
- Accuracy + bootstrap 95% CI, macro-F1, per-class P/R, ROC-AUC
- Why macro-F1 matters with imbalance

## 3. Results
- Table: model | accuracy (95% CI) | macro-F1 | params | train time
- Confusion matrix figure for best model
- Per-class analysis: which disease is hardest and why
- Ablation: effect of dedup on accuracy (if measured)
- (If done) field-set results and domain gap

## 4. Discussion
- Interpretation: leakage vs real generalization
- Why transfer learning beat / lost to custom CNN
- Limitations: curated images, no severity, no OOD, single geography
- Link to research direction for MS: robust/field-deployable vision

## 5. Conclusion and Future Work
- One paragraph summary
- Future: field data collection, severity segmentation, calibrated abstention, on-device app, weather fusion

## References
- Use recent, real citations (doi/URL). Avoid Wikipedia as a source.
- Format: IEEE or Springer (ask your target university).

## Figures to produce (in `docs/figures/`)
1. Class distribution bar chart
2. Example images per class
3. pHash duplicate examples
4. Split protocol diagram
5. Confusion matrix
6. Accuracy/F1 comparison table figure
7. (optional) app screenshot
