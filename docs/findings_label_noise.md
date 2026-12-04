# Label-noise findings

Evidence collected while auditing the 5-fold results. These are facts about the
Kaggle `smaranjitghose/corn-or-maize-leaf-disease-dataset` copy used here, not
model speculation.

## 1. Near-duplicates with contradictory labels

Deduplication used pHash with Hamming distance ≤ 10 (see `src/dedup.py`). Of the
4,123 resulting groups, **5 groups contain images assigned to two different
classes**:

| Group | Class A | Class B |
|---|---|---|
| 69 | Northern leaf blight — `Blight/Corn_Blight (106).jpg` | Gray leaf spot — `Gray_Leaf_Spot/Corn_Gray_Spot (29).jpg` |
| 119 | Gray leaf spot — `Gray_Leaf_Spot/Corn_Gray_Spot (564).jpg` | Northern leaf blight — `Blight/Corn_Blight (1104).jpg` |
| 881 | Gray leaf spot — `Gray_Leaf_Spot/Corn_Gray_Spot (19).jpg` | Northern leaf blight — `Blight/Corn_Blight (77).jpg` |
| 1946 | Common rust — `Common_Rust/Corn_Common_Rust (570).JPG` | Healthy — `Healthy/Corn_Health (882).jpg` |
| 2657 | Gray leaf spot — `Gray_Leaf_Spot/Corn_Gray_Spot (333).JPG` | Healthy — `Healthy/Corn_Health (484).jpg` |

## 2. Byte-identical files with different labels

Two pairs have the **same SHA-256 hash** but different class labels:

| SHA-256 (prefix) | Label A | Label B |
|---|---|---|
| `9120578a76fd…` | Gray leaf spot | Northern leaf blight |
| `ee3838e2249e…` | Gray leaf spot | Northern leaf blight |

This is direct, unambiguous label noise: the same pixels cannot be both classes.
Grouped splitting keeps both copies in the same fold, so it does **not** leak
across train/test — but the model is still trained and tested on contradictory
supervision.

## 3. Cost at test time

Pooled over the five folds, the final model (EfficientNet-B0 + class weights +
label smoothing + TTA) makes **129 errors / 4,188 images** (96.92% accuracy).

- **97 of 129 errors (75%) are Gray leaf spot ↔ Northern leaf blight.**
- **3 of the 129 errors fall exactly on images whose duplicate carries the other
  label**, including `Corn_Gray_Spot (564).jpg`, which the model calls Northern
  leaf blight with 88% confidence. In those cases the model's "error" is at
  least as defensible as the dataset label.
- The remaining Gray leaf spot / Northern leaf blight errors are visually
  plausible confusions: both diseases produce elongated lesions, and the Kaggle
  images include mixed-severity leaves.

## Interpretation

1. The ~90% Gray leaf spot F1 is partly a **dataset ceiling**, not only a model
   limitation. A perfect classifier cannot exceed the label consistency of the
   data.
2. Aggregate accuracy near 97% should be reported with this caveat; macro-F1 and
   the confusion matrix are more informative than a single headline number.
3. Any future improvement claim on this dataset should either (a) include a
   relabeling audit, or (b) be validated on an independent field dataset.
4. For the MS application, this is a strength: it shows awareness that benchmark
   accuracy is bounded by annotation quality, and it motivates field validation.

## Reproduce

```bash
python src/dedup.py --threshold 10
python src/audit_errors.py --run efficientnet_b0 --run-suffix _cwls --fold 0 --tag tta
```

The audit CSV and contact sheet are written to `docs/results/` and
`docs/figures/`.
