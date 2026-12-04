# Dataset

## Source

**Kaggle: Corn or Maize Leaf Disease Dataset**
https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset

Downloaded with `kagglehub` (no API token needed for this public dataset):

```bash
python src/download_data.py --dest data/raw/corn_kaggle
```

> Check the licence on the Kaggle dataset page before publishing the dataset itself. Code in this repository is MIT; data redistribution follows the Kaggle terms.

## Contents (downloaded version 1)

| Kaggle folder | Canonical class | Label index | Images |
|---|---|---:|---:|
| `Blight` | `northern_leaf_blight` | 3 | 1,146 |
| `Common_Rust` | `common_rust` | 1 | 1,306 |
| `Gray_Leaf_Spot` | `gray_leaf_spot` | 0 | 574 |
| `Healthy` | `healthy` | 2 | 1,162 |
| **Total** | | | **4,188** |

Class imbalance: `gray_leaf_spot` is ~2.3× smaller than `common_rust`. We therefore report **macro-F1** in addition to accuracy.

## Files

- `raw/corn_kaggle/` — untouched downloaded images (do not edit)
- `manifest.csv` — one row per image: file id, path, class, sha256, dimensions
- `class_map.json` — stable index → class mapping
- `groups.csv` — perceptual hash and `group_id`; near-duplicates share a group
- `splits/split_fold_*.csv` — leakage-safe train/val/test assignments for 5 folds
- `fold_assignment.csv` — fold number per image

## Why deduplication matters

Random splits on this kind of dataset put near-identical leaf photos in both train and test, inflating accuracy. `src/dedup.py` clusters images by perceptual hash and `src/make_splits.py` keeps each cluster entirely inside one split using `StratifiedGroupKFold`.

## Other free Kaggle datasets (for a second/external test set)

1. **Five Crop Diseases Dataset** — https://www.kaggle.com/datasets/shubham2703/five-crop-diseases-dataset
   Includes corn Common Rust (1,192), Gray Leaf Spot (513), Northern Leaf Blight (985).
2. **High-Quality Crop Disease Image Dataset for CNNs** — https://www.kaggle.com/datasets/akarshangupta/high-quality-crop-disease-image-dataset-for-cnns
3. **PlantVillage** (search "PlantVillage dataset" on Kaggle) — larger multi-crop collection with the same four maize classes.

Use one of these as an **external validation set** — never mix it into training. This is the strongest way to show research rigor in a thesis application.
