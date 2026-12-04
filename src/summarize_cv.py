"""Pool the per-fold confusion matrices into per-class metrics for the paper.

Run after src/run_all_folds.py:
    python src/summarize_cv.py

Outputs:
    docs/results/cross_validation_pooled_per_class.csv
    docs/results/cross_validation_pooled_confusion.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["gray_leaf_spot", "common_rust", "healthy", "northern_leaf_blight"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="matches run_all_folds --out-tag, e.g. _cwls")
    args = parser.parse_args()

    folds = pd.read_csv(ROOT / "docs" / "results" / f"cross_validation{args.tag}_folds.csv")
    rows: list[dict] = []
    pooled_json: dict[str, dict] = {}

    for model in folds["model"].unique():
        cms = []
        for fold in folds.loc[folds["model"] == model, "fold"]:
            path = ROOT / "docs" / "results" / f"{model}_fold{fold}_best_metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            cms.append(np.array(metrics["confusion_matrix"], dtype=np.int64))
        pooled = np.sum(cms, axis=0)
        diag = np.diag(pooled)
        recall = diag / pooled.sum(axis=1)
        precision = diag / pooled.sum(axis=0)
        f1 = 2 * precision * recall / (precision + recall)

        for i, name in enumerate(NAMES):
            rows.append(
                {
                    "model": model,
                    "class": name,
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(pooled[i].sum()),
                }
            )
        rows.append(
            {
                "model": model,
                "class": "macro_avg",
                "precision": float(precision.mean()),
                "recall": float(recall.mean()),
                "f1": float(f1.mean()),
                "support": int(pooled.sum()),
            }
        )
        rows.append(
            {
                "model": model,
                "class": "accuracy",
                "precision": float(diag.sum() / pooled.sum()),
                "recall": float(diag.sum() / pooled.sum()),
                "f1": float(diag.sum() / pooled.sum()),
                "support": int(pooled.sum()),
            }
        )
        pooled_json[model] = {
            "accuracy": float(diag.sum() / pooled.sum()),
            "macro_f1": float(f1.mean()),
            "n_images": int(pooled.sum()),
            "class_order": NAMES,
            "pooled_confusion_matrix": pooled.tolist(),
        }

    out_csv = ROOT / "docs" / "results" / f"cross_validation{args.tag}_pooled_per_class.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    out_json = ROOT / "docs" / "results" / f"cross_validation{args.tag}_pooled_confusion.json"
    out_json.write_text(json.dumps(pooled_json, indent=2), encoding="utf-8")

    print(f"Wrote {out_csv}\nWrote {out_json}")
    for model, item in pooled_json.items():
        print(f"{model:<20} pooled accuracy={item['accuracy']:.4f} | macro F1={item['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
