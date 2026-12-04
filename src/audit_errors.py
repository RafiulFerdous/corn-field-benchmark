"""Audit misclassified test images (label-noise / failure analysis).

Usage:
    python src/audit_errors.py --run efficientnet_b0 --fold 0 --tag tta --top 24

Outputs:
    docs/results/error_audit_<run>_fold<k>_<tag>.csv
    docs/figures/error_audit_<run>_fold<k>_<tag>.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = json.loads((ROOT / "data" / "class_map.json").read_text(encoding="utf-8"))
NAMES = [CLASS_MAP[str(i)] for i in range(4)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="efficientnet_b0")
    parser.add_argument("--run-suffix", default="", help="run-name suffix, e.g. _cwls")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--tag", default="tta", help="probability tag written by evaluate_torch")
    parser.add_argument("--top", type=int, default=24, help="images in the contact sheet")
    args = parser.parse_args()

    run_dir = ROOT / "experiments" / "runs" / f"{args.run}_fold{args.fold}{args.run_suffix}"
    probs_path = run_dir / (f"probs_{args.tag}.npz" if args.tag else "probs.npz")
    data = np.load(probs_path, allow_pickle=False)
    probs, labels, file_ids = data["probs"], data["labels"], data["file_id"].astype(str)

    split = pd.read_csv(ROOT / "data" / "splits" / f"split_fold_{args.fold}.csv")
    split = split[split["split"] == "test"].reset_index(drop=True)
    split["file_id"] = split["file_id"].astype(str)
    table = pd.DataFrame({"file_id": file_ids, "y_true": labels, "y_pred": probs.argmax(axis=1)})
    table["confidence"] = probs.max(axis=1)
    table = table.merge(split[["file_id", "relative_path"]], on="file_id", how="left")
    errors = table[table["y_true"] != table["y_pred"]].copy()
    errors["true_name"] = errors["y_true"].map(lambda i: NAMES[i])
    errors["pred_name"] = errors["y_pred"].map(lambda i: NAMES[i])
    errors = errors.sort_values("confidence", ascending=False)

    stem = f"error_audit_{args.run}_fold{args.fold}{args.run_suffix}_{args.tag}"
    out_csv = ROOT / "docs" / "results" / f"{stem}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    errors[["file_id", "relative_path", "true_name", "pred_name", "confidence"]].to_csv(out_csv, index=False)

    top = errors.head(args.top).reset_index(drop=True)
    cols = 6
    rows = int(np.ceil(len(top) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, top.iterrows()):
        image = plt.imread(ROOT / row["relative_path"])
        ax.imshow(image)
        ax.set_title(
            f"true: {row['true_name']}\npred: {row['pred_name']} ({row['confidence'] * 100:.1f}%)",
            fontsize=7.5,
        )
        ax.axis("off")
    fig.suptitle(
        f"Highest-confidence errors — {args.run} fold {args.fold} ({args.tag})\n"
        f"{len(errors)} errors / {len(table)} images",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png = ROOT / "docs" / "figures" / f"{stem}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)

    print(f"{len(errors)} errors / {len(table)} images")
    print(errors["true_name"].value_counts().to_string())
    print(f"Wrote {out_csv}\nWrote {out_png}")


if __name__ == "__main__":
    main()
