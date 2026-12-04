"""Create leakage-safe, stratified grouped cross-validation splits.

For each of 5 folds:
  - fold i        -> test
  - fold (i+1)%5  -> validation
  - remaining     -> train

Near-duplicates share a group_id and never cross splits.

Usage:
    python src/make_splits.py --n-splits 5 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--groups", default="data/groups.csv")
    args = parser.parse_args()

    df = pd.read_csv(ROOT / args.manifest)
    groups = pd.read_csv(ROOT / args.groups)
    df = df.merge(groups[["file_id", "group_id"]], on="file_id", validate="one_to_one")

    splitter = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    fold_ids = np.full(len(df), -1, dtype=int)
    for fold, (_, test_idx) in enumerate(splitter.split(df, df["class_idx"], df["group_id"])):
        fold_ids[test_idx] = fold
    df["fold"] = fold_ids

    splits_dir = ROOT / "data" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    for fold in range(args.n_splits):
        out = df[["file_id", "relative_path", "class", "class_idx", "fold"]].copy()
        out["split"] = "train"
        out.loc[out["fold"] == fold, "split"] = "test"
        out.loc[out["fold"] == (fold + 1) % args.n_splits, "split"] = "val"
        name = f"split_fold_{fold}.csv"
        out[["file_id", "relative_path", "class", "class_idx", "fold", "split"]].to_csv(splits_dir / name, index=False)
        counts = out["split"].value_counts().to_dict()
        print(f"{name}: {counts}")

    df[["file_id", "fold", "group_id"]].to_csv(ROOT / "data" / "fold_assignment.csv", index=False)
    print(f"Wrote {args.n_splits} split files to {splits_dir}")


if __name__ == "__main__":
    main()
