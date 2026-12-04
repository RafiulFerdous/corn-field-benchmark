"""Cluster-weighted sensitivity for the BD-SC cross-country result.

The BD-SC field set contains 1,053 near-duplicate pairs (pHash Hamming <= 10),
mostly sequential burst photos of the same leaf. They do not leak training data,
but they can make a 2,942-image test set behave like fewer independent samples.
This script answers one narrow question: does the reported accuracy/AUROC depend
on those repeats?

Method (post-hoc, clearly labelled):
1. Union-find clusters over all BD-SC images using the pairs already found by
   the leakage audit.
2. Recompute metrics with each cluster carrying total weight 1 (so a 12-photo
   burst counts as one observation, not twelve).

Reads only the saved ensemble predictions; no model is retrained or re-run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "docs" / "results" / "external_bd_sc_predictions.csv"
LEAK = ROOT / "data" / "external" / "bd_sc" / "leakage_report.json"
OUT = ROOT / "docs" / "results" / "external_bd_sc_dedup_sensitivity.json"
KNOWN_COLS = [0, 1, 2]


class UF:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> None:
    df = pd.read_csv(PRED, dtype={"file_id": str})
    pairs = json.loads(LEAK.read_text(encoding="utf-8"))["within_bd_duplicates"]["pairs"]

    uf = UF(df["file_id"].tolist())
    for p in pairs:
        if p["a"] in uf.parent and p["b"] in uf.parent:
            uf.union(p["a"], p["b"])

    roots = {fid: uf.find(fid) for fid in df["file_id"]}
    df["cluster"] = df["file_id"].map(roots)
    sizes = df["cluster"].value_counts()
    weights = df["cluster"].map(lambda c: 1.0 / sizes[c]).to_numpy()

    known = df["known"].astype(bool).to_numpy()
    y = df["class_idx"].to_numpy()
    pred = df["pred_idx"].to_numpy()

    k = known
    yk, pk, wk = y[k], pred[k], weights[k]
    acc_all = float(accuracy_score(yk, pk))
    acc_weighted = float(np.average((yk == pk).astype(float), weights=wk))

    y_unknown = (~known).astype(int)
    score = 1.0 - df[["p_gray_leaf_spot", "p_common_rust", "p_healthy", "p_northern_leaf_blight"]].max(axis=1).to_numpy()
    auroc_all = float(roc_auc_score(y_unknown, score))
    auroc_weighted = float(roc_auc_score(y_unknown, score, sample_weight=weights))

    out = {
        "n_images": int(len(df)),
        "n_clusters": int(df["cluster"].nunique()),
        "largest_cluster": int(sizes.max()),
        "images_in_duplicate_clusters": int((sizes[df["cluster"]].to_numpy() > 1).sum()),
        "accuracy_all_images": acc_all,
        "accuracy_cluster_weighted": acc_weighted,
        "delta_pp": (acc_weighted - acc_all) * 100,
        "auroc_all_images": auroc_all,
        "auroc_cluster_weighted": auroc_weighted,
        "auroc_delta": auroc_weighted - auroc_all,
        "note": "Post-hoc sensitivity only. Each pHash cluster gets total weight 1.",
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
