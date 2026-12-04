"""Post-hoc robustness analysis for the BD-SC cross-country test.

The pre-specified BD-SC evaluation is the full set. This script adds three
clearly-labelled post-hoc views:

1. high-resolution photos only (width >= 1000 px), because 1,311 archive files
   are exactly 200x200 PNGs although the dataset description calls all images
   "high-resolution field images";
2. the 200 px subset alone, for the same reason;
3. pHash-cluster-weighted metrics, so burst photos do not dominate.

It also recomputes open-set AUROC and rejection at 95% known acceptance within
each view. Nothing here changes the headline CD&S result or the pre-specified
BD-SC full-set result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "docs" / "results" / "external_bd_sc_predictions.csv"
MANIFEST = ROOT / "data" / "external" / "bd_sc" / "manifest.csv"
LEAK = ROOT / "data" / "external" / "bd_sc" / "leakage_report.json"
OUT_JSON = ROOT / "docs" / "results" / "external_bd_sc_robustness.json"
OUT_MD = ROOT / "docs" / "results" / "external_bd_sc_robustness.md"

KNOWN_COLS = [0, 1, 2]
KNOWN_NAMES = ["gray_leaf_spot", "common_rust", "healthy"]
SEED = 42
N_BOOT = 1000


def boot_ci(values: np.ndarray, metric: str) -> list[float]:
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(values), len(values))
        out.append(float(values[idx].mean() if metric == "mean" else np.median(values[idx])))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


class UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def view_metrics(df: pd.DataFrame) -> dict:
    known = df[df["known"]].copy()
    unknown = df[~df["known"]].copy()
    known["correct_full"] = (known["pred_idx"] == known["class_idx"]).astype(float)
    restricted_cols = np.array(KNOWN_COLS)
    known["pred_restr"] = restricted_cols[known[[f"p_{n}" for n in KNOWN_NAMES]].to_numpy().argmax(axis=1)]
    known["correct_restr"] = (known["pred_restr"] == known["class_idx"]).astype(float)

    by_class = {}
    for cls, name in zip(KNOWN_COLS, KNOWN_NAMES):
        g = known[known["class_idx"] == cls]
        by_class[name] = {
            "n": int(len(g)),
            "recall_full": float(g["correct_full"].mean()),
            "recall_restricted": float(g["correct_restr"].mean()),
        }

    y_unknown = (~df["known"].astype(bool)).astype(int).to_numpy()
    score = 1.0 - df[["p_gray_leaf_spot", "p_common_rust", "p_healthy", "p_northern_leaf_blight"]].max(axis=1).to_numpy()
    if len(unknown) == 0 or len(known) == 0:
        auroc = None
        rej = None
        acc95 = None
    else:
        fpr, tpr, thr = roc_curve(y_unknown, score)
        idx = min(int(np.searchsorted(fpr, 0.05)), len(thr) - 1)
        auroc = float(roc_auc_score(y_unknown, score))
        rej = float(tpr[idx])
        acc95 = float(1 - fpr[min(int(np.searchsorted(tpr, 0.95)), len(thr) - 1)])

    present = [c for c in KNOWN_COLS if (known["class_idx"] == c).any()]
    return {
        "n": int(len(df)),
        "n_known": int(len(known)),
        "n_unknown": int(len(unknown)),
        "accuracy_full": float(known["correct_full"].mean()),
        "accuracy_full_ci95": boot_ci(known["correct_full"].to_numpy(), "mean"),
        "accuracy_restricted": float(known["correct_restr"].mean()),
        "accuracy_restricted_ci95": boot_ci(known["correct_restr"].to_numpy(), "mean"),
        "macro_f1_restricted": float(
            f1_score(known["class_idx"], known["pred_restr"], labels=present, average="macro", zero_division=0)
        ),
        "macro_f1_classes": [KNOWN_NAMES[KNOWN_COLS.index(c)] for c in present],
        "per_class": by_class,
        "pred_distribution": {str(i): int((known["pred_idx"] == i).sum()) for i in range(4)},
        "auroc_msp_all": auroc,
        "unknown_recall_at_95_known": rej,
        "known_acceptance_at_95_unknown": acc95,
    }


def cluster_weights(df: pd.DataFrame) -> np.ndarray:
    pairs = json.loads(LEAK.read_text(encoding="utf-8"))["within_bd_duplicates"]["pairs"]
    uf = UF(df["file_id"].tolist())
    for p in pairs:
        if p["a"] in uf.p and p["b"] in uf.p:
            uf.union(p["a"], p["b"])
    roots = pd.Series({f: uf.find(f) for f in df["file_id"]})
    sizes = roots.value_counts()
    return roots.map(sizes).rdiv(1.0).to_numpy(), roots


def main() -> None:
    pred = pd.read_csv(PRED, dtype={"file_id": str})
    man = pd.read_csv(MANIFEST, dtype={"file_id": str})[["file_id", "width", "height"]]
    df = pred.merge(man, on="file_id", how="left")
    df["high_res"] = df["width"] >= 1000

    weights, roots = cluster_weights(df)
    df["cluster_weight"] = weights
    df["cluster"] = roots.to_numpy()

    views = {
        "full_set": df,
        "high_res_only": df[df["high_res"]],
        "small_200px_only": df[~df["high_res"]],
    }
    out = {
        "note": (
            "Post-hoc robustness views. The pre-specified BD-SC result is full_set. "
            "high_res_only drops 200x200 PNGs that contradict the dataset description."
        ),
        "n_clusters_within_bd": int(df["cluster"].nunique()),
        "views": {k: view_metrics(v) for k, v in views.items()},
    }

    # Cluster-weighted known accuracy and AUROC, full set and high-res.
    for name, v in views.items():
        known = v[v["known"]]
        if len(known):
            w = known["cluster_weight"].to_numpy()
            out["views"][name]["accuracy_full_cluster_weighted"] = float(
                np.average((known["pred_idx"] == known["class_idx"]).astype(float), weights=w)
            )
            cols = [f"p_{n}" for n in KNOWN_NAMES]
            pred_restr = np.array(KNOWN_COLS)[known[cols].to_numpy().argmax(axis=1)]
            out["views"][name]["accuracy_restricted_cluster_weighted"] = float(
                np.average((pred_restr == known["class_idx"]).astype(float), weights=w)
            )
            y_unknown = (~v["known"].astype(bool)).astype(int).to_numpy()
            score = 1.0 - v[["p_gray_leaf_spot", "p_common_rust", "p_healthy", "p_northern_leaf_blight"]].max(axis=1).to_numpy()
            if y_unknown.min() != y_unknown.max():
                out["views"][name]["auroc_cluster_weighted"] = float(
                    roc_auc_score(y_unknown, score, sample_weight=v["cluster_weight"].to_numpy())
                )
            else:
                out["views"][name]["auroc_cluster_weighted"] = None

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    hdr = "| View | n | Known | Acc full | Acc restricted | Macro-F1 | AUROC | Unknown rej. @95% |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [
        "# BD-SC robustness views (post-hoc)",
        "",
        "> The pre-specified cross-country result is `full_set`. Every other row is",
        "> post-hoc and exists because the archive contains 1,311 files at exactly",
        "> 200x200 px, which contradicts its description of high-resolution field images.",
        "",
        hdr,
        sep,
    ]
    def pct(x, digits=1):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.{digits}f}%"

    def num(x, digits=3):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"

    for name, m in out["views"].items():
        lines.append(
            f"| {name} | {m['n']} | {m['n_known']} | {pct(m['accuracy_full'], 2)} | "
            f"{pct(m['accuracy_restricted'], 2)} | {pct(m['macro_f1_restricted'], 2)} | "
            f"{num(m['auroc_msp_all'])} | {pct(m['unknown_recall_at_95_known'])} |"
        )
    lines += [
        "",
        "Macro-F1 is computed over the known classes present in each view ",
        "(high-resolution has no common-rust images, so it covers GLS and healthy only).",
        "",
        "Per-class restricted recall:",
        "",
        "| View | GLS | Rust | Healthy |",
        "|---|---:|---:|---:|",
    ]
    for name, m in out["views"].items():
        c = m["per_class"]
        lines.append(
            f"| {name} | {pct(c['gray_leaf_spot']['recall_restricted'])} | "
            f"{pct(c['common_rust']['recall_restricted'])} | {pct(c['healthy']['recall_restricted'])} |"
        )
    lines += [
        "",
        "Cluster-weighted (post-hoc, each pHash cluster total weight 1):",
        "",
        "| View | Acc full | Acc restricted | AUROC |",
        "|---|---:|---:|---:|",
    ]
    for name, m in out["views"].items():
        lines.append(
            f"| {name} | {pct(m.get('accuracy_full_cluster_weighted'), 2)} | "
            f"{pct(m.get('accuracy_restricted_cluster_weighted'), 2)} | "
            f"{num(m.get('auroc_cluster_weighted'))} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_JSON}\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
