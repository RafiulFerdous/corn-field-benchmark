"""Build the final, consolidated comparison table for the report.

Combines:
  - single models, no TTA       (cross_validation_summary.csv)
  - single models, TTA          (docs/results/<run>_fold<k>_best_tta_metrics.json)
  - EfficientNet cwls, TTA      (docs/results/cwls_tta_summary.json)
  - ensembles                   (docs/results/ensemble_*_summary.json)

Usage:
    python src/collect_results.py

Outputs:
    docs/results/final_comparison.csv
    docs/results/final_comparison.md
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
NAMES = ["gray_leaf_spot", "common_rust", "healthy", "northern_leaf_blight"]


def t_crit(n: int) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, n - 1))
    except Exception:
        return 1.96


def row_from_folds(accs: list[float], f1s: list[float]) -> dict:
    n = len(accs)
    mean_acc, std_acc = statistics.mean(accs), statistics.stdev(accs) if n > 1 else 0.0
    sem = std_acc / math.sqrt(n)
    crit = t_crit(n)
    return {
        "accuracy_mean": mean_acc,
        "accuracy_std": std_acc,
        "ci95_low": max(0.0, mean_acc - crit * sem),
        "ci95_high": min(1.0, mean_acc + crit * sem),
        "macro_f1_mean": statistics.mean(f1s),
        "macro_f1_std": statistics.stdev(f1s) if n > 1 else 0.0,
    }


def pooled_from_cms(cms: list[list[list[int]]]) -> dict:
    cm = np.sum([np.asarray(c, dtype=float) for c in cms], axis=0)
    diag = np.diag(cm)
    support = cm.sum(axis=1)
    precision = np.divide(diag, cm.sum(axis=0), out=np.zeros(4), where=cm.sum(axis=0) > 0)
    recall = np.divide(diag, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(4), where=(precision + recall) > 0)
    return {
        "pooled_accuracy": float(diag.sum() / cm.sum()),
        "pooled_macro_f1": float(f1.mean()),
        "gray_leaf_spot_f1": float(f1[0]),
        "common_rust_f1": float(f1[1]),
        "healthy_f1": float(f1[2]),
        "northern_leaf_blight_f1": float(f1[3]),
    }


def single_no_tta() -> list[dict]:
    folds = pd.read_csv(RESULTS / "cross_validation_folds.csv")
    per_class = pd.read_csv(RESULTS / "cross_validation_pooled_per_class.csv")
    cms = json.loads((RESULTS / "cross_validation_pooled_confusion.json").read_text(encoding="utf-8"))
    rows = []
    for model, subset in folds.groupby("model"):
        base = row_from_folds(subset["accuracy"].tolist(), subset["macro_f1"].tolist())
        base.update(pooled_from_cms([cms[model]["pooled_confusion_matrix"]]))
        rows.append({"experiment": f"{model} (no TTA)", "model": model, "variant": "baseline", **base})
    return rows


def single_tta() -> list[dict]:
    rows = []
    for model in ["custom_cnn", "efficientnet_b0", "mobilenetv3small"]:
        accs, f1s, cms = [], [], []
        for fold in range(5):
            path = RESULTS / f"{model}_fold{fold}_best_tta_metrics.json"
            if not path.exists():
                break
            data = json.loads(path.read_text(encoding="utf-8"))
            accs.append(data["accuracy"])
            f1s.append(data["macro_f1"])
            cms.append(data["confusion_matrix"])
        if len(accs) == 5:
            base = row_from_folds(accs, f1s)
            base.update(pooled_from_cms(cms))
            rows.append({"experiment": f"{model} (TTA)", "model": model, "variant": "TTA", **base})
    return rows


def from_summary(path: Path, experiment: str, model: str, variant: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "ci95_mean" in data:
        ci = data["ci95_mean"]
    else:
        ci = [data["ci95_mean_low"], data["ci95_mean_high"]]
    row = {
        "experiment": experiment,
        "model": model,
        "variant": variant,
        "accuracy_mean": data["mean_accuracy"],
        "accuracy_std": data["std_accuracy"],
        "ci95_low": ci[0],
        "ci95_high": ci[1],
        "macro_f1_mean": data["mean_macro_f1"],
        "macro_f1_std": data["std_macro_f1"],
        "pooled_accuracy": data.get("pooled_accuracy", float("nan")),
        "pooled_macro_f1": data.get("pooled_macro_f1", float("nan")),
    }
    for name in NAMES:
        row[f"{name}_f1"] = data.get("pooled_per_class", {}).get(name, {}).get("f1", float("nan"))
    return row


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = single_no_tta() + single_tta()

    if (RESULTS / "cwls_tta_summary.json").exists():
        rows.append(from_summary(RESULTS / "cwls_tta_summary.json",
                                 "efficientnet_b0 + cwls (TTA)", "efficientnet_b0", "cwls+TTA"))

    if (RESULTS / "b288_tta_summary.json").exists():
        rows.append(from_summary(RESULTS / "b288_tta_summary.json",
                                 "efficientnet_b0 + cwls + 288px (TTA)", "efficientnet_b0", "stageB"))

    ensembles = [
        ("ensemble_base_summary.json", "Custom CNN + EfficientNet + MobileNetV3 (no TTA)", "ensemble", "ensemble"),
        ("ensemble_tta_summary.json", "Custom CNN + EfficientNet + MobileNetV3 (TTA)", "ensemble", "ensemble+TTA"),
        ("ensemble_tta_en_mnv3_summary.json", "EfficientNet + MobileNetV3 (TTA)", "ensemble", "ensemble+TTA"),
        ("ensemble_tta_cwls_summary.json", "EfficientNet cwls + MobileNetV3 + CNN (TTA)", "ensemble", "ensemble+TTA"),
    ]
    for filename, label, model, variant in ensembles:
        path = RESULTS / filename
        if path.exists():
            rows.append(from_summary(path, label, model, variant))

    columns = [
        "experiment", "model", "variant", "accuracy_mean", "accuracy_std",
        "ci95_low", "ci95_high", "macro_f1_mean", "macro_f1_std",
        "pooled_accuracy", "pooled_macro_f1",
        "gray_leaf_spot_f1", "common_rust_f1", "healthy_f1", "northern_leaf_blight_f1",
    ]
    table = pd.DataFrame(rows)[columns]
    table = table.sort_values("accuracy_mean", ascending=False)
    table.to_csv(RESULTS / "final_comparison.csv", index=False)

    lines = [
        "# Final comparison — 5-fold grouped CV, pooled test set (n = 4,188)",
        "",
        "Each image is tested exactly once across the five folds. `mean`/`std` are across folds;",
        "`pooled` metrics are computed on all 4,188 out-of-fold predictions.",
        "",
        "> **Final model:** `efficientnet_b0 + cwls (TTA)` at 224 px (96.92%). The 288 px row",
        "> is an ablation that was **not promoted** (+0.10 pp, McNemar p = 0.70).",
        "",
        "| Experiment | Accuracy (mean ± SD) | 95% CI of mean | Macro F1 | Pooled acc | GLS F1 |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['experiment']} | {row['accuracy_mean'] * 100:.2f} ± {row['accuracy_std'] * 100:.2f}% | "
            f"{row['ci95_low'] * 100:.2f}–{row['ci95_high'] * 100:.2f}% | "
            f"{row['macro_f1_mean'] * 100:.2f}% | {row['pooled_accuracy'] * 100:.2f}% | "
            f"{row['gray_leaf_spot_f1'] * 100:.1f}% |"
        )
    (RESULTS / "final_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {RESULTS / 'final_comparison.csv'}")


if __name__ == "__main__":
    main()
