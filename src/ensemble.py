"""Average model probabilities per fold and report ensemble metrics.

Prerequisite (per fold, per model):
    python src/evaluate_torch.py --model experiments/runs/<run>_fold<k>/best.pt \
        --split data/splits/split_fold_<k>.csv --tta --save-probs --tag tta

Usage:
    python src/ensemble.py --runs custom_cnn efficientnet_b0 mobilenetv3small \
        --probs-tag tta --out-tag ensemble_tta

Outputs:
    docs/results/<out_tag>_fold<k>_metrics.json
    docs/figures/<out_tag>_fold<k>_confusion_matrix.png
    docs/results/<out_tag>_summary.csv / .json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from evaluate_torch import NAMES, bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]


def load_probs(run: str, fold: int, tag: str, run_suffix: str = ""):
    run_dir = ROOT / "experiments" / "runs" / f"{run}_fold{fold}{run_suffix}"
    path = run_dir / (f"probs_{tag}.npz" if tag else "probs.npz")
    if not path.exists():
        raise SystemExit(f"Missing probabilities: {path}")
    data = np.load(path, allow_pickle=False)
    return data["probs"], data["labels"], data["file_id"]


def val_weight(run: str, fold: int, run_suffix: str = "") -> float:
    path = ROOT / "experiments" / "runs" / f"{run}_fold{fold}{run_suffix}" / "final_metrics.csv"
    if not path.exists():
        return 1.0
    with path.open(newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            if record["metric"] == "best_val_accuracy":
                return float(record["value"])
    return 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["custom_cnn", "efficientnet_b0", "mobilenetv3small"],
                        help="run names; optional per-run suffix as name:_cwls")
    parser.add_argument("--run-suffix", default="", help="default run-name suffix for all runs, e.g. _cwls")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--probs-tag", default="tta", help="suffix used by evaluate_torch --tag")
    parser.add_argument("--out-tag", default="ensemble_tta")
    parser.add_argument("--weighting", choices=["uniform", "val"], default="uniform")
    args = parser.parse_args()

    results_dir = ROOT / "docs" / "results"
    fig_dir = ROOT / "docs" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    specs: dict[str, str] = {}
    for spec in args.runs:
        name, sep, suffix = spec.partition(":")
        specs[name] = suffix if sep else args.run_suffix

    rows = []
    per_fold_json = {}
    for fold in range(args.folds):
        probs_list = []
        labels_ref = None
        ids_ref = None
        weights = []
        for run, suffix in specs.items():
            probs, labels, file_id = load_probs(run, fold, args.probs_tag, suffix)
            if labels_ref is None:
                labels_ref, ids_ref = labels, file_id
            else:
                assert np.array_equal(ids_ref, file_id), f"fold {fold}: file order differs for {run}"
                assert np.array_equal(labels_ref, labels), f"fold {fold}: labels differ for {run}"
            probs_list.append(probs)
            weights.append(val_weight(run, fold, suffix) if args.weighting == "val" else 1.0)

        w = np.asarray(weights, dtype=np.float64)
        w /= w.sum()
        ensemble = np.tensordot(w, np.stack(probs_list), axes=1)
        y_pred = ensemble.argmax(axis=1)
        y_true = labels_ref

        lo, hi = bootstrap_ci(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        metrics = {
            "model": "+".join(specs),
            "framework": "pytorch-ensemble",
            "fold": fold,
            "n_images": int(len(y_true)),
            "weights": {run: float(weight) for run, weight in zip(specs, w)},
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "accuracy_ci95": [lo, hi],
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "classification_report": classification_report(y_true, y_pred, target_names=NAMES, output_dict=True),
            "confusion_matrix": cm.tolist(),
            "class_order": NAMES,
        }
        out_json = results_dir / f"{args.out_tag}_fold{fold}_metrics.json"
        out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        per_fold_json[fold] = metrics

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4), NAMES, rotation=30, ha="right")
        ax.set_yticks(range(4), NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{args.out_tag}_fold{fold}_confusion_matrix.png", dpi=150)
        plt.close(fig)

        rows.append(
            {
                "model": args.out_tag,
                "fold": fold,
                "n_test": int(len(y_true)),
                "accuracy": metrics["accuracy"],
                "ci_low": lo,
                "ci_high": hi,
                "macro_f1": metrics["macro_f1"],
            }
        )
        print(f"fold {fold}: accuracy={metrics['accuracy']:.4f} | macro F1={metrics['macro_f1']:.4f}")

    accs = [row["accuracy"] for row in rows]
    f1s = [row["macro_f1"] for row in rows]
    mean_acc = statistics.mean(accs)
    std_acc = statistics.stdev(accs) if len(accs) > 1 else 0.0
    sem = std_acc / math.sqrt(len(accs))
    try:
        from scipy import stats

        t_crit = float(stats.t.ppf(0.975, len(accs) - 1))
    except Exception:
        t_crit = 1.96

    # pooled per-class metrics across folds
    pooled_cm = np.sum([np.array(per_fold_json[f]["confusion_matrix"]) for f in per_fold_json], axis=0)
    diag = np.diag(pooled_cm)
    precision = diag / pooled_cm.sum(axis=0)
    recall = diag / pooled_cm.sum(axis=1)
    f1 = 2 * precision * recall / (precision + recall)
    pooled = {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
              for i, name in enumerate(NAMES)}

    summary = {
        "runs": list(specs),
        "probs_tag": args.probs_tag,
        "weighting": args.weighting,
        "folds": len(rows),
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "ci95_mean": [max(0.0, mean_acc - t_crit * sem), min(1.0, mean_acc + t_crit * sem)],
        "mean_macro_f1": statistics.mean(f1s),
        "std_macro_f1": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
        "pooled_accuracy": float(diag.sum() / pooled_cm.sum()),
        "pooled_macro_f1": float(f1.mean()),
        "pooled_per_class": pooled,
        "per_fold": rows,
    }

    with (results_dir / f"{args.out_tag}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (results_dir / f"{args.out_tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Ensemble summary (test splits) ===")
    print(f"model: {' + '.join(specs)} | weighting: {args.weighting} | probs: {args.probs_tag}")
    print(f"accuracy = {mean_acc:.4f} +/- {std_acc:.4f} "
          f"(95% CI of mean {summary['ci95_mean'][0]:.4f}-{summary['ci95_mean'][1]:.4f}) | "
          f"macro F1 = {summary['mean_macro_f1']:.4f} +/- {summary['std_macro_f1']:.4f}")
    print("\nPooled per-class (across folds):")
    for name, item in pooled.items():
        print(f"  {name:<20} precision={item['precision']:.4f} recall={item['recall']:.4f} f1={item['f1']:.4f}")
    print(f"\nWrote {results_dir / (args.out_tag + '_summary.csv')}")


if __name__ == "__main__":
    main()
