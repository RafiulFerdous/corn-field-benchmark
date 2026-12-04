"""Generate publication-quality figures from the 5-fold results.

Usage:
    python src/make_figures.py
    python src/make_figures.py --tag _final --run-suffix _cwls

Reads:
    docs/results/cross_validation[_tag]_folds.csv
    docs/results/cross_validation[_tag]_pooled_per_class.csv
    docs/results/cross_validation[_tag]_pooled_confusion.json
    experiments/runs/<model>_fold<k>[_suffix]/history.csv
    data/manifest.csv

Writes to docs/figures/:
    fig_class_distribution.png
    fig_model_comparison[_tag].png
    fig_per_class_f1[_tag].png
    fig_confusion_matrix_<model>[_tag].png
    fig_training_curves_<model>[_suffix][_tag].png
    fig_example_images.png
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
PRETTY = {
    "gray_leaf_spot": "Gray leaf spot",
    "common_rust": "Common rust",
    "healthy": "Healthy",
    "northern_leaf_blight": "Northern leaf blight",
}
MODEL_LABEL = {
    "custom_cnn": "Custom CNN",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenetv3small": "MobileNetV3-Small",
}
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def fig_class_distribution(out_dir: Path) -> None:
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    counts = manifest["class"].value_counts().reindex(NAMES)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([PRETTY[name] for name in NAMES], counts.values, color=COLORS, edgecolor="black", linewidth=0.6)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 15, f"{value:,}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Number of images")
    ax.set_title(f"Class distribution (n = {int(counts.sum()):,})", fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_class_distribution.png", dpi=200)
    plt.close(fig)


def fig_example_images(out_dir: Path) -> None:
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, name in zip(axes, NAMES):
        row = manifest[manifest["class"] == name].iloc[0]
        image = plt.imread(ROOT / row["relative_path"])
        ax.imshow(image)
        ax.set_title(PRETTY[name], fontsize=12)
        ax.axis("off")
    fig.suptitle("One example per class", fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_example_images.png", dpi=200)
    plt.close(fig)


def fig_training_curves(out_dir: Path, run_suffix: str, tag: str) -> None:
    for model in MODEL_LABEL:
        histories = []
        for fold in range(5):
            path = ROOT / "experiments" / "runs" / f"{model}_fold{fold}{run_suffix}" / "history.csv"
            if path.exists():
                frame = pd.read_csv(path)
                frame["fold"] = fold
                histories.append(frame)
        if not histories:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, column, title in [
            (axes[0], "loss", "Loss"),
            (axes[1], "accuracy", "Accuracy"),
        ]:
            train_col, val_col = f"train_{column}", f"val_{column}"
            max_epoch = max(len(frame) for frame in histories)
            train = np.full((len(histories), max_epoch), np.nan)
            val = np.full((len(histories), max_epoch), np.nan)
            for row, frame in enumerate(histories):
                train[row, : len(frame)] = frame[train_col]
                val[row, : len(frame)] = frame[val_col]
            epochs = np.arange(1, max_epoch + 1)
            mean_train, mean_val = np.nanmean(train, axis=0), np.nanmean(val, axis=0)
            std_train, std_val = np.nanstd(train, axis=0), np.nanstd(val, axis=0)

            for row in range(len(histories)):
                ax.plot(epochs, train[row], color="#4C72B0", alpha=0.15, linewidth=0.8)
                ax.plot(epochs, val[row], color="#C44E52", alpha=0.15, linewidth=0.8)
            ax.plot(epochs, mean_train, color="#4C72B0", linewidth=2, label="Train (mean)")
            ax.fill_between(epochs, mean_train - std_train, mean_train + std_train, color="#4C72B0", alpha=0.18)
            ax.plot(epochs, mean_val, color="#C44E52", linewidth=2, label="Validation (mean)")
            ax.fill_between(epochs, mean_val - std_val, mean_val + std_val, color="#C44E52", alpha=0.18)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.set_title(f"{MODEL_LABEL[model]} — {title}")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        suffix = f"{run_suffix}{tag}"
        fig.savefig(out_dir / f"fig_training_curves_{model}{suffix}.png", dpi=200)
        plt.close(fig)


def fig_model_comparison(out_dir: Path, folds_csv: Path, tag: str) -> None:
    folds = pd.read_csv(folds_csv)
    summary = folds.groupby("model").agg(
        mean_acc=("accuracy", "mean"),
        std_acc=("accuracy", "std"),
        mean_f1=("macro_f1", "mean"),
        std_f1=("macro_f1", "std"),
        folds=("fold", "count"),
    )

    models = list(summary.index)
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars1 = ax.bar(x - width / 2, summary["mean_acc"] * 100, width,
                   yerr=summary["std_acc"] * 100, capsize=4,
                   color="#4C72B0", edgecolor="black", linewidth=0.6, label="Accuracy")
    bars2 = ax.bar(x + width / 2, summary["mean_f1"] * 100, width,
                   yerr=summary["std_f1"] * 100, capsize=4,
                   color="#DD8452", edgecolor="black", linewidth=0.6, label="Macro F1")
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 1.2, f"{height:.1f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [MODEL_LABEL.get(m, m) for m in models])
    ax.set_ylim(min(summary["mean_f1"].min() * 100 - 6, 85), 101)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"5-fold cross-validation (mean ± SD, {int(summary['folds'].max())} folds)", fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_model_comparison{tag}.png", dpi=200)
    plt.close(fig)


def fig_per_class_f1(out_dir: Path, per_class_csv: Path, tag: str) -> None:
    table = pd.read_csv(per_class_csv)
    table = table[table["class"].isin(NAMES)]
    models = list(dict.fromkeys(table["model"]))
    x = np.arange(len(NAMES))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, model in enumerate(models):
        subset = table[table["model"] == model].set_index("class").reindex(NAMES)
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, subset["f1"] * 100, width,
                      color=COLORS[i % len(COLORS)], edgecolor="black", linewidth=0.5,
                      label=MODEL_LABEL.get(model, model))
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [PRETTY[name] for name in NAMES])
    ax.set_ylim(min(table["f1"].min() * 100 - 6, 80), 101.5)
    ax.set_ylabel("F1 score (%)")
    ax.set_title("Per-class F1 (pooled over folds)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_per_class_f1{tag}.png", dpi=200)
    plt.close(fig)


def fig_confusion(out_dir: Path, pooled_json: Path, tag: str) -> None:
    data = json.loads(pooled_json.read_text(encoding="utf-8"))
    for model, entry in data.items():
        cm = np.asarray(entry["pooled_confusion_matrix"])
        norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(4), [PRETTY[name] for name in NAMES], rotation=25, ha="right")
        ax.set_yticks(range(4), [PRETTY[name] for name in NAMES])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        for i in range(4):
            for j in range(4):
                color = "white" if norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({norm[i, j] * 100:.1f}%)",
                        ha="center", va="center", fontsize=8.5, color=color)
        ax.set_title(f"{MODEL_LABEL.get(model, model)} — pooled confusion matrix\n"
                     f"accuracy {entry['accuracy'] * 100:.2f}%, macro F1 {entry['macro_f1'] * 100:.2f}%",
                     fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised proportion")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_confusion_matrix_{model}{tag}.png", dpi=200)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="suffix of the results files, e.g. _final")
    parser.add_argument("--run-suffix", default="", help="run-name suffix of the training runs, e.g. _cwls")
    args = parser.parse_args()

    results_dir = ROOT / "docs" / "results"
    out_dir = ROOT / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_csv = results_dir / f"cross_validation{args.tag}_folds.csv"
    per_class_csv = results_dir / f"cross_validation{args.tag}_pooled_per_class.csv"
    pooled_json = results_dir / f"cross_validation{args.tag}_pooled_confusion.json"
    for path in (folds_csv, per_class_csv, pooled_json):
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")

    fig_class_distribution(out_dir)
    fig_example_images(out_dir)
    fig_training_curves(out_dir, args.run_suffix, args.tag)
    fig_model_comparison(out_dir, folds_csv, args.tag)
    fig_per_class_f1(out_dir, per_class_csv, args.tag)
    fig_confusion(out_dir, pooled_json, args.tag)
    print(f"Figures written to {out_dir}")


if __name__ == "__main__":
    main()
