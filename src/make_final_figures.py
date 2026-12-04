"""Final figures for the report (Stage A + Stage B).

Usage:
    python src/make_final_figures.py

Reads:
    docs/results/final_comparison.csv
    docs/results/cwls_tta_fold<k>_metrics.json
    experiments/runs/efficientnet_b0_fold<k>_cwls/history.csv

Writes to docs/figures/:
    final_accuracy_comparison.png
    final_per_class_f1.png
    final_confusion_matrix.png
    final_error_pairs.png
    final_training_curves_cwls.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"
NAMES = ["gray_leaf_spot", "common_rust", "healthy", "northern_leaf_blight"]
PRETTY = {
    "gray_leaf_spot": "Gray leaf spot",
    "common_rust": "Common rust",
    "healthy": "Healthy",
    "northern_leaf_blight": "Northern leaf blight",
}
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def plot_accuracy_comparison() -> None:
    table = pd.read_csv(RESULTS / "final_comparison.csv")
    # Show single models and the best ensemble only, to keep the figure readable.
    keep = [
        "efficientnet_b0 + cwls (TTA)",
        "efficientnet_b0 + cwls + 288px (TTA)",
        "efficientnet_b0 (TTA)",
        "efficientnet_b0 (no TTA)",
        "mobilenetv3small (TTA)",
        "mobilenetv3small (no TTA)",
        "custom_cnn (TTA)",
        "custom_cnn (no TTA)",
        "Custom CNN + EfficientNet + MobileNetV3 (TTA)",
    ]
    table = table[table["experiment"].isin(keep)].sort_values("accuracy_mean")
    labels = (
        table["experiment"]
        .str.replace("efficientnet_b0 + cwls + 288px (TTA)",
                     "EfficientNet-B0 + cwls + TTA @ 288 px", regex=False)
        .str.replace("efficientnet_b0", "EfficientNet-B0", regex=False)
        .str.replace("mobilenetv3small", "MobileNetV3-Small", regex=False)
        .str.replace("custom_cnn", "Custom CNN", regex=False)
        .str.replace("Custom CNN + EfficientNet-B0 + MobileNetV3-Small", "Ensemble (3 models)", regex=False)
    )
    colors = [
        "#DD8452" if "288" in name else "#C44E52" if "cwls" in name else "#4C72B0"
        for name in table["experiment"]
    ]

    fig, ax = plt.subplots(figsize=(9, 5.1))
    y = np.arange(len(table))
    bars = ax.barh(y, table["accuracy_mean"] * 100, xerr=table["accuracy_std"] * 100,
                   color=colors, edgecolor="black", linewidth=0.6, capsize=3, alpha=0.9)
    for bar, name in zip(bars, table["experiment"]):
        if "288" in name:
            bar.set_hatch("//")
    for yi, (_, row) in zip(y, table.iterrows()):
        ax.text(row["accuracy_mean"] * 100 + 0.12, yi, f"{row['accuracy_mean'] * 100:.2f}%", va="center", fontsize=8.5)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(90, 99.5)
    ax.set_xlabel("Test accuracy (%) — 5-fold mean ± SD")
    ax.set_title("Accuracy by model and inference strategy", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_accuracy_comparison.png", dpi=220)
    plt.close(fig)


def plot_per_class_f1() -> None:
    table = pd.read_csv(RESULTS / "final_comparison.csv").set_index("experiment")
    pairs = [
        ("EfficientNet-B0 (no TTA)", "efficientnet_b0 (no TTA)", "#4C72B0"),
        ("EfficientNet-B0 + cwls (TTA)", "efficientnet_b0 + cwls (TTA)", "#C44E52"),
        ("EfficientNet-B0 + cwls (TTA, 288 px)", "efficientnet_b0 + cwls + 288px (TTA)", "#DD8452"),
    ]
    x = np.arange(4)
    width = 0.27
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for i, (label, key, color) in enumerate(pairs):
        values = [table.loc[key, f"{name}_f1"] * 100 for name in NAMES]
        bars = ax.bar(x + (i - 1) * width, values, width, color=color,
                      edgecolor="black", linewidth=0.5, label=label)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [PRETTY[name] for name in NAMES], fontsize=9)
    ax.set_ylim(75, 102)
    ax.set_ylabel("F1 score (%)")
    ax.set_title("Per-class F1 — pooled over all 4,188 out-of-fold predictions", fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_per_class_f1.png", dpi=220)
    plt.close(fig)


def pooled_confusion() -> np.ndarray:
    total = np.zeros((4, 4), dtype=int)
    for fold in range(5):
        data = json.loads((RESULTS / f"cwls_tta_fold{fold}_metrics.json").read_text(encoding="utf-8"))
        total += np.asarray(data["confusion_matrix"])
    return total


def plot_confusion(cm: np.ndarray) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), [PRETTY[n] for n in NAMES], rotation=25, ha="right")
    ax.set_yticks(range(4), [PRETTY[n] for n in NAMES])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(4):
        for j in range(4):
            color = "white" if norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j] * 100:.1f}%)", ha="center", va="center",
                    fontsize=8.5, color=color)
    ax.set_title(f"EfficientNet-B0 + cwls + TTA\naccuracy {np.trace(cm) / cm.sum() * 100:.2f}%",
                 fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised proportion")
    fig.tight_layout()
    fig.savefig(FIGURES / "final_confusion_matrix.png", dpi=220)
    plt.close(fig)


def plot_error_pairs(cm: np.ndarray) -> None:
    pairs = []
    for i in range(4):
        for j in range(4):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], PRETTY[NAMES[i]], PRETTY[NAMES[j]]))
    pairs.sort(reverse=True)
    pairs = pairs[:6]
    labels = [f"{true} → {pred}" for _, true, pred in pairs]
    values = [count for count, _, _ in pairs]

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    bars = ax.barh(range(len(values)), values, color="#C44E52", edgecolor="black", linewidth=0.5)
    for bar in bars:
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                str(int(bar.get_width())), va="center", fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of test images (pooled over folds)")
    ax.set_title(f"Most frequent error pairs — {int(cm.sum() - np.trace(cm))} errors total", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_error_pairs.png", dpi=220)
    plt.close(fig)


def plot_training_curves() -> None:
    histories = []
    for fold in range(5):
        path = ROOT / "experiments" / "runs" / f"efficientnet_b0_fold{fold}_cwls" / "history.csv"
        frame = pd.read_csv(path)
        frame["fold"] = fold
        histories.append(frame)
    max_epoch = max(len(frame) for frame in histories)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, column, title in [(axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")]:
        train = np.full((5, max_epoch), np.nan)
        val = np.full((5, max_epoch), np.nan)
        for i, frame in enumerate(histories):
            train[i, : len(frame)] = frame[f"train_{column}"]
            val[i, : len(frame)] = frame[f"val_{column}"]
        epochs = np.arange(1, max_epoch + 1)
        mean_train, mean_val = np.nanmean(train, 0), np.nanmean(val, 0)
        std_train, std_val = np.nanstd(train, 0), np.nanstd(val, 0)
        for i in range(5):
            ax.plot(epochs, train[i], color="#4C72B0", alpha=0.18, linewidth=0.8)
            ax.plot(epochs, val[i], color="#C44E52", alpha=0.18, linewidth=0.8)
        ax.plot(epochs, mean_train, color="#4C72B0", linewidth=2, label="Train (mean)")
        ax.fill_between(epochs, mean_train - std_train, mean_train + std_train, color="#4C72B0", alpha=0.18)
        ax.plot(epochs, mean_val, color="#C44E52", linewidth=2, label="Validation (mean)")
        ax.fill_between(epochs, mean_val - std_val, mean_val + std_val, color="#C44E52", alpha=0.18)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(f"EfficientNet-B0 + cwls — {title}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_training_curves_cwls.png", dpi=220)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_accuracy_comparison()
    plot_per_class_f1()
    cm = pooled_confusion()
    plot_confusion(cm)
    plot_error_pairs(cm)
    plot_training_curves()
    print(f"Final figures written to {FIGURES}")


if __name__ == "__main__":
    main()
