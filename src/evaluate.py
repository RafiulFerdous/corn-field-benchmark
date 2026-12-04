"""Evaluate a saved model on a held-out split with rigorous metrics.

Usage:
    python src/evaluate.py --model experiments/runs/<run>/best.keras --split data/splits/split_fold_0.csv

Outputs:
    docs/results/<run>_metrics.json
    docs/figures/<run>_confusion_matrix.png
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
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils import resample
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = json.loads((ROOT / "data" / "class_map.json").read_text(encoding="utf-8"))
NAMES = [CLASS_MAP[str(i)] for i in range(4)]


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = resample(np.arange(len(y_true)), random_state=int(rng.integers(1e9)))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(accuracy_score(y_true[idx], y_pred[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="data/splits/split_fold_0.csv")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--split-name", default="test")
    args = parser.parse_args()

    model_path = (ROOT / args.model).resolve()
    model = keras.models.load_model(model_path)
    df = pd.read_csv(ROOT / args.split)
    df = df[df["split"] == args.split_name].reset_index(drop=True)
    print(f"Evaluating on {len(df)} images ({args.split_name})")

    paths = [str(ROOT / p) for p in df["relative_path"]]
    images = []
    for p in paths:
        raw = tf.io.read_file(p)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, (args.img_size, args.img_size))
        images.append(img.numpy())
    x = np.stack(images).astype("float32") / 255.0
    probs = model.predict(x, batch_size=32, verbose=0)
    y_pred = probs.argmax(axis=1)
    y_true = df["class_idx"].to_numpy()

    lo, hi = bootstrap_ci(y_true, y_pred)
    metrics = {
        "model": str(model_path.relative_to(ROOT)),
        "split": str(args.split),
        "split_name": args.split_name,
        "n_images": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_ci95": [lo, hi],
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "classification_report": classification_report(y_true, y_pred, target_names=NAMES, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "class_order": NAMES,
    }

    results_dir = ROOT / "docs" / "results"
    fig_dir = ROOT / "docs" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{model_path.parent.name}_{model_path.stem}"
    out_json = results_dir / f"{stem}_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = np.array(metrics["confusion_matrix"])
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
    out_png = fig_dir / f"{stem}_confusion_matrix.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"Accuracy: {metrics['accuracy']:.4f} (95% CI {lo:.4f}-{hi:.4f})")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Wrote {out_json}\nWrote {out_png}")


if __name__ == "__main__":
    main()
