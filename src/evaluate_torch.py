"""Evaluate a PyTorch checkpoint on a held-out split.

Usage:
    python src/evaluate_torch.py --model experiments/runs/<run>/best.pt --split data/splits/split_fold_0.csv
    python src/evaluate_torch.py --model experiments/runs/<run>/best.pt --split data/splits/split_fold_0.csv \
        --tta --save-probs --tag tta

Outputs:
    docs/results/<run>_<tag>_metrics.json
    docs/figures/<run>_<tag>_confusion_matrix.png
    experiments/runs/<run>/probs_<tag>.npz   (with --save-probs)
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
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils import resample
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from train_torch import LeafDataset, build_model  # reuse the exact same transforms/model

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


def predict_probs(model, loader, device, tta: bool) -> np.ndarray:
    """Return averaged softmax probabilities; TTA = identity + hflip + vflip + both."""
    chunks = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc="predict", leave=False):
            images = images.to(device)
            views = [images]
            if tta:
                views += [
                    torch.flip(images, dims=[3]),      # horizontal
                    torch.flip(images, dims=[2]),      # vertical
                    torch.flip(images, dims=[2, 3]),   # both
                ]
            probs = torch.stack([torch.softmax(model(view), dim=1) for view in views]).mean(dim=0)
            chunks.append(probs.cpu().numpy())
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="data/splits/split_fold_0.csv")
    parser.add_argument("--split-name", default="test")
    parser.add_argument("--tta", action="store_true", help="Average predictions over flips")
    parser.add_argument("--save-probs", action="store_true", help="Save softmax probabilities next to checkpoint")
    parser.add_argument("--tag", default="", help="Suffix for output files, e.g. tta")
    args = parser.parse_args()

    ckpt = torch.load(ROOT / args.model, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"], cfg["num_classes"], cfg["model"] != "custom_cnn").to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    df = pd.read_csv(ROOT / args.split)
    df = df[df["split"] == args.split_name].reset_index(drop=True)
    print(f"Evaluating on {len(df)} images ({args.split_name}) | TTA: {args.tta}")

    imagenet_norm = bool(cfg.get("imagenet_norm", cfg["model"] != "custom_cnn"))
    ds = LeafDataset(df, cfg["img_size"], False, imagenet_norm)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    probs = predict_probs(model, loader, device, args.tta)
    y_pred = probs.argmax(axis=1)
    y_true = df["class_idx"].to_numpy()

    lo, hi = bootstrap_ci(y_true, y_pred)
    metrics = {
        "model": str(args.model),
        "framework": "pytorch",
        "split": str(args.split),
        "split_name": args.split_name,
        "n_images": int(len(df)),
        "tta": bool(args.tta),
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

    model_path = (ROOT / args.model).resolve()
    stem = f"{model_path.parent.name}_{model_path.stem}"  # e.g. custom_cnn_fold0_best
    out_stem = f"{stem}_{args.tag}" if args.tag else stem
    out_json = results_dir / f"{out_stem}_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.save_probs:
        probs_path = model_path.parent / f"probs_{args.tag}.npz" if args.tag else model_path.parent / "probs.npz"
        np.savez_compressed(
            probs_path,
            probs=probs,
            labels=y_true,
            file_id=df["file_id"].astype(str).to_numpy(dtype=str),
            class_order=np.array(NAMES),
            tta=np.array(args.tta),
        )
        print(f"Wrote {probs_path}")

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
    out_png = fig_dir / f"{out_stem}_confusion_matrix.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"Accuracy: {metrics['accuracy']:.4f} (95% CI {lo:.4f}-{hi:.4f})")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Wrote {out_json}\nWrote {out_png}")


if __name__ == "__main__":
    main()
