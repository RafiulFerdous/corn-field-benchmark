"""Evaluate the frozen 5-fold CD&S external test set.

This script is deliberately *zero-shot*: no CD&S image is used for training,
threshold selection, or model selection. The five final 224 px cwls checkpoints
are loaded, applied to every external image, and evaluated in three ways:

1. Closed-set (GLS + NLB): accuracy / macro-F1, with both the full 4-class
   argmax and a restricted 2-class argmax.
2. Open-set (NLS as unknown): AUROC / AUPR for unknown detection, TNR at 95%
   known recall, and the NLS prediction distribution.
3. Calibration: ECE, MCE, Brier, reliability bins, and cross-validated
   temperature scaling on the external known set (clearly marked as target-
   domain calibration).

The final model is the 224 px EfficientNet-B0 + class weights + label smoothing
+ 4-view TTA. Probabilities are averaged over the four views and over the five
fold models (the "ensemble" row). Per-fold rows are also reported so the reader
can see model-to-model variation.

Usage:
    python src/evaluate_external.py
    python src/evaluate_external.py --no-tta
    python src/evaluate_external.py --folds 3 --batch-size 16

Outputs:
    docs/results/external_cds_metrics.json
    docs/results/external_cds_per_fold.csv
    docs/results/external_cds_predictions.csv
    docs/results/external_cds_risk_coverage.csv
    docs/results/external_cds_calibration_bins.csv
    docs/results/external_cds_review_sample.csv
    docs/results/external_cds_summary.md
    docs/figures/external_cds_*.png
    experiments/external/cds/probs_fold<k>.npz
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from train_torch import build_model

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = json.loads((ROOT / "data" / "class_map.json").read_text(encoding="utf-8"))
NAMES = [CLASS_MAP[str(i)] for i in range(4)]
KNOWN_COLS = [0, 3]
KNOWN_NAMES = [NAMES[0], NAMES[3]]
EXTERNAL_MANIFEST = ROOT / "data" / "external" / "cds" / "manifest.csv"
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"
PROBS_DIR = ROOT / "experiments" / "external" / "cds"
N_BOOT = 1000
N_BINS = 15
SEED = 42


class ExternalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int, imagenet_norm: bool):
        self.paths = [str(ROOT / p) for p in df["relative_path"]]
        mean = [0.485, 0.456, 0.406] if imagenet_norm else [0.5, 0.5, 0.5]
        std = [0.229, 0.224, 0.225] if imagenet_norm else [0.5, 0.5, 0.5]
        self.tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            image = self.tf(im.convert("RGB"))
        return image, idx


def load_fold_model(run_dir: Path, device: torch.device):
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"Missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], cfg["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    imagenet_norm = bool(cfg.get("imagenet_norm", cfg["model"] != "custom_cnn"))
    return model, cfg, imagenet_norm


def predict_probs(model, loader, device, tta: bool, use_amp: bool) -> np.ndarray:
    chunks = []
    with torch.inference_mode():
        for images, _ in tqdm(loader, desc="predict", leave=False):
            images = images.to(device, non_blocking=True)
            views = [images]
            if tta:
                views += [
                    torch.flip(images, dims=[3]),
                    torch.flip(images, dims=[2]),
                    torch.flip(images, dims=[2, 3]),
                ]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                probs = torch.stack([torch.softmax(model(view).float(), dim=1) for view in views]).mean(dim=0)
            chunks.append(probs.cpu().numpy())
    return np.concatenate(chunks)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = N_BINS):
    confidence = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    mce = 0.0
    n = len(y_true)
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin_lower": float(lower),
                    "bin_upper": float(upper),
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                }
            )
            continue
        avg_conf = float(confidence[mask].mean())
        acc = float(correct[mask].mean())
        gap = abs(acc - avg_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        rows.append(
            {
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "count": count,
                "avg_confidence": avg_conf,
                "accuracy": acc,
            }
        )
    return {"ece": float(ece), "mce": float(mce), "bins": rows}


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / max(temperature, 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    def nll(temperature: float) -> float:
        scaled = apply_temperature(probs, temperature)
        picked = scaled[np.arange(len(y_true)), y_true]
        return float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))

    result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(result.x)


def cross_validated_temperature(probs: np.ndarray, y_true: np.ndarray, n_splits: int = 5) -> dict:
    """Fit T on 4/5 of the external known set and evaluate ECE on the held-out 1/5."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    per_fold = []
    for train_idx, test_idx in skf.split(probs, y_true):
        temperature = fit_temperature(probs[train_idx], y_true[train_idx])
        scaled = apply_temperature(probs[test_idx], temperature)
        calibration = expected_calibration_error(scaled, y_true[test_idx])
        per_fold.append(
            {
                "temperature": temperature,
                "ece": calibration["ece"],
                "n_test": int(len(test_idx)),
            }
        )
    return {
        "temperature_mean": float(np.mean([row["temperature"] for row in per_fold])),
        "temperature_std": float(np.std([row["temperature"] for row in per_fold], ddof=1)),
        "ece_mean": float(np.mean([row["ece"] for row in per_fold])),
        "ece_std": float(np.std([row["ece"] for row in per_fold], ddof=1)),
        "folds": per_fold,
        "note": "T is fitted on 4/5 of the CD&S known set and evaluated on the held-out 1/5; this is target-domain calibration, not a source-only result.",
    }


def bootstrap_ci_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(float(accuracy_score(y_true[idx], y_pred[idx])))
    if not scores:
        return [float("nan"), float("nan")]
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def bootstrap_ci_f1(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(
            float(f1_score(y_true[idx], y_pred[idx], labels=KNOWN_COLS, average="macro", zero_division=0))
        )
    if not scores:
        return [float("nan"), float("nan")]
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def bootstrap_ci_auc(y_unknown: np.ndarray, scores: np.ndarray, n_boot: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_unknown), len(y_unknown))
        if len(np.unique(y_unknown[idx])) < 2:
            continue
        values.append(float(roc_auc_score(y_unknown[idx], scores[idx])))
    if not values:
        return [float("nan"), float("nan")]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def closed_set_metrics(probs: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray, cds_split: np.ndarray) -> dict:
    p = probs[known_mask]
    y = y_true[known_mask]
    splits = cds_split[known_mask]

    pred_full = p.argmax(axis=1)
    restricted_cols = np.array(KNOWN_COLS)
    pred_restricted = restricted_cols[p[:, KNOWN_COLS].argmax(axis=1)]

    accuracy_full = float(accuracy_score(y, pred_full))
    accuracy_restricted = float(accuracy_score(y, pred_restricted))
    macro_f1_full = float(f1_score(y, pred_full, labels=KNOWN_COLS, average="macro", zero_division=0))
    macro_f1_restricted = float(f1_score(y, pred_restricted, labels=KNOWN_COLS, average="macro", zero_division=0))

    report = classification_report(
        y,
        pred_restricted,
        labels=KNOWN_COLS,
        target_names=KNOWN_NAMES,
        output_dict=True,
        zero_division=0,
    )

    cm_full = confusion_matrix(y, pred_full, labels=KNOWN_COLS)
    # Expand the predicted columns to all four model classes for a 2x4 view.
    cm_full_4col = np.zeros((2, 4), dtype=int)
    for col in range(4):
        cm_full_4col[:, col] = ((y[:, None] == np.array(KNOWN_COLS)[None, :]) & (pred_full[:, None] == col)).sum(axis=0)
    cm_restricted = confusion_matrix(y, pred_restricted, labels=KNOWN_COLS)

    by_split = {}
    for split in sorted(set(splits.tolist())):
        mask = splits == split
        if mask.sum() == 0:
            continue
        by_split[str(split)] = {
            "n": int(mask.sum()),
            "accuracy_full": float(accuracy_score(y[mask], pred_full[mask])),
            "accuracy_restricted": float(accuracy_score(y[mask], pred_restricted[mask])),
        }

    return {
        "n": int(len(y)),
        "accuracy_full": accuracy_full,
        "accuracy_full_ci95": bootstrap_ci_accuracy(y, pred_full),
        "macro_f1_full": macro_f1_full,
        "macro_f1_full_ci95": bootstrap_ci_f1(y, pred_full),
        "accuracy_restricted": accuracy_restricted,
        "accuracy_restricted_ci95": bootstrap_ci_accuracy(y, pred_restricted),
        "macro_f1_restricted": macro_f1_restricted,
        "macro_f1_restricted_ci95": bootstrap_ci_f1(y, pred_restricted),
        "per_class_restricted": report,
        "confusion_full_2x4": cm_full_4col.tolist(),
        "confusion_restricted_2x2": cm_restricted.tolist(),
        "pred_distribution_full": {NAMES[i]: int((pred_full == i).sum()) for i in range(4)},
        "by_cds_split": by_split,
    }


def open_set_metrics(probs: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray) -> dict:
    y_unknown = (~known_mask).astype(int)
    max_prob = probs.max(axis=1)
    unknown_score = 1.0 - max_prob
    pred = probs.argmax(axis=1)

    auroc = float(roc_auc_score(y_unknown, unknown_score))
    aupr = float(average_precision_score(y_unknown, unknown_score))
    fpr, tpr, thresholds = roc_curve(y_unknown, unknown_score)

    # Deployment threshold: accept 95% of known images (reject at most 5%).
    idx_known95 = int(np.searchsorted(fpr, 0.05))
    idx_known95 = min(idx_known95, len(thresholds) - 1)
    threshold_known95 = float(thresholds[idx_known95])
    known_acceptance_95 = float(1.0 - fpr[idx_known95])
    unknown_recall_at_95_known = float(tpr[idx_known95])

    # Opposite operating point: reject 95% of unknown images.
    idx_unknown95 = int(np.searchsorted(tpr, 0.95))
    idx_unknown95 = min(idx_unknown95, len(thresholds) - 1)
    threshold_unknown95 = float(thresholds[idx_unknown95])
    known_acceptance_at_95_unknown = float(1.0 - fpr[idx_unknown95])


    known_scores = unknown_score[known_mask]
    unknown_scores = unknown_score[~known_mask]
    known_correct = pred[known_mask] == y_true[known_mask]
    known_pred = pred[known_mask]

    unknown_pred = pred[~known_mask]
    unknown_pred_dist = {NAMES[i]: int((unknown_pred == i).sum()) for i in range(4)}
    unknown_as_known = float(np.mean(np.isin(unknown_pred, KNOWN_COLS)))
    unknown_as_nlb = float(np.mean(unknown_pred == 3))
    unknown_as_gls = float(np.mean(unknown_pred == 0))

    # Known-only selective accuracy and open-set rejection at matched coverage.
    order = np.argsort(-max_prob[known_mask])
    coverages = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50]
    risk_coverage = []
    rejection_curve = []
    for coverage in coverages:
        k = max(1, int(math.ceil(coverage * len(known_scores))))
        selected = order[:k]
        selective_accuracy = float(known_correct[selected].mean())
        threshold = float(np.quantile(known_scores, coverage))
        unknown_rejection = float(np.mean(unknown_scores > threshold))
        risk_coverage.append(
            {
                "coverage": coverage,
                "known_selective_accuracy": selective_accuracy,
                "n_known": k,
            }
        )
        rejection_curve.append(
            {
                "known_coverage": coverage,
                "unknown_rejection_rate": unknown_rejection,
                "threshold_unknown_score": threshold,
            }
        )

    return {
        "n_known": int(known_mask.sum()),
        "n_unknown": int((~known_mask).sum()),
        "auroc_msp": auroc,
        "auroc_msp_ci95": bootstrap_ci_auc(y_unknown, unknown_score),
        "aupr_msp": aupr,
        "unknown_recall_at_95_known_acceptance": unknown_recall_at_95_known,
        "known_acceptance_at_95_unknown_recall": known_acceptance_at_95_unknown,
        "threshold_at_95_known_acceptance": threshold_known95,
        "threshold_at_95_unknown_recall": threshold_unknown95,
        # Backwards-compatible alias: TNR when unknown recall is 95%.
        "tnr_at_95tpr": known_acceptance_at_95_unknown,
        "known_score_mean": float(known_scores.mean()),
        "unknown_score_mean": float(unknown_scores.mean()),
        "unknown_as_known_rate": unknown_as_known,
        "unknown_as_nlb_rate": unknown_as_nlb,
        "unknown_as_gls_rate": unknown_as_gls,
        "unknown_pred_distribution": unknown_pred_dist,
        "known_pred_distribution": {NAMES[i]: int((known_pred == i).sum()) for i in range(4)},
        "risk_coverage_known": risk_coverage,
        "rejection_curve": rejection_curve,
        "operating_point_note": (
            "unknown_recall_at_95_known_acceptance is the deployment-relevant number: "
            "reject at most 5% of GLS/NLB images, then measure the fraction of NLS rejected. "
            "known_acceptance_at_95_unknown_recall is the opposite operating point."
        ),
    }


def calibration_metrics(probs: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray) -> dict:
    p = probs[known_mask]
    y = y_true[known_mask]
    calibration = expected_calibration_error(p, y)
    onehot = np.zeros((len(y), 4), dtype=np.float64)
    onehot[np.arange(len(y)), y] = 1.0
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    nll = float(log_loss(y, p, labels=list(range(4))))
    temperature = cross_validated_temperature(p, y)
    return {
        "ece": calibration["ece"],
        "mce": calibration["mce"],
        "brier": brier,
        "nll": nll,
        "bins": calibration["bins"],
        "temperature_cv": temperature,
    }


def aggregate(per_fold: list[dict]) -> dict:
    def collect(section: str, key: str) -> list[float]:
        return [row[section][key] for row in per_fold if row[section].get(key) is not None]

    def stats(values: list[float]) -> dict:
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "values": values,
        }

    return {
        "accuracy_full": stats(collect("closed_set", "accuracy_full")),
        "accuracy_restricted": stats(collect("closed_set", "accuracy_restricted")),
        "macro_f1_full": stats(collect("closed_set", "macro_f1_full")),
        "macro_f1_restricted": stats(collect("closed_set", "macro_f1_restricted")),
        "auroc_msp": stats(collect("open_set", "auroc_msp")),
        "tnr_at_95tpr": stats(collect("open_set", "tnr_at_95tpr")),
        "ece": stats(collect("calibration", "ece")),
        "brier": stats(collect("calibration", "brier")),
    }


def plot_confusion(ensemble: dict, out_path: Path) -> None:
    cm_full = np.array(ensemble["closed_set"]["confusion_full_2x4"])
    cm_restricted = np.array(ensemble["closed_set"]["confusion_restricted_2x2"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    row_sums = cm_full.sum(axis=1, keepdims=True)
    normalized = np.divide(cm_full, row_sums, out=np.zeros_like(cm_full, dtype=float), where=row_sums != 0)
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), NAMES, rotation=30, ha="right")
    ax.set_yticks(range(2), KNOWN_NAMES)
    ax.set_xlabel("Predicted (4-class model)")
    ax.set_ylabel("True CD&S class")
    for i in range(2):
        for j in range(4):
            ax.text(j, i, f"{cm_full[i, j]}\n{normalized[i, j]:.0%}", ha="center", va="center",
                    color="white" if normalized[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title("Full 4-class argmax")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    row_sums = cm_restricted.sum(axis=1, keepdims=True)
    normalized = np.divide(cm_restricted, row_sums, out=np.zeros_like(cm_restricted, dtype=float), where=row_sums != 0)
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(2), KNOWN_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(2), KNOWN_NAMES)
    ax.set_xlabel("Predicted (restricted to GLS/NLB)")
    ax.set_ylabel("True CD&S class")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_restricted[i, j]}\n{normalized[i, j]:.0%}", ha="center", va="center",
                    color="white" if normalized[i, j] > 0.5 else "black", fontsize=10)
    ax.set_title("Restricted 2-class argmax")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_reliability(calibration: dict, out_path: Path) -> None:
    bins = calibration["bins"]
    xs = [row["avg_confidence"] for row in bins if row["count"] > 0]
    ys = [row["accuracy"] for row in bins if row["count"] > 0]
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(xs, ys, "o-", color="#C44E52", label=f"ECE = {calibration['ece']:.3f}")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("CD&S external calibration (known classes)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_risk_coverage(ensemble: dict, out_path: Path) -> None:
    risk = pd.DataFrame(ensemble["open_set"]["risk_coverage_known"])
    rejection = pd.DataFrame(ensemble["open_set"]["rejection_curve"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    axes[0].plot(risk["coverage"] * 100, risk["known_selective_accuracy"] * 100, "o-", color="#4C72B0")
    axes[0].set_xlabel("Coverage of known (GLS/NLB) images (%)")
    axes[0].set_ylabel("Selective accuracy (%)")
    axes[0].set_title("Risk-coverage on known classes")
    axes[0].grid(alpha=0.3)
    axes[0].invert_xaxis()

    axes[1].plot(rejection["known_coverage"] * 100, rejection["unknown_rejection_rate"] * 100, "o-", color="#55A868")
    axes[1].set_xlabel("Accepted fraction of known images (%)")
    axes[1].set_ylabel("NLS rejected (%)")
    axes[1].set_title("Unknown (NLS) rejection at matched coverage")
    axes[1].grid(alpha=0.3)
    axes[1].invert_xaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_open_set_scores(probs: np.ndarray, known_mask: np.ndarray, ensemble: dict, out_path: Path) -> None:
    unknown_score = 1.0 - probs.max(axis=1)
    known = unknown_score[known_mask]
    unknown = unknown_score[~known_mask]
    threshold = ensemble["open_set"]["threshold_at_95_known_acceptance"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.linspace(0, 1, 40)
    ax.hist(known, bins=bins, alpha=0.6, label="Known (GLS/NLB)", color="#4C72B0", density=True)
    ax.hist(unknown, bins=bins, alpha=0.6, label="Unknown (NLS)", color="#C44E52", density=True)
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.2,
               label=f"95% known-acceptance threshold = {threshold:.3f}")
    ax.set_xlabel("Unknown score = 1 - max softmax")
    ax.set_ylabel("Density")
    ax.set_title(f"Open-set scores (AUROC = {ensemble['open_set']['auroc_msp']:.3f})")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_per_class(ensemble: dict, out_path: Path) -> None:
    per_class = ensemble["closed_set"]["per_class_restricted"]
    recalls = [per_class[name]["recall"] * 100 for name in KNOWN_NAMES]
    f1s = [per_class[name]["f1-score"] * 100 for name in KNOWN_NAMES]
    x = np.arange(2)
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.bar(x - width / 2, recalls, width, label="Recall", color="#4C72B0")
    ax.bar(x + width / 2, f1s, width, label="F1", color="#55A868")
    ax.set_xticks(x, KNOWN_NAMES, rotation=15)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percent")
    ax.set_title("CD&S external per-class performance (restricted argmax)")
    for i, (recall, f1) in enumerate(zip(recalls, f1s)):
        ax.text(i - width / 2, recall + 1.5, f"{recall:.1f}", ha="center", fontsize=8)
        ax.text(i + width / 2, f1 + 1.5, f"{f1:.1f}", ha="center", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_review_sample(df: pd.DataFrame, n_per_class: int = 5) -> pd.DataFrame:
    parts = []
    for _, group in df.groupby("source_class", sort=True):
        parts.append(group.sample(n=min(n_per_class, len(group)), random_state=SEED))
    sample = pd.concat(parts).reset_index(drop=True)
    sample = sample[["file_id", "relative_path", "class", "source_class", "cds_split"]].copy()
    sample["verified_label"] = ""
    sample["notes"] = ""
    return sample


def make_contact_sheet(df: pd.DataFrame, out_path: Path, n_per_class: int = 4) -> None:
    fig, axes = plt.subplots(3, n_per_class, figsize=(3.0 * n_per_class, 9.2))
    for row, source_class in enumerate(["gls", "nlb", "nls"]):
        group = df[df["source_class"] == source_class].sample(
            n=min(n_per_class, int((df["source_class"] == source_class).sum())), random_state=SEED
        )
        for col in range(n_per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(group):
                continue
            record = group.iloc[col]
            with Image.open(ROOT / record["relative_path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"{record['class']}\n{record['cds_split']}/{record['file_id']}",
                fontsize=8,
            )
    fig.suptitle("CD&S external samples (verify labels before trusting the benchmark)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def write_summary(metrics: dict, out_path: Path) -> None:
    ensemble = metrics["ensemble"]
    closed = ensemble["closed_set"]
    open_set = ensemble["open_set"]
    calibration = ensemble["calibration"]
    aggregate = metrics["aggregate"]

    in_dist_path = RESULTS / "cwls_tta_summary.json"
    in_dist = json.loads(in_dist_path.read_text(encoding="utf-8")) if in_dist_path.exists() else {}

    lines = [
        "# External validation on CD&S (field maize, Purdue)",
        "",
        "> Zero-shot evaluation of the frozen 224 px EfficientNet-B0 + cwls + TTA model.",
        "> No CD&S image was used for training, threshold selection, or model selection.",
        "",
        "## Dataset",
        "",
        f"- Images: {metrics['dataset']['n_images']} raw field images "
        f"({metrics['dataset']['n_known']} known GLS/NLB, {metrics['dataset']['n_unknown']} unknown NLS).",
        f"- CD&S source split: train {metrics['dataset']['by_cds_split'].get('train', 0)} / "
        f"test {metrics['dataset']['by_cds_split'].get('test', 0)}.",
        f"- Checkpoints: {metrics['n_checkpoints']} folds, TTA={metrics['tta']}.",
        f"- Leakage audit: {metrics['leakage']['summary'].get('exact_matches', 'n/a')} exact SHA-256 matches, "
        f"{metrics['leakage']['summary'].get('perceptual_matches', 'n/a')} perceptual matches.",
        f"- Images excluded by leakage audit: {metrics['dataset'].get('n_excluded_leakage_flagged', 0)}.",
        "",
        "## Closed-set (GLS + NLB)",
        "",
        "| Metric | In-distribution 5-fold (pooled) | CD&S external (5-model ensemble) |",
        "|---|---|---|",
    ]
    if in_dist:
        lines.append(
            f"| Accuracy | {in_dist['pooled_accuracy'] * 100:.2f}% | "
            f"{closed['accuracy_full'] * 100:.2f}% [95% CI {closed['accuracy_full_ci95'][0] * 100:.1f}–{closed['accuracy_full_ci95'][1] * 100:.1f}] |"
        )
        lines.append(
            f"| Macro-F1 | {in_dist['pooled_macro_f1'] * 100:.2f}% | "
            f"{closed['macro_f1_full'] * 100:.2f}% [95% CI {closed['macro_f1_full_ci95'][0] * 100:.1f}–{closed['macro_f1_full_ci95'][1] * 100:.1f}] |"
        )
    else:
        lines.append(
            f"| Accuracy | — | {closed['accuracy_full'] * 100:.2f}% [95% CI {closed['accuracy_full_ci95'][0] * 100:.1f}–{closed['accuracy_full_ci95'][1] * 100:.1f}] |"
        )

    lines += [
        "",
        "The **full 4-class argmax** is the deployment-relevant number: the model may predict "
        "`common_rust` or `healthy`, which are absent from CD&S and therefore wrong. The "
        "**restricted 2-class argmax** is an upper bound that assumes the system already knows "
        "only GLS/NLB are possible.",
        "",
        f"- Full 4-class accuracy: **{closed['accuracy_full'] * 100:.2f}%** "
        f"(macro-F1 {closed['macro_f1_full'] * 100:.2f}%).",
        f"- Restricted 2-class accuracy: **{closed['accuracy_restricted'] * 100:.2f}%** "
        f"(macro-F1 {closed['macro_f1_restricted'] * 100:.2f}%).",
        "",
        "| Class | Recall | F1 | Support |",
        "|---|---|---|---|",
    ]
    for name in KNOWN_NAMES:
        item = closed["per_class_restricted"][name]
        lines.append(
            f"| {name} | {item['recall'] * 100:.1f}% | {item['f1-score'] * 100:.1f}% | {int(item['support'])} |"
        )

    lines += [
        "",
        "## Open-set (NLS as unknown)",
        "",
        f"- AUROC (unknown score = 1 − max softmax): **{open_set['auroc_msp']:.3f}** "
        f"[95% CI {open_set['auroc_msp_ci95'][0]:.3f}–{open_set['auroc_msp_ci95'][1]:.3f}].",
        f"- AUPR: {open_set['aupr_msp']:.3f}.",
        f"- **Unknown recall when 95% of known images are accepted: "
        f"{open_set['unknown_recall_at_95_known_acceptance'] * 100:.1f}%** (deployment-relevant).",
        f"- Known acceptance when 95% of unknown images are rejected: "
        f"{open_set['known_acceptance_at_95_unknown_recall'] * 100:.1f}%.",
        f"- NLS predicted as a known CD&S class (GLS or NLB): **{open_set['unknown_as_known_rate'] * 100:.1f}%**.",
        f"- NLS predicted specifically as NLB: {open_set['unknown_as_nlb_rate'] * 100:.1f}%; as GLS: {open_set['unknown_as_gls_rate'] * 100:.1f}%.",
        "",
        "NLS is an unseen class that is visually similar to NLB. A high NLS→NLB rate is the "
        "expected failure mode; AUROC and risk-coverage quantify whether confidence can still "
        "separate the two.",
        "",
        "## Calibration",
        "",
        f"- ECE ({N_BINS} bins): **{calibration['ece'] * 100:.1f}%**; MCE {calibration['mce'] * 100:.1f}%.",
        f"- Brier score: {calibration['brier']:.4f}; NLL: {calibration['nll']:.4f}.",
        f"- Cross-validated temperature scaling: mean T = {calibration['temperature_cv']['temperature_mean']:.2f}, "
        f"post-temperature ECE = {calibration['temperature_cv']['ece_mean'] * 100:.1f}% "
        f"± {calibration['temperature_cv']['ece_std'] * 100:.1f} pp.",
        "",
        "> The temperature is fitted on CD&S known images with 5-fold cross-validation, so the "
        "post-temperature ECE is a **target-domain** calibration estimate, not a source-only result.",
        "",
        "## Fold variability",
        "",
        "| Metric | Mean ± SD across 5 fold models |",
        "|---|---|",
        f"| Accuracy (4-class) | {aggregate['accuracy_full']['mean'] * 100:.2f}% ± {aggregate['accuracy_full']['std'] * 100:.2f} pp |",
        f"| Accuracy (restricted) | {aggregate['accuracy_restricted']['mean'] * 100:.2f}% ± {aggregate['accuracy_restricted']['std'] * 100:.2f} pp |",
        f"| Macro-F1 (restricted) | {aggregate['macro_f1_restricted']['mean'] * 100:.2f}% ± {aggregate['macro_f1_restricted']['std'] * 100:.2f} pp |",
        f"| AUROC (open-set) | {aggregate['auroc_msp']['mean']:.3f} ± {aggregate['auroc_msp']['std']:.3f} |",
        f"| ECE | {aggregate['ece']['mean'] * 100:.1f}% ± {aggregate['ece']['std'] * 100:.1f} pp |",
        "",
        "## Files",
        "",
        "- `external_cds_metrics.json` — full metrics and bins.",
        "- `external_cds_per_fold.csv` — per-checkpoint metrics.",
        "- `external_cds_predictions.csv` — per-image ensemble probabilities.",
        "- `external_cds_risk_coverage.csv` — risk-coverage curve for known classes.",
        "- `external_cds_rejection_curve.csv` — NLS rejection at matched known coverage.",
        "- `external_cds_review_sample.csv` — 5 images per class for manual label verification.",
        "- `external_cds_interpretation.md` — literature comparison and preprocessing checks.",
        "- `docs/figures/external_cds_*.png` — confusion, reliability, risk-coverage, scores, samples.",
        "",
        "## Caveats",
        "",
        "- CD&S contains only GLS, NLB, and NLS; it has no `common_rust` or `healthy` images.",
        "- The external set is from one US site (Purdue ACRE, July 2020), not from South Asia.",
        "- The labels are the dataset authors' field labels; the 15-image review sheet is a spot check, not a full re-annotation.",
        "- The five fold models share the same training data distribution; their errors are correlated.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(EXTERNAL_MANIFEST))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--run-template", default="efficientnet_b0_fold{fold}_cwls",
                        help="Run directory template; {fold} is replaced")
    parser.add_argument("--no-tta", action="store_true", help="Disable the four-view TTA (not the final model)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-prefix", default="external_cds")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument(
        "--exclude-flagged",
        action="store_true",
        help="Drop images flagged by the leakage audit before evaluation",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    if not manifest_path.exists():
        raise SystemExit(f"External manifest not found: {manifest_path}\nRun: python src/build_external_manifest.py")

    df = pd.read_csv(manifest_path)
    df["known"] = df["known"].astype(bool)

    leakage_path = manifest_path.parent / "leakage_report.json"
    leakage = json.loads(leakage_path.read_text(encoding="utf-8")) if leakage_path.exists() else {"summary": {}}

    excluded_ids: set[str] = set()
    if args.exclude_flagged:
        matches = leakage.get("exact_sha256_matches", []) + leakage.get("perceptual_matches", [])
        excluded_ids = {str(m["external_file_id"]) for m in matches}
        if excluded_ids:
            before = len(df)
            df = df[~df["file_id"].astype(str).isin(excluded_ids)].reset_index(drop=True)
            print(f"Excluded {before - len(df)} leakage-flagged images")

    y_true = df["class_idx"].to_numpy()
    known_mask = df["known"].to_numpy()
    cds_split = df["cds_split"].astype(str).to_numpy()

    print(f"External set: {len(df)} images | {int(known_mask.sum())} known | {int((~known_mask).sum())} unknown")
    print(df.groupby(["cds_split", "source_class"]).size().to_string())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | TTA: {not args.no_tta}")

    per_fold = []
    probs_by_fold = []
    for fold in range(args.folds):
        run_dir = ROOT / "experiments" / "runs" / args.run_template.format(fold=fold)
        model, cfg, imagenet_norm = load_fold_model(run_dir, device)
        ds = ExternalDataset(df, int(cfg["img_size"]), imagenet_norm)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        print(f"\nFold {fold}: {run_dir.name} | img_size={cfg['img_size']} | imagenet_norm={imagenet_norm}")
        probs = predict_probs(model, loader, device, tta=not args.no_tta, use_amp=use_amp)
        probs_by_fold.append(probs)

        closed = closed_set_metrics(probs, y_true, known_mask, cds_split)
        open_set = open_set_metrics(probs, y_true, known_mask)
        calibration = calibration_metrics(probs, y_true, known_mask)
        per_fold.append({"fold": fold, "run": run_dir.name, "closed_set": closed, "open_set": open_set, "calibration": calibration})
        print(
            f"  closed full={closed['accuracy_full']:.4f} | restricted={closed['accuracy_restricted']:.4f} | "
            f"AUROC={open_set['auroc_msp']:.4f} | ECE={calibration['ece']:.4f}"
        )

        PROBS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            PROBS_DIR / f"probs_fold{fold}.npz",
            probs=probs,
            file_id=df["file_id"].astype(str).to_numpy(),
            class_idx=y_true,
            known=known_mask,
            cds_split=cds_split,
            class_order=np.array(NAMES),
            tta=np.array(not args.no_tta),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ensemble_probs = np.mean(np.stack(probs_by_fold), axis=0)
    ensemble = {
        "closed_set": closed_set_metrics(ensemble_probs, y_true, known_mask, cds_split),
        "open_set": open_set_metrics(ensemble_probs, y_true, known_mask),
        "calibration": calibration_metrics(ensemble_probs, y_true, known_mask),
    }
    aggregate_metrics = aggregate(per_fold)

    metrics = {
        "dataset": {
            "name": "CD&S (Corn Disease and Severity)",
            "manifest": str(manifest_path.relative_to(ROOT)),
            "n_images": int(len(df)),
            "n_excluded_leakage_flagged": int(len(excluded_ids)),
            "n_known": int(known_mask.sum()),
            "n_unknown": int((~known_mask).sum()),
            "class_counts": {str(k): int(v) for k, v in df["class"].value_counts().to_dict().items()},
            "by_cds_split": {str(k): int(v) for k, v in df["cds_split"].value_counts().to_dict().items()},
            "known_classes": KNOWN_NAMES,
            "unknown_class": "northern_leaf_spot",
            "class_order": NAMES,
        },
        "n_checkpoints": args.folds,
        "tta": not args.no_tta,
        "seed": SEED,
        "leakage": leakage,
        "per_fold": per_fold,
        "ensemble": ensemble,
        "aggregate": aggregate_metrics,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix
    metrics_path = RESULTS / f"{prefix}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    per_fold_rows = []
    for row in per_fold:
        per_fold_rows.append(
            {
                "fold": row["fold"],
                "run": row["run"],
                "accuracy_full": row["closed_set"]["accuracy_full"],
                "accuracy_restricted": row["closed_set"]["accuracy_restricted"],
                "macro_f1_full": row["closed_set"]["macro_f1_full"],
                "macro_f1_restricted": row["closed_set"]["macro_f1_restricted"],
                "auroc_msp": row["open_set"]["auroc_msp"],
                "aupr_msp": row["open_set"]["aupr_msp"],
                "unknown_recall_at_95_known_acceptance": row["open_set"]["unknown_recall_at_95_known_acceptance"],
                "tnr_at_95tpr": row["open_set"]["tnr_at_95tpr"],
                "ece": row["calibration"]["ece"],
                "brier": row["calibration"]["brier"],
            }
        )
    pd.DataFrame(per_fold_rows).to_csv(RESULTS / f"{prefix}_per_fold.csv", index=False)

    pred = ensemble_probs.argmax(axis=1)
    pred_df = df[
        ["file_id", "relative_path", "class", "class_idx", "known", "source_class", "cds_split"]
    ].copy()
    for i, name in enumerate(NAMES):
        pred_df[f"p_{name}"] = ensemble_probs[:, i]
    pred_df["pred_idx"] = pred
    pred_df["pred_class"] = [NAMES[i] for i in pred]
    pred_df["confidence"] = ensemble_probs.max(axis=1)
    pred_df["unknown_score"] = 1.0 - pred_df["confidence"]
    pred_df.to_csv(RESULTS / f"{prefix}_predictions.csv", index=False)

    pd.DataFrame(ensemble["open_set"]["risk_coverage_known"]).to_csv(
        RESULTS / f"{prefix}_risk_coverage.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "coverage": row["known_coverage"],
                "unknown_rejection_rate": row["unknown_rejection_rate"],
                "threshold_unknown_score": row["threshold_unknown_score"],
            }
            for row in ensemble["open_set"]["rejection_curve"]
        ]
    ).to_csv(RESULTS / f"{prefix}_rejection_curve.csv", index=False)
    pd.DataFrame(ensemble["calibration"]["bins"]).to_csv(
        RESULTS / f"{prefix}_calibration_bins.csv", index=False
    )

    review = make_review_sample(df, n_per_class=5)
    review.to_csv(RESULTS / f"{prefix}_review_sample.csv", index=False)

    if not args.no_figures:
        plot_confusion(ensemble, FIGURES / f"{prefix}_confusion_matrix.png")
        plot_reliability(ensemble["calibration"], FIGURES / f"{prefix}_reliability.png")
        plot_risk_coverage(ensemble, FIGURES / f"{prefix}_risk_coverage.png")
        plot_open_set_scores(ensemble_probs, known_mask, ensemble, FIGURES / f"{prefix}_open_set_scores.png")
        plot_per_class(ensemble, FIGURES / f"{prefix}_per_class.png")
        make_contact_sheet(df, FIGURES / f"{prefix}_samples.png")

    write_summary(metrics, RESULTS / f"{prefix}_summary.md")

    print("\n=== CD&S external validation (ensemble) ===")
    print(f"Closed-set full 4-class accuracy : {ensemble['closed_set']['accuracy_full']:.4f}")
    print(f"Closed-set restricted accuracy   : {ensemble['closed_set']['accuracy_restricted']:.4f}")
    print(f"Closed-set restricted macro-F1   : {ensemble['closed_set']['macro_f1_restricted']:.4f}")
    print(f"Open-set AUROC (NLS unknown)     : {ensemble['open_set']['auroc_msp']:.4f}")
    print(f"Unknown recall @ 95% known accept: {ensemble['open_set']['unknown_recall_at_95_known_acceptance']:.4f}")
    print(f"ECE (15 bins)                    : {ensemble['calibration']['ece']:.4f}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {RESULTS / (prefix + '_summary.md')}")


if __name__ == "__main__":
    main()
