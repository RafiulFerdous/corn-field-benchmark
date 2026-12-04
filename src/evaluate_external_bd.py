"""Zero-shot cross-country field evaluation on the Bangladesh BD-SC set.

The frozen 224 px EfficientNet-B0 (class weights + label smoothing + 4-view TTA)
is applied to every BD-SC image. No BD-SC image is used for training, threshold
selection, or model selection.

Known classes for this field set: gray leaf spot (0), common rust (1), healthy
(2). NLB (3) does not occur in BD-SC. Unknown classes: bacterial leaf streak and
maize chlorotic mottle virus.

Two closed-set views are reported:
* full 4-class argmax  - deployment-style, may predict NLB, rust, or healthy;
* restricted 3-class   - upper bound if only GLS/rust/healthy are possible.

Two open-set scores are reported:
* msp_all     - 1 - max softmax over all four model classes (CD&S-compatible);
* msp_known3  - 1 - max softmax over the three known classes.

The primary operating point is 95% known acceptance, matching the CD&S and
adaptation analyses. All metrics are reported for the five-model ensemble and
for each fold checkpoint separately.

Usage:
    python src/evaluate_external_bd.py --folds 5
    python src/evaluate_external_bd.py --folds 1 --no-tta --no-figures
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
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluate_external import (
    FIGURES,
    NAMES,
    RESULTS,
    ROOT,
    ExternalDataset,
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    load_fold_model,
    predict_probs,
    cross_validated_temperature,
)

MANIFEST = ROOT / "data" / "external" / "bd_sc" / "manifest.csv"
PROBS_DIR = ROOT / "experiments" / "external" / "bd_sc"
KNOWN_COLS = [0, 1, 2]
KNOWN_NAMES = ["gray_leaf_spot", "common_rust", "healthy"]
UNKNOWN_CLASSES = ["bacterial_leaf_streak", "maize_chlorotic_mottle_virus"]
N_BOOT = 1000
SEED = 42


def bootstrap_ci_metric(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int], metric: str) -> list[float]:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        if metric == "accuracy":
            values.append(float(accuracy_score(y_true[idx], y_pred[idx])))
        else:
            values.append(float(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0)))
    if not values:
        return [float("nan"), float("nan")]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def bootstrap_ci_auc(y_unknown: np.ndarray, scores: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y_unknown), len(y_unknown))
        if len(np.unique(y_unknown[idx])) < 2:
            continue
        values.append(float(roc_auc_score(y_unknown[idx], scores[idx])))
    if not values:
        return [float("nan"), float("nan")]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def calibration_metrics(probs: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray) -> dict:
    """Same metrics as the CD&S script, but robust to tiny smoke-test sets.

    The 5-fold temperature cross-validation needs at least five images of every
    class. On a two-image-per-class smoke test it would raise, so we fall back to
    an explicitly labelled in-sample fit instead of silently skipping calibration.
    """
    p = probs[known_mask]
    y = y_true[known_mask]
    calibration = expected_calibration_error(p, y)
    onehot = np.zeros((len(y), 4), dtype=np.float64)
    onehot[np.arange(len(y)), y] = 1.0
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    nll = float(log_loss(y, p, labels=list(range(4))))

    counts = np.bincount(y, minlength=4)
    min_count = int(counts[counts > 0].min())
    if min_count >= 5:
        temperature = cross_validated_temperature(p, y)
        temperature["mode"] = "cross_validated"
    else:
        t = fit_temperature(p, y)
        scaled = apply_temperature(p, t)
        temperature = {
            "temperature_mean": t,
            "temperature_std": 0.0,
            "ece_mean": expected_calibration_error(scaled, y)["ece"],
            "ece_std": 0.0,
            "folds": [],
            "mode": "in_sample_fallback_small_n",
            "note": "Fewer than five images in some class; T fitted and scored on the same known images (optimistic).",
        }
    return {
        "ece": calibration["ece"],
        "mce": calibration["mce"],
        "brier": brier,
        "nll": nll,
        "bins": calibration["bins"],
        "temperature_cv": temperature,
    }


def closed_set_metrics(probs: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray, source_class: np.ndarray) -> dict:
    p = probs[known_mask]
    y = y_true[known_mask]
    sources = source_class[known_mask]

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

    cm_full = np.zeros((len(KNOWN_COLS), 4), dtype=int)
    for i, cls in enumerate(KNOWN_COLS):
        row = y == cls
        for pred_cls in range(4):
            cm_full[i, pred_cls] = int(((pred_full == pred_cls) & row).sum())
    cm_restricted = confusion_matrix(y, pred_restricted, labels=KNOWN_COLS)

    by_class = {}
    for cls in KNOWN_COLS:
        mask = y == cls
        by_class[KNOWN_NAMES[KNOWN_COLS.index(cls)]] = {
            "n": int(mask.sum()),
            "accuracy_full": float(accuracy_score(y[mask], pred_full[mask])),
            "accuracy_restricted": float(accuracy_score(y[mask], pred_restricted[mask])),
        }

    by_source = {}
    for source in sorted(set(sources.tolist())):
        mask = sources == source
        by_source[str(source)] = {
            "n": int(mask.sum()),
            "accuracy_full": float(accuracy_score(y[mask], pred_full[mask])),
            "accuracy_restricted": float(accuracy_score(y[mask], pred_restricted[mask])),
        }

    return {
        "n": int(len(y)),
        "accuracy_full": accuracy_full,
        "accuracy_full_ci95": bootstrap_ci_metric(y, pred_full, KNOWN_COLS, "accuracy"),
        "macro_f1_full": macro_f1_full,
        "macro_f1_full_ci95": bootstrap_ci_metric(y, pred_full, KNOWN_COLS, "macro_f1"),
        "accuracy_restricted": accuracy_restricted,
        "accuracy_restricted_ci95": bootstrap_ci_metric(y, pred_restricted, KNOWN_COLS, "accuracy"),
        "macro_f1_restricted": macro_f1_restricted,
        "macro_f1_restricted_ci95": bootstrap_ci_metric(y, pred_restricted, KNOWN_COLS, "macro_f1"),
        "per_class_restricted": report,
        "confusion_full_3x4": cm_full.tolist(),
        "confusion_restricted_3x3": cm_restricted.tolist(),
        "pred_distribution_full": {NAMES[i]: int((pred_full == i).sum()) for i in range(4)},
        "by_known_class": by_class,
        "by_source_class": by_source,
    }


def open_set_metrics(probs: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray, source_class: np.ndarray) -> dict:
    y_unknown = (~known_mask).astype(int)
    max_all = probs.max(axis=1)
    max_known = probs[:, KNOWN_COLS].max(axis=1)
    scores = {
        "msp_all": 1.0 - max_all,
        "msp_known3": 1.0 - max_known,
    }

    result: dict = {"n_known": int(known_mask.sum()), "n_unknown": int((~known_mask).sum())}
    source_unknown = source_class[~known_mask]

    for key, score in scores.items():
        auroc = float(roc_auc_score(y_unknown, score))
        aupr = float(average_precision_score(y_unknown, score))
        fpr, tpr, thresholds = roc_curve(y_unknown, score)

        # Deployment point: accept 95% of known images.
        idx95 = int(np.searchsorted(fpr, 0.05))
        idx95 = min(idx95, len(thresholds) - 1)
        threshold95 = float(thresholds[idx95])
        known_acceptance = float(1.0 - fpr[idx95])
        unknown_recall = float(tpr[idx95])

        # Opposite point: reject 95% of unknown images.
        idx_u95 = int(np.searchsorted(tpr, 0.95))
        idx_u95 = min(idx_u95, len(thresholds) - 1)
        known_accept_at_u95 = float(1.0 - fpr[idx_u95])

        known_scores = score[known_mask]
        unknown_scores = score[~known_mask]
        per_unknown = {}
        for cls in sorted(set(source_unknown.tolist())):
            m = source_unknown == cls
            per_unknown[str(cls)] = float(np.mean(unknown_scores[m] > threshold95))

        result[key] = {
            "auroc": auroc,
            "auroc_ci95": bootstrap_ci_auc(y_unknown, score),
            "aupr": aupr,
            "known_acceptance_at_95_unknown": known_accept_at_u95,
            "threshold_at_95_known_acceptance": threshold95,
            "unknown_recall_at_95_known_acceptance": unknown_recall,
            "known_p_unknown_mean": float(np.mean(known_scores)),
            "unknown_p_unknown_mean": float(np.mean(unknown_scores)),
            "unknown_rejection_by_class_at_95": per_unknown,
        }

    threshold = result["msp_all"]["threshold_at_95_known_acceptance"]
    pred = probs.argmax(axis=1)
    unknown_pred = pred[~known_mask]
    result["unknown_prediction_distribution"] = {NAMES[i]: int((unknown_pred == i).sum()) for i in range(4)}
    result["unknown_as_known"] = float(np.mean(np.isin(unknown_pred, KNOWN_COLS)))
    result["unknown_as_nlb"] = float(np.mean(unknown_pred == 3))
    result["known_predicted_unknown_at_threshold"] = float(np.mean(scores["msp_all"][known_mask] > threshold))

    # Risk-coverage on the known set.
    known_scores = scores["msp_all"][known_mask]
    known_pred = pred[known_mask]
    known_correct = known_pred == y_true[known_mask]
    order = np.argsort(-max_all[known_mask])
    risk = []
    for coverage in [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50]:
        k = max(1, int(math.ceil(coverage * len(known_scores))))
        selected = order[:k]
        risk.append(
            {
                "coverage": coverage,
                "known_selective_accuracy": float(known_correct[selected].mean()),
                "n_known": k,
                "unknown_rejection_at_known_score": float(
                    np.mean(scores["msp_all"][~known_mask] > float(np.quantile(known_scores, coverage)))
                ),
            }
        )
    result["risk_coverage_known"] = risk
    return result


def plot_confusions(closed: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    cm_full = np.array(closed["confusion_full_3x4"])
    im = axes[0].imshow(cm_full, cmap="Blues")
    axes[0].set_xticks(range(4), [n.replace("_", "\n") for n in NAMES], fontsize=7)
    axes[0].set_yticks(range(3), [n.replace("_", "\n") for n in KNOWN_NAMES], fontsize=7)
    axes[0].set_title("Full 4-class argmax")
    for i in range(cm_full.shape[0]):
        for j in range(cm_full.shape[1]):
            axes[0].text(j, i, str(cm_full[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    cm = np.array(closed["confusion_restricted_3x3"])
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks(range(3), [n.replace("_", "\n") for n in KNOWN_NAMES], fontsize=7)
    axes[1].set_yticks(range(3), [n.replace("_", "\n") for n in KNOWN_NAMES], fontsize=7)
    axes[1].set_title("Restricted 3-class argmax")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_reliability(calibration: dict, out_path: Path) -> None:
    rows = [r for r in calibration["bins"] if r["count"] > 0]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.plot(
        [r["avg_confidence"] for r in rows],
        [r["accuracy"] for r in rows],
        marker="o",
        linewidth=1.5,
    )
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"BD-SC known reliability (ECE={calibration['ece']*100:.1f}%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_open_set(probs: np.ndarray, known_mask: np.ndarray, out_path: Path) -> None:
    score = 1.0 - probs.max(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for label, mask, name, color in [
        (0, known_mask, "Known (GLS/rust/healthy)", "#2b6cb0"),
        (1, ~known_mask, "Unknown (BLS/MCMV)", "#c53030"),
    ]:
        axes[0].hist(score[mask], bins=40, alpha=0.55, density=True, label=name, color=color)
    axes[0].set_xlabel("1 - max softmax")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Unknown-score distributions")
    axes[0].legend(fontsize=7)

    y_unknown = (~known_mask).astype(int)
    fpr, tpr, _ = roc_curve(y_unknown, score)
    axes[1].plot(fpr, tpr, color="#c53030", linewidth=1.6)
    axes[1].plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    axes[1].set_xlabel("Known false-positive rate")
    axes[1].set_ylabel("Unknown recall")
    axes[1].set_title(f"Open-set ROC (AUROC={roc_auc_score(y_unknown, score):.3f})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_risk(risk: dict, out_path: Path) -> None:
    rows = risk
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.plot([r["coverage"] for r in rows], [r["known_selective_accuracy"] for r in rows], marker="o")
    ax.set_xlabel("Known coverage")
    ax.set_ylabel("Selective accuracy")
    ax.set_title("BD-SC known risk-coverage")
    ax.set_ylim(0, 1)
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_contact_sheet(df: pd.DataFrame, out_path: Path, n_per_class: int = 3) -> None:
    from PIL import Image

    classes = df["class"].unique()
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(3 * n_per_class, 3 * len(classes)))
    if len(classes) == 1:
        axes = np.array([axes])
    for row, cls in enumerate(classes):
        sample = df[df["class"] == cls].head(n_per_class)
        for col in range(n_per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(sample):
                with Image.open(ROOT / sample.iloc[col]["relative_path"]) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(cls.replace("_", " "), fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_summary(metrics: dict, out_path: Path) -> None:
    ens = metrics["ensemble"]
    closed = ens["closed_set"]
    open_set = ens["open_set"]
    cal = ens["calibration"]
    src = metrics["dataset"]

    manifest = pd.read_csv(ROOT / src["manifest"])
    small = manifest[manifest["width"] < 500]
    small_by_class = {str(k): int(v) for k, v in small["source_class"].value_counts().items()}

    leak = metrics.get("leakage", {})
    within_pairs = leak.get("within_bd_duplicates", {}).get("pairs", [])
    classes = manifest.set_index("file_id")["source_class"].to_dict()
    cross_class_pairs = [
        p for p in within_pairs if classes.get(p["a"]) != classes.get(p["b"])
    ]

    robust_path = RESULTS / f"{src['metrics_prefix']}_robustness.json"
    robust = json.loads(robust_path.read_text(encoding="utf-8")) if robust_path.exists() else None
    probe_path = RESULTS / "external_bd_sc_resolution_probe.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.exists() else None
    ctrl_path = RESULTS / "external_cds_cache1024_control.json"
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8")) if ctrl_path.exists() else None

    lines = [
        "# Cross-country field test: BD-SC (Bangladesh)",
        "",
        "> Zero-shot evaluation of the frozen 224 px EfficientNet-B0 + cwls + TTA",
        "> model. No BD-SC image was used for training, threshold selection, or",
        "> model selection. This is an additional field test; the CD&S headline",
        "> (50.98% full / 56.86% restricted) is unchanged.",
        "",
        "## Dataset",
        "",
        f"- Images: {src['n_images']} original field images from Gurudaspur, Natore, Bangladesh.",
        f"- Known: GLS {src['class_counts'].get('gray_leaf_spot', 0)}, "
        f"common rust {src['class_counts'].get('common_rust', 0)}, "
        f"healthy {src['class_counts'].get('healthy', 0)}.",
        f"- Unknown: bacterial leaf streak {src['class_counts'].get('bacterial_leaf_streak', 0)}, "
        f"MCMV {src['class_counts'].get('maize_chlorotic_mottle_virus', 0)}.",
        f"- Images excluded by leakage audit: {src['n_excluded_leakage_flagged']}.",
        "- NLB is absent from this field set, so an NLB prediction is an error in",
        "  closed-set evaluation even though NLB exists in the model.",
        "",
        "## Archive data-quality audit",
        "",
        f"- Files at exactly 200x200 px: **{len(small)} of {src['n_images']}** "
        f"({', '.join(f'{k} {v}' for k, v in sorted(small_by_class.items()))}).",
        "- The dataset description calls all 2,943 files high-resolution field",
        "  images and says 7,500 augmented images exist separately. The public",
        "  archive contains **no augmented files** but does contain these 200x200",
        "  PNGs, so the archive does not match its own description.",
        f"- Within-set pHash near-duplicate pairs (Hamming <= 10): **{len(within_pairs)}**, "
        f"of which **{len(cross_class_pairs)}** pair different classes.",
        f"- Images excluded because they matched a training image: {src['n_excluded_leakage_flagged']}.",
        "",
    ]
    if probe:
        large = probe.get("bd_large_healthy", {})
        cds = probe.get("cds_known", {})
        small_h = probe.get("bd_small_healthy", {})
        lines += [
            "Resolution probe (post-hoc):",
            "",
            f"- CD&S known images downscaled to 200 px: restricted {cds['cache200_restr']*100:.1f}% "
            f"vs {cds['orig_restr']*100:.1f}% at full resolution.",
            f"- Large BD healthy photos downscaled to 200 px: restricted "
            f"{large['cache200_restr']*100:.1f}% vs {large['orig_restr']*100:.1f}%.",
            f"- Native 200 px BD healthy files, even upscaled 4x: restricted "
            f"{small_h['upscaled800_restr']*100:.1f}%. Resolution is therefore not the",
            "  cause; those files have different content/capture style.",
            "",
        ]
    if ctrl:
        lines += [
            "Preprocessing control (post-hoc): replaying the CD&S headline through",
            f"the same 1024 px cache gives {ctrl['accuracy_full']*100:.2f}% full / "
            f"{ctrl['accuracy_restricted']*100:.2f}% restricted versus "
            f"{ctrl['published_full']*100:.2f}% / {ctrl['published_restricted']*100:.2f}% "
            f"on originals (delta {ctrl['delta_full_pp']:+.2f} / {ctrl['delta_restricted_pp']:+.2f} pp).",
            "",
        ]
    if robust:
        lines += [
            "## Post-hoc robustness views",
            "",
            "> The pre-specified result is the full set. These views exist only",
            "> because of the archive inconsistency above and must not replace it.",
            "",
            "| View | n | Acc full | Acc restricted | Macro-F1 | AUROC | Unknown rej. @95% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]

        def pct(x, digits=1):
            return "n/a" if x is None else f"{x*100:.{digits}f}%"

        def num(x, digits=3):
            return "n/a" if x is None else f"{x:.{digits}f}"

        for name, m in robust["views"].items():
            lines.append(
                f"| {name} | {m['n']} | {pct(m['accuracy_full'], 2)} | "
                f"{pct(m['accuracy_restricted'], 2)} | {pct(m['macro_f1_restricted'], 2)} | "
                f"{num(m['auroc_msp_all'])} | {pct(m['unknown_recall_at_95_known'])} |"
            )
        lines += [
            "",
            "See `external_bd_sc_robustness.md` for per-class recall and",
            "duplicate-cluster-weighted metrics.",
            "",
        ]

    lines += [
        "## Closed-set (known images only)",
        "",
        "| View | Accuracy | 95% CI | Macro-F1 |",
        "|---|---:|---|---:|",
        f"| Full 4-class argmax (deployment) | {closed['accuracy_full']*100:.2f}% | "
        f"{closed['accuracy_full_ci95'][0]*100:.1f}-{closed['accuracy_full_ci95'][1]*100:.1f}% | "
        f"{closed['macro_f1_full']*100:.2f}% |",
        f"| Restricted 3-class argmax (upper bound) | {closed['accuracy_restricted']*100:.2f}% | "
        f"{closed['accuracy_restricted_ci95'][0]*100:.1f}-{closed['accuracy_restricted_ci95'][1]*100:.1f}% | "
        f"{closed['macro_f1_restricted']*100:.2f}% |",
        "",
        "| Known class | Recall (restricted) | F1 (restricted) | Support |",
        "|---|---:|---:|---:|",
    ]
    for name in KNOWN_NAMES:
        row = closed["per_class_restricted"][name]
        lines.append(f"| {name} | {row['recall']*100:.1f}% | {row['f1-score']*100:.1f}% | {int(row['support'])} |")

    lines += [
        "",
        "## Open-set (BLS + MCMV as unknown)",
        "",
        "| Score | AUROC | AUPR | BLS+MCMV rejected @95% known | Known accepted @95% unknown |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in [("msp_all", "MSP over all 4 classes"), ("msp_known3", "MSP over 3 known classes")]:
        row = open_set[key]
        lines.append(
            f"| {label} | {row['auroc']:.3f} | {row['aupr']:.3f} | "
            f"{row['unknown_recall_at_95_known_acceptance']*100:.1f}% | "
            f"{row['known_acceptance_at_95_unknown']*100:.1f}% |"
        )
    lines += [
        "",
        "Per-unknown-class rejection at the 95% known-acceptance point (MSP all):",
        "",
        "| Unknown class | Rejection |",
        "|---|---:|",
    ]
    for cls, value in open_set["msp_all"]["unknown_rejection_by_class_at_95"].items():
        lines.append(f"| {cls} | {value*100:.1f}% |")

    lines += [
        "",
        "## Calibration (known images)",
        "",
        f"- ECE (15 bins): {cal['ece']*100:.1f}%; MCE {cal['mce']*100:.1f}%.",
        f"- Brier: {cal['brier']:.4f}; NLL: {cal['nll']:.4f}.",
        f"- Cross-validated temperature: T = {cal['temperature_cv']['temperature_mean']:.2f}; "
        f"post-T ECE = {cal['temperature_cv']['ece_mean']*100:.1f}% "
        f"± {cal['temperature_cv']['ece_std']*100:.1f} pp.",
        f"- Predictions of known images: {closed['pred_distribution_full']}.",
        "",
        "## Fold variability",
        "",
        "| Metric | Mean ± SD across 5 fold checkpoints |",
        "|---|---|",
    ]
    agg = metrics["aggregate"]
    for label, key in [
        ("Accuracy (full 4-class)", "accuracy_full"),
        ("Accuracy (restricted 3-class)", "accuracy_restricted"),
        ("Macro-F1 (restricted)", "macro_f1_restricted"),
        ("AUROC (MSP all)", "auroc_msp_all"),
        ("ECE", "ece"),
    ]:
        row = agg[key]
        lines.append(f"| {label} | {row['mean']*100:.2f}% ± {row['std']*100:.2f} pp |")

    lines += [
        "",
        "## Caveats",
        "",
        "- This is a post-hoc, cross-country field test, not the pre-registered",
        "  headline. The CD&S zero-shot result remains the primary external number.",
        "- The Mendeley contributor is MD Hasan Ahmad, the same lead name as CD&S.",
        "  It is a different country, site, season and disease set, but not a fully",
        "  independent third-party collection.",
        "- Labels are the dataset authors' field labels; no re-annotation was done.",
        "- The five fold checkpoints share training data, so fold SD is not an",
        "  independent confidence interval.",
        "- BLS and MCMV are genuinely unseen classes, but they are still field",
        "  images from one site; this is not a test of arbitrary novel diseases.",
        "- Aggregate accuracy is composition-sensitive: the BD-SC known set is",
        "  56% GLS and contains no NLB, while the CD&S known set is ~49% NLB with",
        "  NLB recall near 100%. Compare per-class recall, not just the headline.",
        "- The 1,311 files at 200x200 px are retained in the pre-specified full-set",
        "  result; the high-resolution-only view is post-hoc and is reported only",
        "  as a data-quality sensitivity check.",
        "",
        "## Files",
        "",
        f"- `{src['metrics_prefix']}_metrics.json` - full metrics.",
        f"- `{src['metrics_prefix']}_per_fold.csv` - per-checkpoint metrics.",
        f"- `{src['metrics_prefix']}_predictions.csv` - per-image ensemble probabilities.",
        f"- `{src['metrics_prefix']}_risk_coverage.csv` and `_rejection_curve.csv`.",
        f"- `docs/figures/{src['metrics_prefix']}_*.png`.",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--run-template", default="efficientnet_b0_fold{fold}_cwls")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-prefix", default="external_bd_sc")
    parser.add_argument("--keep-flagged", action="store_true", help="Do not drop leakage-flagged images")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Regenerate the summary from an existing metrics JSON (no model inference)",
    )
    args = parser.parse_args()

    if args.summary_only:
        metrics_path = RESULTS / f"{args.out_prefix}_metrics.json"
        if not metrics_path.exists():
            raise SystemExit(f"Missing metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        write_summary(metrics, RESULTS / f"{args.out_prefix}_summary.md")
        print(f"Rewrote {RESULTS / (args.out_prefix + '_summary.md')}")
        return

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}\nRun: python src/download_external_bd.py")

    df = pd.read_csv(manifest_path)
    df["known"] = df["known"].astype(bool)
    leakage_path = manifest_path.parent / "leakage_report.json"
    leakage = json.loads(leakage_path.read_text(encoding="utf-8")) if leakage_path.exists() else {"summary": {}}

    excluded_ids: set[str] = set()
    if not args.keep_flagged and leakage:
        for ref in leakage.get("references", {}).values():
            for match in ref.get("exact_sha256_matches", []) + ref.get("perceptual_matches", []):
                excluded_ids.add(str(match.get("bd_file_id")))
        excluded_ids.discard("None")
        if excluded_ids:
            before = len(df)
            df = df[~df["file_id"].astype(str).isin(excluded_ids)].reset_index(drop=True)
            print(f"Excluded {before - len(df)} leakage-flagged images")

    y_true = df["class_idx"].to_numpy()
    known_mask = df["known"].to_numpy()
    source_class = df["source_class"].astype(str).to_numpy()

    print(f"BD-SC: {len(df)} images | {int(known_mask.sum())} known | {int((~known_mask).sum())} unknown")
    print(df.groupby(["source_class", "class"]).size().to_string())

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

        closed = closed_set_metrics(probs, y_true, known_mask, source_class)
        open_set = open_set_metrics(probs, y_true, known_mask, source_class)
        calibration = calibration_metrics(probs, y_true.astype(int), known_mask)
        per_fold.append({"fold": fold, "run": run_dir.name, "closed_set": closed, "open_set": open_set, "calibration": calibration})
        print(
            f"  full={closed['accuracy_full']:.4f} | restricted={closed['accuracy_restricted']:.4f} | "
            f"AUROC={open_set['msp_all']['auroc']:.4f} | ECE={calibration['ece']:.4f}"
        )

        PROBS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            PROBS_DIR / f"probs_fold{fold}.npz",
            probs=probs,
            file_id=df["file_id"].astype(str).to_numpy(),
            class_idx=y_true,
            known=known_mask,
            source_class=source_class,
            class_order=np.array(NAMES),
            tta=np.array(not args.no_tta),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ensemble_probs = np.mean(np.stack(probs_by_fold), axis=0)
    ensemble = {
        "closed_set": closed_set_metrics(ensemble_probs, y_true, known_mask, source_class),
        "open_set": open_set_metrics(ensemble_probs, y_true, known_mask, source_class),
        "calibration": calibration_metrics(ensemble_probs, y_true.astype(int), known_mask),
    }

    def stats(values: list[float]) -> dict:
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "values": values,
        }

    aggregate_metrics = {
        "accuracy_full": stats([row["closed_set"]["accuracy_full"] for row in per_fold]),
        "accuracy_restricted": stats([row["closed_set"]["accuracy_restricted"] for row in per_fold]),
        "macro_f1_restricted": stats([row["closed_set"]["macro_f1_restricted"] for row in per_fold]),
        "auroc_msp_all": stats([row["open_set"]["msp_all"]["auroc"] for row in per_fold]),
        "unknown_recall_at_95": stats(
            [row["open_set"]["msp_all"]["unknown_recall_at_95_known_acceptance"] for row in per_fold]
        ),
        "ece": stats([row["calibration"]["ece"] for row in per_fold]),
    }

    metrics = {
        "dataset": {
            "name": "BD-SC (Bangladesh seasonal corn leaf disease)",
            "manifest": str(manifest_path.relative_to(ROOT)),
            "n_images": int(len(df)),
            "n_excluded_leakage_flagged": int(len(excluded_ids)),
            "n_known": int(known_mask.sum()),
            "n_unknown": int((~known_mask).sum()),
            "class_counts": {str(k): int(v) for k, v in df["class"].value_counts().items()},
            "known_classes": KNOWN_NAMES,
            "unknown_classes": UNKNOWN_CLASSES,
            "class_order": NAMES,
            "metrics_prefix": args.out_prefix,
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
                "macro_f1_restricted": row["closed_set"]["macro_f1_restricted"],
                "auroc_msp_all": row["open_set"]["msp_all"]["auroc"],
                "unknown_recall_at_95": row["open_set"]["msp_all"]["unknown_recall_at_95_known_acceptance"],
                "ece": row["calibration"]["ece"],
            }
        )
    pd.DataFrame(per_fold_rows).to_csv(RESULTS / f"{prefix}_per_fold.csv", index=False)

    pred = ensemble_probs.argmax(axis=1)
    pred_df = df[["file_id", "relative_path", "class", "class_idx", "known", "source_class"]].copy()
    for i, name in enumerate(NAMES):
        pred_df[f"p_{name}"] = ensemble_probs[:, i]
    pred_df["pred_idx"] = pred
    pred_df["pred_class"] = [NAMES[i] for i in pred]
    pred_df["confidence"] = ensemble_probs.max(axis=1)
    pred_df["unknown_score_msp_all"] = 1.0 - pred_df["confidence"]
    pred_df["unknown_score_msp_known3"] = 1.0 - ensemble_probs[:, KNOWN_COLS].max(axis=1)
    pred_df.to_csv(RESULTS / f"{prefix}_predictions.csv", index=False)

    pd.DataFrame(ensemble["open_set"]["risk_coverage_known"]).to_csv(
        RESULTS / f"{prefix}_risk_coverage.csv", index=False
    )
    pd.DataFrame(ensemble["calibration"]["bins"]).to_csv(
        RESULTS / f"{prefix}_calibration_bins.csv", index=False
    )

    if not args.no_figures:
        plot_confusions(ensemble["closed_set"], FIGURES / f"{prefix}_confusion_matrix.png")
        plot_reliability(ensemble["calibration"], FIGURES / f"{prefix}_reliability.png")
        plot_open_set(ensemble_probs, known_mask, FIGURES / f"{prefix}_open_set.png")
        plot_risk(ensemble["open_set"]["risk_coverage_known"], FIGURES / f"{prefix}_risk_coverage.png")
        make_contact_sheet(df, FIGURES / f"{prefix}_samples.png")

    write_summary(metrics, RESULTS / f"{prefix}_summary.md")

    closed = ensemble["closed_set"]
    open_set = ensemble["open_set"]
    print("\n=== BD-SC cross-country external validation (ensemble) ===")
    print(f"Closed-set full 4-class accuracy : {closed['accuracy_full']:.4f}")
    print(f"Closed-set restricted 3-class    : {closed['accuracy_restricted']:.4f}")
    print(f"Closed-set restricted macro-F1   : {closed['macro_f1_restricted']:.4f}")
    print(f"Open-set AUROC (MSP all)         : {open_set['msp_all']['auroc']:.4f}")
    print(f"Unknown recall @ 95% known accept: {open_set['msp_all']['unknown_recall_at_95_known_acceptance']:.4f}")
    print(f"ECE (15 bins)                    : {ensemble['calibration']['ece']:.4f}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {RESULTS / (prefix + '_summary.md')}")


if __name__ == "__main__":
    main()
