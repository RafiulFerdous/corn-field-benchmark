"""CD&S adaptation experiment: how much field data is needed to recover GLS?

This is a **separate, explicitly post-hoc** experiment. It does not change the
pre-registered zero-shot headline in ``docs/results/external_cds_summary.md``.

Protocol (fixed before looking at the results):

1. **Adaptation pool = CD&S ``train`` split** (786 images: GLS 262, NLB 249,
   NLS 275). This split is used only to estimate BatchNorm statistics and to
   draw few-shot support sets.
2. **Evaluation set = CD&S ``test`` split** (785 images: GLS 261, NLB 248,
   NLS 276). It is never used to fit anything in this script.
3. **Two adaptation methods:**
   - ``bn``: label-free BatchNorm re-estimation on the unlabeled adaptation pool.
     The 4-class head is untouched.
   - ``probe``: freeze the backbone, fit an L2-regularised logistic-regression
     head on *k* labelled field images per known class (GLS/NLB), for
     k = 5, 10, 20. NLS is never used as a training label, so it stays the
     open-set unknown.
4. **Replication:** every fold checkpoint (5) is adapted independently. Every
   probe is re-drawn 10 times with different random support images.
5. **No TTA** in this script. The zero-shot baseline row is computed here with
   the same no-TTA pipeline so the comparison is like-for-like.

The 2-class probe cannot emit ``common_rust`` or ``healthy`` by construction, so
its 4-class accuracy is undefined; the deployment question for the probe is
open-set NLS rejection, reported alongside its 2-class accuracy.

Usage:
    python src/adapt_external.py
    python src/adapt_external.py --folds 2 --repeats 3 --k-values 5,10
    python src/adapt_external.py --no-bn --save-features

Outputs:
    docs/results/adaptation_cds_metrics.json
    docs/results/adaptation_cds_per_fold.csv
    docs/results/adaptation_cds_probe.csv
    docs/results/adaptation_cds_summary.md
    docs/figures/adaptation_cds_curve.png
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, cross_val_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from train_torch import build_model

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = json.loads((ROOT / "data" / "class_map.json").read_text(encoding="utf-8"))
NAMES = [CLASS_MAP[str(i)] for i in range(4)]
KNOWN_COLS = np.array([0, 3])  # gray_leaf_spot, northern_leaf_blight
KNOWN_NAMES = [NAMES[0], NAMES[3]]
MANIFEST = ROOT / "data" / "external" / "cds" / "manifest.csv"
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"
FEATURE_DIR = ROOT / "experiments" / "adaptation" / "cds"
K_VALUES = [5, 10, 20]
N_REPEATS = 10
N_BINS = 15
BASE_SEED = 42


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[str], img_size: int, imagenet_norm: bool):
        self.paths = paths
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


def adapt_bn(model, loader, device, use_amp: bool) -> None:
    """Re-estimate BatchNorm running statistics on unlabeled target data.

    Weights are never updated. BN layers are reset and then accumulate target-
    domain running mean/variance via cumulative moving average (momentum=None).
    Dropout stays off. This is the standard label-free BN adaptation baseline.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None
            module.train()
    with torch.inference_mode():
        for images, _ in tqdm(loader, desc="bn-adapt", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                model(images)
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.momentum = 0.1


def extract_features(model, loader, device, use_amp: bool) -> np.ndarray:
    feats: list[np.ndarray] = []
    order: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for images, idx in tqdm(loader, desc="features", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                f = model.avgpool(model.features(images))
                f = torch.flatten(f, 1)
            feats.append(f.float().cpu().numpy())
            order.append(idx.numpy())
    order_arr = np.concatenate(order)
    out = np.concatenate(feats)
    if not np.array_equal(order_arr, np.arange(len(order_arr))):
        out = out[np.argsort(order_arr)]
    return out


def predict_logits(model, loader, device, use_amp: bool) -> np.ndarray:
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for images, _ in tqdm(loader, desc="predict", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images).float()
            chunks.append(logits.cpu().numpy())
    return np.concatenate(chunks)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (conf > lower) & (conf <= upper)
        if mask.any():
            ece += mask.mean() * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def open_set_summary(unknown_score: np.ndarray, known_mask: np.ndarray) -> dict:
    auroc = float(roc_auc_score((~known_mask).astype(int), unknown_score))
    threshold = float(np.quantile(unknown_score[known_mask], 0.95))
    unknown_rejection = float((unknown_score[~known_mask] > threshold).mean())
    return {
        "auroc": auroc,
        "unknown_recall_at_95_known_acceptance": unknown_rejection,
        "threshold": threshold,
    }


def metrics_4class(probs: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray) -> dict:
    p = probs[known_mask]
    y = y_true[known_mask]
    pred_full = p.argmax(axis=1)
    pred_res = KNOWN_COLS[p[:, KNOWN_COLS].argmax(axis=1)]
    conf = p.max(axis=1)
    correct = (pred_res == y).astype(np.float64)
    record = {
        "accuracy_full": float(accuracy_score(y, pred_full)),
        "accuracy_restricted": float(accuracy_score(y, pred_res)),
        "balanced_accuracy_restricted": float(balanced_accuracy_score(y, pred_res)),
        "macro_f1_restricted": float(f1_score(y, pred_res, labels=KNOWN_COLS, average="macro", zero_division=0)),
        "gls_recall": float((pred_res[y == 0] == 0).mean()),
        "nlb_recall": float((pred_res[y == 3] == 3).mean()),
        "ece": expected_calibration_error(conf, correct),
        "pred_distribution_full": {NAMES[i]: int((pred_full == i).sum()) for i in range(4)},
    }
    record.update(open_set_summary(1.0 - probs.max(axis=1), known_mask))
    return record


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def fit_probe(x_support: np.ndarray, y_support: np.ndarray):
    """Fit a small logistic head; pick C by leave-one-out on the support set only."""
    x = l2_normalise(x_support)
    best_c, best_score = 1.0, -1.0
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=5000, solver="lbfgs")
        try:
            score = float(cross_val_score(clf, x, y_support, cv=LeaveOneOut(), scoring="accuracy").mean())
        except Exception:
            continue
        if score > best_score + 1e-9:
            best_c, best_score = c, score
    clf = LogisticRegression(C=best_c, max_iter=5000, solver="lbfgs")
    clf.fit(x, y_support)
    return clf, best_c, best_score


def probe_probs(clf, x: np.ndarray) -> np.ndarray:
    """Return probabilities in a fixed column order: GLS (class 0), NLB (class 3)."""
    raw = clf.predict_proba(l2_normalise(x))
    out = np.zeros((len(x), 2), dtype=np.float64)
    for col, cls in enumerate(clf.classes_):
        out[:, 0 if int(cls) == 0 else 1] = raw[:, col]
    return out


def metrics_probe(probs2: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray) -> dict:
    p = probs2[known_mask]
    y = y_true[known_mask]
    pred = KNOWN_COLS[p.argmax(axis=1)]
    conf = p.max(axis=1)
    correct = (pred == y).astype(np.float64)
    record = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=KNOWN_COLS, average="macro", zero_division=0)),
        "gls_recall": float((pred[y == 0] == 0).mean()),
        "nlb_recall": float((pred[y == 3] == 3).mean()),
        "ece": expected_calibration_error(conf, correct),
    }
    record.update(open_set_summary(1.0 - probs2.max(axis=1), known_mask))
    return record


def mean_std(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
        "values": [float(v) for v in arr],
    }


def write_summary(metrics: dict, out_path: Path) -> None:
    base = metrics["four_class"]["mean"]["zero_shot"]
    bn = metrics["four_class"]["mean"].get("bn")
    probe = metrics["probe"]["summary"]

    lines = [
        "# CD&S adaptation experiment (post-hoc)",
        "",
        "> Separate from the pre-registered zero-shot protocol. Adaptation uses the",
        "> CD&S `train` split only; every number below is computed on the CD&S `test`",
        "> split. No TTA. The official headline remains 50.98% full / 56.86%",
        "> restricted in `external_cds_summary.md`.",
        "",
        "## Design",
        "",
        f"- Adaptation pool: CD&S `train`, {metrics['dataset']['n_adapt']} images (unlabeled for BN; "
        f"k per class for the probe).",
        f"- Evaluation: CD&S `test`, {metrics['dataset']['n_eval']} images "
        f"({metrics['dataset']['n_eval_known']} known GLS/NLB, {metrics['dataset']['n_eval_unknown']} NLS).",
        f"- Checkpoints: {metrics['n_folds']} fold models, adapted independently.",
        f"- Probe draws: {metrics['n_repeats']} random support sets per k.",
        "",
        "## 1. Label-free BatchNorm adaptation (4-class head unchanged)",
        "",
        "| Setting | Full 4-class acc | Restricted acc | GLS recall | NLB recall | AUROC | NLS rejected @95% | ECE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, row in (("Zero-shot (no TTA)", base), ("BN-adapted", bn)):
        if row is None:
            continue
        lines.append(
            f"| {label} | {row['accuracy_full']['mean'] * 100:.1f} ± {row['accuracy_full']['std'] * 100:.1f} | "
            f"{row['accuracy_restricted']['mean'] * 100:.1f} ± {row['accuracy_restricted']['std'] * 100:.1f} | "
            f"{row['gls_recall']['mean'] * 100:.1f} | {row['nlb_recall']['mean'] * 100:.1f} | "
            f"{row['auroc']['mean']:.3f} | "
            f"{row['unknown_recall_at_95_known_acceptance']['mean'] * 100:.1f} | "
            f"{row['ece']['mean'] * 100:.1f} |"
        )
    if bn is not None:
        delta = (bn["accuracy_restricted"]["mean"] - base["accuracy_restricted"]["mean"]) * 100
        lines.append("")
        lines.append(
            f"BN adaptation changes restricted accuracy by {delta:+.1f} pp "
            f"(full 4-class {(bn['accuracy_full']['mean'] - base['accuracy_full']['mean']) * 100:+.1f} pp)."
        )

    lines += [
        "",
        "## 2. Few-shot field probe (frozen backbone, 2 known classes)",
        "",
        "Mean ± SD across the 5 fold models; each fold value is the mean of "
        f"{metrics['n_repeats']} random support draws. The probe is trained on field "
        "images from the CD&S `train` split and tested on `test`.",
        "",
        "| Features | k/class | 2-class acc | Balanced acc | GLS recall | NLB recall | AUROC | NLS rejected @95% |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for feature_set in ("orig", "bn"):
        for k in metrics["k_values"]:
            row = probe[f"{feature_set}_k{k}"]
            lines.append(
                f"| {'BN-adapted' if feature_set == 'bn' else 'Original'} | {k} | "
                f"{row['accuracy']['mean'] * 100:.1f} ± {row['accuracy']['std'] * 100:.1f} | "
                f"{row['balanced_accuracy']['mean'] * 100:.1f} ± {row['balanced_accuracy']['std'] * 100:.1f} | "
                f"{row['gls_recall']['mean'] * 100:.1f} | {row['nlb_recall']['mean'] * 100:.1f} | "
                f"{row['auroc']['mean']:.3f} | "
                f"{row['unknown_recall_at_95_known_acceptance']['mean'] * 100:.1f} |"
            )

    lines += [
        "",
        "## How to read this",
        "",
        "- **BN adaptation** answers: how much of the gap is pure appearance shift "
        "(lighting, colour, scale) that can be fixed without a single label?",
        "- **Probe at k** answers: how many labelled field images per class are needed "
        "before GLS becomes detectable again?",
        "- **NLS rejected @95%** is the open-set test: a probe that suddenly predicts "
        "GLS everywhere but still accepts NLS is not deployable.",
        "",
        "## Caveats",
        "",
        "- This is a post-hoc experiment. Hyperparameters (BatchNorm momentum, probe "
        "regularisation) were fixed before running, and model selection uses only the "
        "adaptation pool, but the CD&S `test` split was already reported in the "
        "zero-shot headline. Results are therefore exploratory, not a new "
        "pre-registered confirmation.",
        "- The 2-class probe cannot predict `common_rust` or `healthy`; its head is "
        "not comparable to the 4-class head, only to the restricted 2-class baseline.",
        "- CD&S is one US site and one season. These curves estimate the *shape* of "
        "the adaptation cost, not its value for a new country or site.",
        "- Five fold checkpoints share the same training distribution; their errors "
        "are correlated, so fold SD is not an independent-sample confidence interval.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--run-template", default="efficientnet_b0_fold{fold}_cwls")
    parser.add_argument("--k-values", default=",".join(str(k) for k in K_VALUES))
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-bn", action="store_true", help="Skip BatchNorm adaptation")
    parser.add_argument("--save-features", action="store_true")
    parser.add_argument("--out-prefix", default="adaptation_cds")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    k_values = [int(v) for v in args.k_values.split(",") if v.strip()]
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    df["known"] = df["known"].astype(bool)
    df["cds_split"] = df["cds_split"].astype(str)

    adapt_df = df[df["cds_split"] == "train"].reset_index(drop=True)
    eval_df = df[df["cds_split"] == "test"].reset_index(drop=True)
    if len(adapt_df) == 0 or len(eval_df) == 0:
        raise SystemExit("Manifest must contain both 'train' and 'test' CD&S splits")

    eval_y = eval_df["class_idx"].to_numpy()
    eval_known = eval_df["known"].to_numpy()
    adapt_y = adapt_df["class_idx"].to_numpy()

    print(f"Adapt pool : {len(adapt_df)} images | {adapt_df['class'].value_counts().to_dict()}")
    print(f"Eval set   : {len(eval_df)} images | {int(eval_known.sum())} known | {int((~eval_known).sum())} NLS")
    print(f"k values   : {k_values} | repeats: {args.repeats} | folds: {args.folds}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"Device: {device} | AMP: {use_amp}")

    four_class_rows: list[dict] = []
    probe_rows: list[dict] = []
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()

    for fold in range(args.folds):
        run_dir = ROOT / "experiments" / "runs" / args.run_template.format(fold=fold)
        model, cfg, imagenet_norm = load_fold_model(run_dir, device)
        img_size = int(cfg["img_size"])
        print(f"\n=== Fold {fold}: {run_dir.name} | img_size={img_size} | imagenet_norm={imagenet_norm} ===")

        adapt_loader = DataLoader(
            ImagePathDataset([str(ROOT / p) for p in adapt_df["relative_path"]], img_size, imagenet_norm),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        eval_loader = DataLoader(
            ImagePathDataset([str(ROOT / p) for p in eval_df["relative_path"]], img_size, imagenet_norm),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

        # --- zero-shot baseline, same no-TTA pipeline -------------------------
        logits = predict_logits(model, eval_loader, device, use_amp)
        base_metrics = metrics_4class(softmax(logits), eval_y, eval_known)
        four_class_rows.append({"fold": fold, "setting": "zero_shot", **base_metrics})
        print(
            f"  zero-shot   full={base_metrics['accuracy_full']:.4f} "
            f"restricted={base_metrics['accuracy_restricted']:.4f} "
            f"GLS={base_metrics['gls_recall']:.4f} AUROC={base_metrics['auroc']:.4f}"
        )

        # --- features before BN adaptation ------------------------------------
        f_adapt_orig = extract_features(model, adapt_loader, device, use_amp)
        f_eval_orig = extract_features(model, eval_loader, device, use_amp)

        # --- BN adaptation ----------------------------------------------------
        f_adapt_bn = None
        if not args.no_bn:
            adapt_bn(model, adapt_loader, device, use_amp)
            logits_bn = predict_logits(model, eval_loader, device, use_amp)
            bn_metrics = metrics_4class(softmax(logits_bn), eval_y, eval_known)
            four_class_rows.append({"fold": fold, "setting": "bn", **bn_metrics})
            print(
                f"  bn-adapted  full={bn_metrics['accuracy_full']:.4f} "
                f"restricted={bn_metrics['accuracy_restricted']:.4f} "
                f"GLS={bn_metrics['gls_recall']:.4f} AUROC={bn_metrics['auroc']:.4f}"
            )
            f_adapt_bn = extract_features(model, adapt_loader, device, use_amp)
            f_eval_bn = extract_features(model, eval_loader, device, use_amp)

        if args.save_features:
            payload = {
                "f_adapt_orig": f_adapt_orig,
                "f_eval_orig": f_eval_orig,
                "adapt_y": adapt_y,
                "eval_y": eval_y,
                "eval_known": eval_known,
            }
            if f_adapt_bn is not None:
                payload.update({"f_adapt_bn": f_adapt_bn, "f_eval_bn": f_eval_bn})
            np.savez_compressed(FEATURE_DIR / f"features_fold{fold}.npz", **payload)

        # --- few-shot probes --------------------------------------------------
        feature_sets = [("orig", f_adapt_orig, f_eval_orig)]
        if f_adapt_bn is not None:
            feature_sets.append(("bn", f_adapt_bn, f_eval_bn))

        for feature_set, f_adapt, f_eval in feature_sets:
            for k in k_values:
                for repeat in range(args.repeats):
                    seed = BASE_SEED + fold * 10_000 + repeat * 100 + k
                    rng = np.random.default_rng(seed)
                    support = []
                    for cls in KNOWN_COLS:
                        pool = np.where(adapt_y == cls)[0]
                        support.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
                    support = np.concatenate(support)
                    clf, chosen_c, inner_acc = fit_probe(f_adapt[support], adapt_y[support])
                    probs2 = probe_probs(clf, f_eval)
                    record = metrics_probe(probs2, eval_y, eval_known)
                    probe_rows.append(
                        {
                            "fold": fold,
                            "feature_set": feature_set,
                            "k": k,
                            "repeat": repeat,
                            "c": chosen_c,
                            "inner_loo_accuracy": inner_acc,
                            **record,
                        }
                    )
                subset = [r for r in probe_rows if r["fold"] == fold and r["feature_set"] == feature_set and r["k"] == k]
                accs = [r["accuracy"] for r in subset]
                print(
                    f"  probe {feature_set:4s} k={k:2d} "
                    f"acc={np.mean(accs):.4f} GLS={np.mean([r['gls_recall'] for r in subset]):.4f} "
                    f"AUROC={np.mean([r['auroc'] for r in subset]):.4f}"
                )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- aggregate ------------------------------------------------------------
    four_class_per_fold = pd.DataFrame(
        [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in four_class_rows]
    )
    probe_df = pd.DataFrame(probe_rows)

    settings = sorted(set(r["setting"] for r in four_class_rows))
    four_class_mean: dict[str, dict] = {}
    for setting in settings:
        rows = [r for r in four_class_rows if r["setting"] == setting]
        four_class_mean[setting] = {
            key: mean_std([r[key] for r in rows])
            for key in (
                "accuracy_full",
                "accuracy_restricted",
                "balanced_accuracy_restricted",
                "macro_f1_restricted",
                "gls_recall",
                "nlb_recall",
                "ece",
                "auroc",
                "unknown_recall_at_95_known_acceptance",
            )
        }

    probe_summary: dict[str, dict] = {}
    for (feature_set, k), group in probe_df.groupby(["feature_set", "k"]):
        per_fold = group.groupby("fold").mean(numeric_only=True)
        probe_summary[f"{feature_set}_k{int(k)}"] = {
            key: mean_std(per_fold[key].tolist())
            for key in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "gls_recall",
                "nlb_recall",
                "ece",
                "auroc",
                "unknown_recall_at_95_known_acceptance",
            )
        }
        probe_summary[f"{feature_set}_k{int(k)}"]["mean_c"] = float(group["c"].mean())

    metrics = {
        "protocol": "post_hoc_adaptation",
        "note": (
            "Adaptation uses the CD&S train split; all reported metrics are on the CD&S test split. "
            "No TTA. This is separate from the pre-registered zero-shot headline."
        ),
        "dataset": {
            "manifest": str(manifest_path.relative_to(ROOT)),
            "n_adapt": int(len(adapt_df)),
            "n_eval": int(len(eval_df)),
            "n_eval_known": int(eval_known.sum()),
            "n_eval_unknown": int((~eval_known).sum()),
            "adapt_class_counts": {str(k): int(v) for k, v in adapt_df["class"].value_counts().to_dict().items()},
            "eval_class_counts": {str(k): int(v) for k, v in eval_df["class"].value_counts().to_dict().items()},
        },
        "n_folds": args.folds,
        "n_repeats": args.repeats,
        "k_values": k_values,
        "tta": False,
        "four_class": {"per_fold": four_class_rows, "mean": four_class_mean},
        "probe": {"summary": probe_summary},
        "elapsed_seconds": round(time.time() - started, 1),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS / f"{args.out_prefix}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    four_class_per_fold.to_csv(RESULTS / f"{args.out_prefix}_per_fold.csv", index=False)
    probe_df.to_csv(RESULTS / f"{args.out_prefix}_probe.csv", index=False)

    # --- figure ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for feature_set, colour, label in (("orig", "#4C72B0", "Original features"), ("bn", "#55A868", "BN-adapted features")):
        rows = [probe_summary[f"{feature_set}_k{k}"] for k in k_values if f"{feature_set}_k{k}" in probe_summary]
        if not rows:
            continue
        xs = [k for k in k_values if f"{feature_set}_k{k}" in probe_summary]
        for ax, key, title in (
            (axes[0], "accuracy", "2-class accuracy (GLS/NLB)"),
            (axes[1], "gls_recall", "GLS recall"),
        ):
            ys = [r[key]["mean"] * 100 for r in rows]
            errs = [r[key]["std"] * 100 for r in rows]
            ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, color=colour, label=label)
    for ax in axes:
        zero_shot = four_class_mean.get("zero_shot")
        if zero_shot is not None:
            value = (
                zero_shot["accuracy_restricted"]["mean"] * 100
                if ax is axes[0]
                else zero_shot["gls_recall"]["mean"] * 100
            )
            ax.axhline(value, color="gray", linestyle="--", linewidth=1, label="Zero-shot baseline")
        ax.set_xlabel("Labelled field images per class (k)")
        ax.set_ylabel("Percent")
        ax.set_xticks(k_values)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title("Accuracy vs. field labels")
    axes[1].set_title("GLS recall vs. field labels")
    fig.suptitle("CD&S adaptation curve (mean ± SD across 5 folds)")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{args.out_prefix}_curve.png", dpi=160)
    plt.close(fig)

    write_summary(metrics, RESULTS / f"{args.out_prefix}_summary.md")

    print("\n=== Adaptation summary ===")
    for setting in settings:
        row = four_class_mean[setting]
        print(
            f"{setting:10s} full={row['accuracy_full']['mean']:.4f} "
            f"restricted={row['accuracy_restricted']['mean']:.4f} "
            f"GLS={row['gls_recall']['mean']:.4f} AUROC={row['auroc']['mean']:.4f}"
        )
    for key in sorted(probe_summary):
        row = probe_summary[key]
        print(
            f"probe {key:10s} acc={row['accuracy']['mean']:.4f} "
            f"GLS={row['gls_recall']['mean']:.4f} AUROC={row['auroc']['mean']:.4f}"
        )
    print(f"\nWrote {metrics_path}")
    print(f"Wrote {RESULTS / (args.out_prefix + '_summary.md')}")
    print(f"Wrote {FIGURES / (args.out_prefix + '_curve.png')}")
    print(f"Elapsed: {metrics['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
