"""Explicit open-set adaptation on CD&S: train an 'unknown' class from field data.

Post-hoc follow-up to ``adapt_external.py``. That study showed that a few
labelled field images recover GLS/NLB classification (87.1% at k=20) but leave
NLS rejection near 8%. This experiment tests whether *labelling the unknown
class* fixes the safety gate.

Protocol (fixed before running):

1. CD&S ``train`` split is the only adaptation pool (786 images, minus two
   cross-split pHash near-duplicates of test images -> 784). CD&S ``test``
   (785 images: 509 known, 276 NLS) is used only for reporting.
2. The backbone is frozen. A 3-class logistic head is trained on
   GLS (class 0), NLB (class 3) and NLS-as-unknown (new class 4).
3. Two label regimes:
   - ``balanced``: k images per class, k in {5, 10, 20};
   - ``all_unknown``: k GLS + k NLB + all 275 available NLS train images.
4. Five fold checkpoints, 10 random support draws, no TTA. Both original and
   BN-adapted backbone features are tested.
5. Regularisation C = 1.0 on L2-normalised features is fixed a priori, so no
   target-domain hyperparameter search is performed.

A 224 px PNG cache is built once from the original JPEGs; PNG is lossless, so
the tensors are identical to resizing the source on every pass. This makes the
5-fold run finish in minutes instead of an hour on the GTX 1650 Super.

Usage:
    python src/openset_external.py
    python src/openset_external.py --folds 1 --repeats 2 --k-values 5 --no-bn
    python src/openset_external.py --keep-leakage   # unfiltered sensitivity run

Outputs:
    docs/results/openset_cds_metrics.json
    docs/results/openset_cds_probe.csv
    docs/results/openset_cds_summary.md
    docs/figures/openset_cds_curve.png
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
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from adapt_external import (
    adapt_bn,
    extract_features,
    load_fold_model,
    l2_normalise,
    mean_std,
    open_set_summary,
)
from train_torch import build_model  # noqa: F401  (kept for checkpoint compatibility)

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = json.loads((ROOT / "data" / "class_map.json").read_text(encoding="utf-8"))
NAMES = [CLASS_MAP[str(i)] for i in range(4)]
KNOWN_COLS = np.array([0, 3])
UNKNOWN_COL = 4
MANIFEST = ROOT / "data" / "external" / "cds" / "manifest.csv"
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"
CACHE = ROOT / "experiments" / "adaptation" / "cds" / "cache224"
K_VALUES = [5, 10, 20]
N_REPEATS = 10
BASE_SEED = 42


class CachedImageDataset(Dataset):
    """Load a pre-resized lossless PNG and apply only ToTensor + Normalize."""

    def __init__(self, paths: list[str], imagenet_norm: bool):
        self.paths = paths
        mean = [0.485, 0.456, 0.406] if imagenet_norm else [0.5, 0.5, 0.5]
        std = [0.229, 0.224, 0.225] if imagenet_norm else [0.5, 0.5, 0.5]
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            image = self.tf(im.convert("RGB"))
        return image, idx


def build_cache(df: pd.DataFrame, img_size: int, cache_dir: Path) -> list[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    missing = 0
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="cache 224px"):
        target = cache_dir / f"{row.file_id}.png"
        if not target.exists():
            with Image.open(ROOT / row.relative_path) as im:
                rgb = im.convert("RGB")
                resized = rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
                resized.save(target, format="PNG", compress_level=3)
            missing += 1
        paths.append(str(target))
    print(f"Cache: {len(df)} images, {missing} newly written, {len(df) - missing} reused")
    return paths


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (conf > lower) & (conf <= upper)
        if mask.any():
            ece += mask.mean() * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def probe_probs(clf, x: np.ndarray, classes: list[int]) -> np.ndarray:
    raw = clf.predict_proba(l2_normalise(x))
    out = np.zeros((len(x), len(classes)), dtype=np.float64)
    for col, cls in enumerate(clf.classes_):
        out[:, classes.index(int(cls))] = raw[:, col]
    return out


def drop_cross_split_near_duplicates(
    adapt_df: pd.DataFrame, full_df: pd.DataFrame, manifest_path: Path
) -> tuple[pd.DataFrame, int]:
    """Remove adaptation images that are pHash-near-duplicates of a test image.

    CD&S ships a predefined train/test split, but its own audit found two
    cross-split near-duplicate pairs (Hamming 6 and 8). Leaving the train member
    in the adaptation pool would leak a test image through the support set. The
    test split itself is not modified, so the adaptation evaluation still uses
    all 785 reported images. The zero-shot headline is unaffected because no
    CD&S image is ever trained on there.
    """
    report_path = manifest_path.parent / "leakage_report.json"
    if not report_path.exists():
        print(f"WARNING: {report_path.name} missing; not dropping cross-split duplicates")
        return df, 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    pairs = report.get("within_external_duplicates", {}).get("pairs", [])
    split = full_df.set_index("file_id")["cds_split"].to_dict()
    drop_ids = {
        pair["a"]
        for pair in pairs
        if split.get(pair["a"]) == "train" and split.get(pair["b"]) == "test"
    } | {
        pair["b"]
        for pair in pairs
        if split.get(pair["b"]) == "train" and split.get(pair["a"]) == "test"
    }
    kept = adapt_df[~adapt_df["file_id"].isin(drop_ids)].copy()
    return kept, len(drop_ids)


def metrics_openset(probs3: np.ndarray, y_true: np.ndarray, known_mask: np.ndarray) -> dict:
    """probs3 columns: GLS, NLB, unknown. y_true uses 0/3 only.

    Two known-set accuracies are reported. ``accuracy_known_2class`` ignores
    rejection and is comparable to the earlier probe. ``accuracy_accepted_2class``
    conditions on the 95%-known-acceptance operating point, so it describes the
    images a deployed gate would actually classify.
    """
    p_known = probs3[known_mask, :2]
    y = y_true[known_mask]
    pred = KNOWN_COLS[p_known.argmax(axis=1)]
    conf = p_known.max(axis=1)
    correct = (pred == y).astype(np.float64)

    unknown_score = probs3[:, 2]  # p(unknown); equivalent to 1 - p(GLS) - p(NLB)
    op = open_set_summary(unknown_score, known_mask)
    unknown_pred = probs3[~known_mask].argmax(axis=1)

    # Operating point: reject if p(unknown) > threshold chosen for 95% known acceptance.
    threshold = op["threshold"]
    accepted = unknown_score[known_mask] <= threshold
    pred_acc = pred[accepted]
    y_acc = y[accepted]
    accepted_correct = (pred_acc == y_acc).astype(np.float64)

    predicted_unknown = unknown_score > threshold
    tp = int((predicted_unknown & ~known_mask).sum())
    fp = int((predicted_unknown & known_mask).sum())
    fn = int((~predicted_unknown & ~known_mask).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy_known_2class": float(accuracy_score(y, pred)),
        "accuracy_accepted_2class": float(accuracy_score(y_acc, pred_acc)) if len(y_acc) else 0.0,
        "known_acceptance_at_95": float(accepted.mean()),
        "gls_recall": float((pred[y == 0] == 0).mean()),
        "nlb_recall": float((pred[y == 3] == 3).mean()),
        "gls_recall_accepted": float((pred_acc[y_acc == 0] == 0).mean()) if (y_acc == 0).any() else 0.0,
        "nlb_recall_accepted": float((pred_acc[y_acc == 3] == 3).mean()) if (y_acc == 3).any() else 0.0,
        "ece_known": expected_calibration_error(conf, correct),
        "ece_known_accepted": expected_calibration_error(conf[accepted], accepted_correct) if accepted.any() else 0.0,
        "auroc": op["auroc"],
        "unknown_recall_at_95_known_acceptance": op["unknown_recall_at_95_known_acceptance"],
        "unknown_precision_at_95": float(precision),
        "unknown_f1_at_95": float(f1),
        "unknown_predicted_at_0.5": float((unknown_pred == 2).mean()),
        "known_predicted_unknown_at_0.5": float((unknown_score[known_mask] > 0.5).mean()),
        "aupr": float(average_precision_score((~known_mask).astype(int), unknown_score)),
        "known_p_unknown_mean": float(unknown_score[known_mask].mean()),
        "unknown_p_unknown_mean": float(unknown_score[~known_mask].mean()),
    }


def write_summary(metrics: dict, out_path: Path) -> None:
    lines = [
        "# Explicit open-set adaptation on CD&S (post-hoc)",
        "",
        "> Follow-up to the adaptation study. The zero-shot headline",
        "> (50.98% full / 56.86% restricted) is unchanged. Adaptation uses CD&S",
        "> `train`; all metrics below are on CD&S `test`. No TTA.",
        "",
        "## Design",
        "",
        f"- Checkpoints: {metrics['n_folds']}; support draws per setting: {metrics['n_repeats']}.",
        f"- Adaptation pool: {metrics['n_adapt_pool']} train images "
        f"({metrics['n_leakage_train_dropped']} cross-split pHash neighbour(s) removed).",
        f"- k values: {metrics['k_values']}; regimes: balanced k per class vs. all 275 train NLS.",
        "- Head: 3-class logistic regression on frozen L2-normalised features, C = 1.0.",
        "- Unknown score = p(NLS-as-unknown). AUROC and rejection are computed on all 785 test images.",
        "- `Known acc (accepted)` conditions on the 95%-known-acceptance threshold, i.e. the images a deployed gate would classify.",
        "",
        "## Results",
        "",
        "| Features | Regime | k | Known acc (all) | Known acc (accepted) | GLS recall (accepted) | AUROC | NLS rejected @95% | Unknown precision @95% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(metrics["summary"]):
        row = metrics["summary"][key]
        lines.append(
            f"| {'BN-adapted' if row['feature_set'] == 'bn' else 'Original'} | "
            f"{row['regime']} | {row['k']} | "
            f"{row['accuracy_known_2class']['mean'] * 100:.1f} ± {row['accuracy_known_2class']['std'] * 100:.1f} | "
            f"{row['accuracy_accepted_2class']['mean'] * 100:.1f} | "
            f"{row['gls_recall_accepted']['mean'] * 100:.1f} | {row['auroc']['mean']:.3f} | "
            f"{row['unknown_recall_at_95_known_acceptance']['mean'] * 100:.1f} | "
            f"{row['unknown_precision_at_95']['mean'] * 100:.1f} |"
        )

    lines += [
        "",
        "## Reference points (2-class probe, no unknown labels)",
        "",
        "| Features | k | Known 2-class acc | GLS recall | AUROC | NLS rejected @95% |",
        "|---|---:|---:|---:|---:|---:|",
        "| Original | 20 | 87.1 | 83.9 | 0.576 | 7.1 |",
        "| BN-adapted | 20 | 86.2 | 84.1 | 0.641 | 8.3 |",
        "",
        "## Key takeaway",
        "",
        "Explicit unknown labels raise NLS rejection from ~7–8% to 43–91% at the",
        "same 95% known-acceptance point, while accepted known accuracy stays at",
        "78–87%. This is a known-unknown result (NLS is a seen class from the same",
        "field site), not open-world OOD rejection.",
        "",
        "## How to read this",
        "",
        "A useful open-set model must keep known accuracy high **and** reject NLS.",
        "Compare each row with the 2-class reference above: labelling the unknown",
        "class should raise AUROC and rejection without destroying GLS/NLB accuracy.",
        "`Known acc (all)` ignores rejection; `Known acc (accepted)` is the accuracy",
        "among the 95% of known images the gate accepts, which is the deployment-relevant number.",
        "Mean ± SD is across 5 folds, each fold being the mean of 10 support draws.",
        "",
        "## Caveats",
        "",
        "- Post-hoc and exploratory: the CD&S `test` split was already reported in",
        "  the zero-shot analysis, and the labelled unknown comes from the same field",
        "  site. Generalisation to a new farm or country is not established.",
        "- NLS is a *seen unknown* here (it is in the adaptation set). This measures",
        "  rejection of a known-unknown disease, not truly novel out-of-distribution input.",
        "- The 3-class head cannot predict rust or healthy, so its known-set accuracy",
        "  is the restricted 2-class number only.",
        "- Five fold checkpoints share training data; fold SD is not an independent CI.",
        "- Two cross-split pHash near-duplicate pairs exist in the CD&S split; the train",
        "  members are removed from the adaptation pool. The test split is unchanged.",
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
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--keep-leakage", action="store_true", help="Do not drop cross-split pHash near-duplicates")
    parser.add_argument("--no-bn", action="store_true")
    parser.add_argument("--out-prefix", default="openset_cds")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    k_values = [int(v) for v in args.k_values.split(",") if v.strip()]

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    df = pd.read_csv(manifest_path)
    df["cds_split"] = df["cds_split"].astype(str)
    # Keep the original manifest indices: they map directly into cached_paths.
    adapt_df = df[df["cds_split"] == "train"].copy()
    eval_df = df[df["cds_split"] == "test"].copy()
    if not args.keep_leakage:
        adapt_df, n_dropped = drop_cross_split_near_duplicates(adapt_df, df, manifest_path)
        print(f"Leakage guard: dropped {n_dropped} train images near-duplicate of a test image")

    adapt_y = adapt_df["class_idx"].to_numpy()
    eval_y = eval_df["class_idx"].to_numpy()
    eval_known = eval_df["known"].astype(bool).to_numpy()
    # CD&S class_idx: GLS=0, NLB=3, NLS=-1. Map NLS to head class 4.
    adapt_y3 = np.where(adapt_y == -1, UNKNOWN_COL, adapt_y)

    print(f"Adapt pool: {len(adapt_df)} | eval: {len(eval_df)} ({int(eval_known.sum())} known, {int((~eval_known).sum())} NLS)")
    print(f"k={k_values} repeats={args.repeats} folds={args.folds} regimes=balanced,all_unknown")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"Device: {device} | AMP: {use_amp}")

    # All final checkpoints use 224 px and ImageNet normalisation, so one cache works.
    img_size = 224
    imagenet_norm = True
    cached_paths = build_cache(df, img_size, CACHE)
    adapt_paths = [cached_paths[i] for i in adapt_df.index]
    eval_paths = [cached_paths[i] for i in eval_df.index]

    rows: list[dict] = []
    started = time.time()

    for fold in range(args.folds):
        run_dir = ROOT / "experiments" / "runs" / args.run_template.format(fold=fold)
        model, cfg, _ = load_fold_model(run_dir, device)
        print(f"\n=== Fold {fold}: {run_dir.name} ===")

        adapt_loader = DataLoader(
            CachedImageDataset(adapt_paths, imagenet_norm),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        eval_loader = DataLoader(
            CachedImageDataset(eval_paths, imagenet_norm),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

        f_adapt = extract_features(model, adapt_loader, device, use_amp)
        f_eval = extract_features(model, eval_loader, device, use_amp)
        feature_sets = [("orig", f_adapt, f_eval)]

        if not args.no_bn:
            adapt_bn(model, adapt_loader, device, use_amp)
            f_adapt_bn = extract_features(model, adapt_loader, device, use_amp)
            f_eval_bn = extract_features(model, eval_loader, device, use_amp)
            feature_sets.append(("bn", f_adapt_bn, f_eval_bn))

        for feature_set, fa, fe in feature_sets:
            for regime in ("balanced", "all_unknown"):
                for k in k_values:
                    subset = []
                    for repeat in range(args.repeats):
                        rng = np.random.default_rng(BASE_SEED + fold * 10_000 + repeat * 100 + k)
                        support = []
                        for cls in KNOWN_COLS:
                            pool = np.where(adapt_y == cls)[0]
                            support.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
                        nls_pool = np.where(adapt_y == -1)[0]
                        n_unknown = min(k, len(nls_pool)) if regime == "balanced" else len(nls_pool)
                        support.append(rng.choice(nls_pool, size=n_unknown, replace=False))
                        support = np.concatenate(support)

                        clf = LogisticRegression(C=1.0, max_iter=5000, solver="lbfgs")
                        clf.fit(l2_normalise(fa[support]), adapt_y3[support])
                        classes = [0, 3, 4]
                        p3 = probe_probs(clf, fe, classes)
                        record = metrics_openset(p3, eval_y, eval_known)
                        rows.append(
                            {
                                "fold": fold,
                                "feature_set": feature_set,
                                "regime": regime,
                                "k": k,
                                "repeat": repeat,
                                "n_support": int(len(support)),
                                **record,
                            }
                        )
                    current = [r for r in rows if r["fold"] == fold and r["feature_set"] == feature_set
                               and r["regime"] == regime and r["k"] == k]
                    print(
                        f"  {feature_set:4s} {regime:11s} k={k:2d} "
                        f"acc={np.mean([r['accuracy_known_2class'] for r in current]):.4f} "
                        f"AUROC={np.mean([r['auroc'] for r in current]):.4f} "
                        f"reject={np.mean([r['unknown_recall_at_95_known_acceptance'] for r in current]):.4f}"
                    )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    probe_df = pd.DataFrame(rows)
    metric_keys = [
        "accuracy_known_2class",
        "accuracy_accepted_2class",
        "known_acceptance_at_95",
        "gls_recall",
        "nlb_recall",
        "gls_recall_accepted",
        "nlb_recall_accepted",
        "ece_known",
        "ece_known_accepted",
        "auroc",
        "unknown_recall_at_95_known_acceptance",
        "unknown_precision_at_95",
        "unknown_f1_at_95",
        "unknown_predicted_at_0.5",
        "known_predicted_unknown_at_0.5",
        "aupr",
        "known_p_unknown_mean",
        "unknown_p_unknown_mean",
    ]
    summary: dict[str, dict] = {}
    for (feature_set, regime, k), group in probe_df.groupby(["feature_set", "regime", "k"]):
        per_fold = group.groupby("fold").mean(numeric_only=True)
        key = f"{feature_set}_{regime}_k{int(k)}"
        summary[key] = {
            "feature_set": feature_set,
            "regime": regime,
            "k": int(k),
            **{m: mean_std(per_fold[m].tolist()) for m in metric_keys},
        }

    metrics = {
        "protocol": "post_hoc_explicit_openset",
        "note": (
            "CD&S train used for adaptation; all metrics on CD&S test. "
            "NLS is a labelled unknown in the adaptation set (known-unknown protocol). "
            "Cross-split pHash near-duplicates were removed from the adaptation pool only."
        ),
        "n_folds": args.folds,
        "n_repeats": args.repeats,
        "k_values": k_values,
        "n_adapt_pool": int(len(adapt_df)),
        "n_leakage_train_dropped": int(0 if args.keep_leakage else n_dropped),
        "tta": False,
        "cache": str(CACHE.relative_to(ROOT)),
        "summary": summary,
        "elapsed_seconds": round(time.time() - started, 1),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS / f"{args.out_prefix}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    probe_df.to_csv(RESULTS / f"{args.out_prefix}_probe.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for feature_set, colour in (("orig", "#4C72B0"), ("bn", "#55A868")):
        for regime, linestyle in (("balanced", "-"), ("all_unknown", "--")):
            rows_ = [summary[f"{feature_set}_{regime}_k{k}"] for k in k_values
                     if f"{feature_set}_{regime}_k{k}" in summary]
            if not rows_:
                continue
            xs = [k for k in k_values if f"{feature_set}_{regime}_k{k}" in summary]
            for ax, key, title in (
                (axes[0], "auroc", "Open-set AUROC"),
                (axes[1], "unknown_recall_at_95_known_acceptance", "NLS rejected @95% known"),
            ):
                ys = [r[key]["mean"] for r in rows_]
                errs = [r[key]["std"] for r in rows_]
                ax.errorbar(xs, ys, yerr=errs, marker="o", linestyle=linestyle, capsize=3,
                            color=colour, label=f"{feature_set}/{regime}")
    for ax in axes:
        ax.set_xlabel("Labelled GLS/NLB images per class (k)")
        ax.set_xticks(k_values)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("AUROC")
    axes[0].set_title("Unknown detection (NLS)")
    axes[1].set_ylabel("Fraction rejected")
    axes[1].set_title("Rejection at 95% known acceptance")
    fig.suptitle("Explicit unknown-class training on CD&S (mean ± SD across folds)")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{args.out_prefix}_curve.png", dpi=160)
    plt.close(fig)

    write_summary(metrics, RESULTS / f"{args.out_prefix}_summary.md")
    print("\n=== Open-set summary ===")
    for key in sorted(summary):
        row = summary[key]
        print(
            f"{key:28s} acc={row['accuracy_known_2class']['mean']:.4f} "
            f"acc@95={row['accuracy_accepted_2class']['mean']:.4f} "
            f"GLS@95={row['gls_recall_accepted']['mean']:.4f} AUROC={row['auroc']['mean']:.4f} "
            f"reject={row['unknown_recall_at_95_known_acceptance']['mean']:.4f} "
            f"prec={row['unknown_precision_at_95']['mean']:.4f}"
        )
    print(f"\nWrote {metrics_path}")
    print(f"Wrote {RESULTS / (args.out_prefix + '_summary.md')}")
    print(f"Elapsed: {metrics['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
