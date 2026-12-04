"""Paired statistical comparison between models on the pooled 5-fold test set.

Each image is tested exactly once across the five folds, so the per-image
predictions can be pooled and compared with a paired test.

Usage:
    python src/compare_models.py --tag tta --out-tag stage_a

Outputs:
    docs/results/model_comparison_<out-tag>.json
    docs/results/model_comparison_<out-tag>.md
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PRETTY_NAMES = {
    "custom_cnn": "Custom CNN",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenetv3small": "MobileNetV3-Small",
}


def pooled_predictions(run: str, tag: str, folds: int, run_suffix: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Return (correct_mask, y_true) over all folds, ordered consistently."""
    correct, labels = [], []
    for fold in range(folds):
        path = ROOT / "experiments" / "runs" / f"{run}_fold{fold}{run_suffix}" / (f"probs_{tag}.npz" if tag else "probs.npz")
        data = np.load(path, allow_pickle=False)
        labels.append(data["labels"])
        correct.append(data["probs"].argmax(axis=1) == data["labels"])
    return np.concatenate(correct), np.concatenate(labels)


def bootstrap_diff(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    """Paired bootstrap 95% CI for accuracy(A) - accuracy(B)."""
    rng = np.random.default_rng(seed)
    diff = correct_a.astype(float) - correct_b.astype(float)
    stats_ = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(diff), len(diff))
        stats_[i] = diff[idx].mean()
    return float(np.percentile(stats_, 2.5)), float(np.percentile(stats_, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["custom_cnn", "efficientnet_b0", "mobilenetv3small"],
                        help="run names; optional per-run suffix as name:_cwls")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--tag", default="tta")
    parser.add_argument("--run-suffix", default="", help="default run-name suffix for all runs")
    parser.add_argument("--out-tag", default="")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    specs: dict[str, tuple[str, str]] = {}
    for spec in args.runs:
        base, sep, suffix = spec.partition(":")
        if sep:
            display = f"{base}{suffix}"     # e.g. efficientnet_b0_cwls
            run_suffix = suffix
        else:
            display, run_suffix = base, args.run_suffix
        if display in specs:
            raise SystemExit(f"Duplicate model name: {display!r}")
        specs[display] = (base, run_suffix)

    predictions = {display: pooled_predictions(base, args.tag, args.folds, suffix)
                   for display, (base, suffix) in specs.items()}
    n = len(next(iter(predictions.values()))[0])
    for run, (correct, _) in predictions.items():
        assert len(correct) == n, f"{run}: {len(correct)} predictions vs {n}"

    results = {"tag": args.tag, "n_images": int(n), "models": {}, "pairwise": {}}
    for run, (correct, _) in predictions.items():
        results["models"][run] = {"accuracy": float(correct.mean())}

    for run_a, run_b in combinations(specs, 2):
        correct_a, labels = predictions[run_a]
        correct_b, _ = predictions[run_b]
        # McNemar's test on discordant pairs (continuity corrected)
        b = int(np.sum(correct_a & ~correct_b))
        c = int(np.sum(~correct_a & correct_b))
        if b + c == 0:
            p_value = 1.0
        else:
            chi2 = (abs(b - c) - 1) ** 2 / (b + c)
            p_value = float(stats.chi2.sf(chi2, df=1))
        lo, hi = bootstrap_diff(correct_a, correct_b)
        results["pairwise"][f"{run_a}_vs_{run_b}"] = {
            "accuracy_a": float(correct_a.mean()),
            "accuracy_b": float(correct_b.mean()),
            "delta": float(correct_a.mean() - correct_b.mean()),
            "delta_ci95": [lo, hi],
            "n_a_only_correct": b,
            "n_b_only_correct": c,
            "mcnemar_p": p_value,
        }

    results_dir = ROOT / "docs" / "results"
    stem = f"model_comparison_{args.out_tag}" if args.out_tag else "model_comparison"
    (results_dir / f"{stem}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        f"# Paired model comparison (pooled 5-fold test set, n = {n:,})",
        "",
        "| Comparison | Acc A | Acc B | Δ (A − B) | 95% CI | McNemar p |",
        "|---|---|---|---|---|---|",
    ]
    for pair, item in results["pairwise"].items():
        a, b = pair.split("_vs_", 1)

        def pretty(name: str) -> str:
            if name.endswith("_cwls"):
                return f"{PRETTY_NAMES.get(name[:-5], name[:-5])} (cwls)"
            return PRETTY_NAMES.get(name, name)

        a_label, b_label = pretty(a), pretty(b)
        lines.append(
            f"| {a_label} vs {b_label} | {item['accuracy_a'] * 100:.2f}% | {item['accuracy_b'] * 100:.2f}% | "
            f"{item['delta'] * 100:+.2f} pp | {item['delta_ci95'][0] * 100:+.2f} to {item['delta_ci95'][1] * 100:+.2f} pp | "
            f"{item['mcnemar_p']:.3g} |"
        )
    (results_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
