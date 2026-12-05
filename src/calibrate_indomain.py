"""In-distribution calibration for the final 5-fold model.

Reads the TTA probabilities saved by `evaluate_torch.py --tta --save-probs --tag cal`
for the five `efficientnet_b0_fold*_cwls` runs and reports ECE / MCE / Brier / NLL,
per fold and pooled over all 4,188 held-out predictions.

This exists so the key-results table can fill the in-distribution calibration cell
instead of leaving it "—". Same 15-bin definition as `evaluate_external.py`, so the
lab and field numbers in the paper are directly comparable.

Usage:
    python src/calibrate_indomain.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_BINS = 15
CLASS_MAP = json.loads((ROOT / "data" / "class_map.json").read_text(encoding="utf-8"))
NAMES = [CLASS_MAP[str(i)] for i in range(4)]
RUNS = [ROOT / "experiments" / "runs" / f"efficientnet_b0_fold{k}_cwls" for k in range(5)]


def ece_mce(probs: np.ndarray, y_true: np.ndarray, n_bins: int = N_BINS):
    confidence = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(y_true)
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
        ece += (count / n) * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def main() -> None:
    per_fold = []
    all_probs, all_true = [], []
    for k, run in enumerate(RUNS):
        path = run / "probs_cal.npz"
        if not path.exists():
            raise SystemExit(
                f"missing {path}. Run: python src/evaluate_torch.py "
                f"--model experiments/runs/efficientnet_b0_fold{k}_cwls/best.pt "
                f"--split data/splits/split_fold_{k}.csv --tta --save-probs --tag cal"
            )
        data = np.load(path)
        probs = data["probs"]
        y_true = data["labels"]
        assert list(data["class_order"]) == NAMES
        assert np.array_equal(np.sort(np.unique(y_true)), np.arange(4))
        ece, mce = ece_mce(probs, y_true)
        logp = np.log(np.clip(probs, 1e-12, 1.0))
        nll = float(-logp[np.arange(len(y_true)), y_true].mean())
        onehot = np.eye(probs.shape[1])[y_true]
        brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        acc = float((probs.argmax(axis=1) == y_true).mean())
        per_fold.append(
            {
                "fold": k,
                "n": int(len(y_true)),
                "accuracy": acc,
                "ece": ece,
                "mce": mce,
                "brier": brier,
                "nll": nll,
            }
        )
        all_probs.append(probs)
        all_true.append(y_true)
        print(f"fold {k}: n={len(y_true)} acc={acc:.4f} ece={ece:.4f} mce={mce:.4f} nll={nll:.4f}")

    probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_true)
    ece, mce = ece_mce(probs, y_true)
    onehot = np.eye(probs.shape[1])[y_true]
    pooled = {
        "n": int(len(y_true)),
        "accuracy": float((probs.argmax(axis=1) == y_true).mean()),
        "ece": ece,
        "mce": mce,
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
        "nll": float(-np.log(np.clip(probs, 1e-12, 1.0))[np.arange(len(y_true)), y_true].mean()),
    }
    eces = np.array([f["ece"] for f in per_fold])
    mcps = np.array([f["mce"] for f in per_fold])
    summary = {
        "protocol": "efficientnet_b0, 224 px, cwls + label smoothing 0.1, 4-view TTA",
        "bins": N_BINS,
        "per_fold": per_fold,
        "pooled": pooled,
        "ece_mean_pm_sd": [float(eces.mean()), float(eces.std(ddof=1))],
        "mce_mean_pm_sd": [float(mcps.mean()), float(mcps.std(ddof=1))],
    }
    out = ROOT / "docs" / "results" / "indomain_calibration.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\npooled: n={pooled['n']} acc={pooled['accuracy']:.4f} "
        f"ece={pooled['ece']:.4f} mce={pooled['mce']:.4f} "
        f"brier={pooled['brier']:.4f} nll={pooled['nll']:.4f}"
    )
    print(f"per-fold ECE: {eces.mean() * 100:.2f} ± {eces.std(ddof=1) * 100:.2f} pp")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
