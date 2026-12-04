"""Run 3 models x 5 grouped folds, then aggregate test metrics.

Reuses the fold-0 runs already in experiments/runs/ when --skip-existing is set.

Usage:
    python src/run_all_folds.py --skip-existing
    python src/run_all_folds.py                # re-train everything from scratch

Outputs:
    docs/results/cross_validation_folds.csv
    docs/results/cross_validation_summary.csv
    docs/results/cross_validation_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIGS = ["baseline_cnn.yaml", "efficientnet_b0.yaml", "mobilenetv3.yaml"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-existing", action="store_true", help="reuse completed checkpoints + metrics")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--configs", nargs="+", default=BASE_CONFIGS, help="base config files to run")
    parser.add_argument("--init-template", help="checkpoint template for warm-start, e.g. "
                        "experiments/runs/efficientnet_b0_fold{fold}_cwls/best.pt")
    parser.add_argument("--only", nargs="+", help="only these models, e.g. efficientnet_b0")
    parser.add_argument("--run-suffix", default="", help="appended to run_name, e.g. _cwls")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set class_weights=true --set label_smoothing=0.1")
    parser.add_argument("--out-tag", default="", help="suffix for summary files, e.g. _cwls")
    args = parser.parse_args()

    train_script = ROOT / "src" / "train_torch.py"
    eval_script = ROOT / "src" / "evaluate_torch.py"
    cfg_dir = ROOT / "experiments" / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for base_name in args.configs:
        base = yaml.safe_load((ROOT / "configs" / base_name).read_text(encoding="utf-8"))
        # Keep the same run-name prefix as the base config so fold-0 runs are reusable,
        # e.g. efficientnet_b0_fold0 (not efficientnetb0_fold0).
        label = base.get("run_name", base["model"]).rsplit("_fold", 1)[0]
        if args.only and label not in args.only and base_name not in args.only and base["model"] not in args.only:
            continue

        for fold in range(args.folds):
            cfg = dict(base)
            cfg["split"] = f"data/splits/split_fold_{fold}.csv"
            cfg["run_name"] = f"{label}_fold{fold}{args.run_suffix}"
            if args.init_template:
                init_path = args.init_template.format(fold=fold)
                if not (ROOT / init_path).exists():
                    raise SystemExit(f"Warm-start checkpoint missing: {init_path}")
                cfg["init_checkpoint"] = init_path
            for item in args.set:
                key, _, value = item.partition("=")
                if not key or not _:
                    raise SystemExit(f"Bad --set value: {item!r} (expected KEY=VALUE)")
                cfg[key] = yaml.safe_load(value)
            cfg_path = cfg_dir / f"{label}_fold{fold}{args.run_suffix}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            ckpt = ROOT / cfg["output_dir"] / cfg["run_name"] / "best.pt"
            metrics_path = ROOT / "docs" / "results" / f"{cfg['run_name']}_best_metrics.json"

            if args.skip_existing and ckpt.exists() and metrics_path.exists():
                print(f"[skip] {label} fold {fold}: already trained and evaluated", flush=True)
            else:
                print(f"\n>>> TRAIN {label} | fold {fold} <<<", flush=True)
                subprocess.run(
                    [sys.executable, str(train_script), "--config", str(cfg_path.relative_to(ROOT))],
                    cwd=ROOT,
                    check=True,
                )
                print(f">>> EVALUATE {label} | fold {fold} <<<", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(eval_script),
                        "--model",
                        str(ckpt.relative_to(ROOT)),
                        "--split",
                        cfg["split"],
                    ],
                    cwd=ROOT,
                    check=True,
                )

            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            best_epoch = None
            final_csv = ckpt.parent / "final_metrics.csv"
            if final_csv.exists():
                with final_csv.open(newline="", encoding="utf-8") as f:
                    for record in csv.DictReader(f):
                        if record["metric"] == "best_epoch":
                            best_epoch = int(record["value"])
            rows.append(
                {
                    "model": label,
                    "fold": fold,
                    "n_test": metrics["n_images"],
                    "accuracy": metrics["accuracy"],
                    "ci_low": metrics["accuracy_ci95"][0],
                    "ci_high": metrics["accuracy_ci95"][1],
                    "macro_f1": metrics["macro_f1"],
                    "best_epoch": best_epoch,
                }
            )

    try:
        from scipy import stats

        t_crit = float(stats.t.ppf(0.975, args.folds - 1))
    except Exception:  # scipy not installed -> normal approximation
        t_crit = 1.96

    summary = []
    for model_name in dict.fromkeys(row["model"] for row in rows):
        subset = [row for row in rows if row["model"] == model_name]
        accs = [row["accuracy"] for row in subset]
        f1s = [row["macro_f1"] for row in subset]
        mean_acc = statistics.mean(accs)
        std_acc = statistics.stdev(accs) if len(accs) > 1 else 0.0
        sem = std_acc / math.sqrt(len(accs))
        summary.append(
            {
                "model": model_name,
                "folds": len(subset),
                "n_tested": sum(row["n_test"] for row in subset),
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "ci95_mean_low": max(0.0, mean_acc - t_crit * sem),
                "ci95_mean_high": min(1.0, mean_acc + t_crit * sem),
                "mean_macro_f1": statistics.mean(f1s),
                "std_macro_f1": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
            }
        )

    results_dir = ROOT / "docs" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(path: Path, records: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    stem = f"cross_validation{args.out_tag}"
    write_csv(results_dir / f"{stem}_folds.csv", rows)
    write_csv(results_dir / f"{stem}_summary.csv", summary)
    (results_dir / f"{stem}_summary.json").write_text(
        json.dumps({"per_fold": rows, "summary": summary}, indent=2), encoding="utf-8"
    )

    print("\n=== 5-fold cross-validation summary (test splits) ===")
    for item in summary:
        print(
            f"{item['model']:<20} accuracy = {item['mean_accuracy']:.4f} +/- {item['std_accuracy']:.4f} "
            f"(95% CI of mean {item['ci95_mean_low']:.4f}-{item['ci95_mean_high']:.4f}) | "
            f"macro F1 = {item['mean_macro_f1']:.4f} +/- {item['std_macro_f1']:.4f}"
        )
    summary_csv = results_dir / f"{stem}_summary.csv"
    print(f"\nWrote {summary_csv}")


if __name__ == "__main__":
    main()
