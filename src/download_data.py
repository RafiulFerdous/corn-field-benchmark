"""Download the public Kaggle corn/maize leaf disease dataset.

Usage:
    python src/download_data.py --dest data/raw/corn_kaggle

Dataset: https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset
No Kaggle API token is needed for this public dataset (kagglehub handles it).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import kagglehub

DATASET = "smaranjitghose/corn-or-maize-leaf-disease-dataset"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data/raw/corn_kaggle", help="Destination folder")
    args = parser.parse_args()

    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    cached = Path(kagglehub.dataset_download(DATASET))
    source = cached / "data"
    if not source.exists():
        source = cached

    copied = 0
    for class_dir in sorted(source.iterdir()):
        if not class_dir.is_dir():
            continue
        target = dest / class_dir.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(class_dir, target)
        n = sum(1 for _ in target.iterdir() if _.is_file())
        copied += n
        print(f"{class_dir.name}: {n} images")

    print(f"Done. {copied} images copied to {dest}")


if __name__ == "__main__":
    main()
