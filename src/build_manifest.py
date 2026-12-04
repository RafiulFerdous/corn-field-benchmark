"""Build a data manifest with hashes, labels, and image sizes.

Usage:
    python src/build_manifest.py

Outputs:
    data/manifest.csv       file_id, relative_path, class, class_idx, sha256, width, height, bytes
    data/class_map.json     index -> class name (stable label ordering)
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "corn_kaggle"

# Kaggle folder name -> canonical class name used in the project
FOLDER_TO_CLASS = {
    "Blight": "northern_leaf_blight",
    "Common_Rust": "common_rust",
    "Gray_Leaf_Spot": "gray_leaf_spot",
    "Healthy": "healthy",
}

CLASS_MAP = {
    "0": "gray_leaf_spot",
    "1": "common_rust",
    "2": "healthy",
    "3": "northern_leaf_blight",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for class_dir in sorted(RAW.iterdir()):
        if not class_dir.is_dir():
            continue
        label = FOLDER_TO_CLASS.get(class_dir.name, class_dir.name.lower())
        idx = next(k for k, v in CLASS_MAP.items() if v == label)
        for image in sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            with Image.open(image) as im:
                width, height = im.size
            rows.append(
                {
                    "file_id": hashlib.md5(str(image.relative_to(RAW)).encode()).hexdigest()[:12],
                    "relative_path": str(image.relative_to(ROOT)),
                    "class": label,
                    "class_idx": int(idx),
                    "sha256": sha256(image),
                    "width": width,
                    "height": height,
                    "bytes": image.stat().st_size,
                }
            )

    out = ROOT / "data" / "manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file_id", "relative_path", "class", "class_idx", "sha256", "width", "height", "bytes"])
        writer.writeheader()
        writer.writerows(rows)

    (ROOT / "data" / "class_map.json").write_text(json.dumps(CLASS_MAP, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(rows)} rows to {out}")
    for cls in sorted({r["class"] for r in rows}):
        print(f"  {cls}: {sum(r['class'] == cls for r in rows)}")


if __name__ == "__main__":
    main()
