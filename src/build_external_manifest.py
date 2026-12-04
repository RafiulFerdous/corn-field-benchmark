"""Build a leakage-audited manifest for the CD&S external test set.

The manifest is compatible with ``src/train_torch.py:LeafDataset``
(``relative_path`` + ``class_idx``), so the frozen models can be evaluated
without duplicating transform code.

Label mapping
-------------
CD&S folder     canonical label              model class_idx   role
gls             gray_leaf_spot               0                 known
nlb             northern_leaf_blight         3                 known
nls             northern_leaf_spot           -1                unknown (open-set)

The CD&S dataset has no ``common_rust`` or ``healthy`` images. Those two model
classes are therefore never correct on this test set; this is intentional and is
reported separately from the restricted two-class accuracy.

Usage:
    python src/build_external_manifest.py
    python src/build_external_manifest.py --threshold 10 --skip-phash-check

Outputs:
    data/external/cds/manifest.csv
    data/external/cds/leakage_report.json
    data/external/cds/README.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dedup import phash

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "cds" / "raw" / "Dataset_Original"
OUT_DIR = ROOT / "data" / "external" / "cds"
TRAIN_MANIFEST = ROOT / "data" / "manifest.csv"
TRAIN_GROUPS = ROOT / "data" / "groups.csv"

CLASS_MAP = {
    "gls": ("gray_leaf_spot", 0, True),
    "nlb": ("northern_leaf_blight", 3, True),
    "nls": ("northern_leaf_spot", -1, False),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hashes_to_uint64(hashes: list[str]) -> np.ndarray:
    cleaned = [str(h) for h in hashes if isinstance(h, str) and len(str(h)) == 64]
    return np.array([int(h, 2) for h in cleaned], dtype=np.uint64)


def cross_check(external: pd.DataFrame, threshold: int, train_threshold: int = 10) -> dict:
    """Check exact SHA-256 and perceptual-hash collisions against the training set."""
    train = pd.read_csv(TRAIN_MANIFEST, dtype={"file_id": str})
    groups = pd.read_csv(TRAIN_GROUPS, dtype={"file_id": str, "phash": str})
    train = train.merge(groups[["file_id", "phash", "group_id"]], on="file_id", how="left")

    report: dict = {
        "training_images": int(len(train)),
        "external_images": int(len(external)),
        "exact_sha256_matches": [],
        "perceptual_matches": [],
        "thresholds": {"phash_hamming": int(threshold), "training_phash_hamming": int(train_threshold)},
        "summary": {},
    }

    ext_sha = set(external["sha256"].dropna())
    exact = train[train["sha256"].isin(ext_sha)]
    if len(exact):
        ext_by_sha = external.set_index("sha256")
        for _, row in exact.iterrows():
            match = ext_by_sha.loc[row["sha256"]]
            if isinstance(match, pd.DataFrame):
                match = match.iloc[0]
            report["exact_sha256_matches"].append(
                {
                    "external_file_id": str(match["file_id"]),
                    "external_path": str(match["relative_path"]),
                    "training_file_id": str(row["file_id"]),
                    "training_path": str(row["relative_path"]),
                    "sha256": str(row["sha256"]),
                }
            )

    train_hashes = train["phash"].tolist()
    valid_train = train["phash"].apply(lambda v: isinstance(v, str) and len(v) == 64)
    if valid_train.any() and external["phash"].notna().any():
        train_u64 = hashes_to_uint64(train_hashes)
        ext_rows = external[external["phash"].notna()].reset_index(drop=True)
        ext_u64 = hashes_to_uint64(ext_rows["phash"].tolist())
        train_meta = train[valid_train].reset_index(drop=True)

        chunk = 64
        for start in range(0, len(ext_u64), chunk):
            block = ext_u64[start : start + chunk]
            distances = np.bitwise_count(np.bitwise_xor(block[:, None], train_u64[None, :]))
            hits = np.argwhere(distances <= threshold)
            for ext_idx, train_idx in hits:
                global_ext = start + int(ext_idx)
                er = ext_rows.iloc[global_ext]
                tr = train_meta.iloc[int(train_idx)]
                report["perceptual_matches"].append(
                    {
                        "external_file_id": str(er["file_id"]),
                        "external_path": str(er["relative_path"]),
                        "external_class": str(er["class"]),
                        "training_file_id": str(tr["file_id"]),
                        "training_path": str(tr["relative_path"]),
                        "training_class": str(tr["class"]),
                        "hamming": int(distances[ext_idx, train_idx]),
                    }
                )

    report["summary"] = {
        "exact_matches": len(report["exact_sha256_matches"]),
        "perceptual_matches": len(report["perceptual_matches"]),
        "external_images_with_perceptual_match": len({m["external_file_id"] for m in report["perceptual_matches"]}),
        "training_images": int(len(train)),
    }
    return report


def duplicate_groups_within(external: pd.DataFrame, threshold: int) -> dict:
    """Count near-duplicate pairs inside CD&S (for transparency, not leakage)."""
    hashes = external["phash"].tolist()
    u64 = hashes_to_uint64(hashes)
    pairs = []
    for start in range(0, len(u64), 64):
        block = u64[start : start + 64]
        distances = np.bitwise_count(np.bitwise_xor(block[:, None], u64[None, :]))
        hits = np.argwhere(distances <= threshold)
        for i, j in hits:
            gi = start + int(i)
            gj = int(j)
            if gi < gj:
                pairs.append({"a": str(external.iloc[gi]["file_id"]), "b": str(external.iloc[gj]["file_id"]), "hamming": int(distances[i, j])})
    return {"threshold": int(threshold), "pairs": pairs, "n_pairs": len(pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=8, help="pHash Hamming threshold for external-vs-training matches")
    parser.add_argument("--train-threshold", type=int, default=10, help="Threshold used to audit the original training set")
    parser.add_argument("--skip-phash-check", action="store_true")
    args = parser.parse_args()

    if not RAW.exists():
        raise SystemExit(f"Raw CD&S folder not found: {RAW}\nRun: python src/download_external.py")

    rows = []
    for split_dir in sorted(RAW.iterdir()):
        if not split_dir.is_dir():
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            key = class_dir.name.lower()
            if key not in CLASS_MAP:
                print(f"WARNING: skipping unknown folder {class_dir}")
                continue
            label, class_idx, known = CLASS_MAP[key]
            for image in sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
                rel = image.relative_to(ROOT).as_posix()
                with Image.open(image) as im:
                    width, height = im.size
                rows.append(
                    {
                        "file_id": hashlib.md5(rel.encode()).hexdigest()[:12],
                        "relative_path": rel,
                        "class": label,
                        "class_idx": int(class_idx),
                        "known": bool(known),
                        "source_class": key,
                        "cds_split": split_dir.name,
                        "sha256": sha256_of(image),
                        "width": int(width),
                        "height": int(height),
                        "bytes": int(image.stat().st_size),
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No images found under {RAW}")

    print(f"Found {len(df)} images")
    print(df.groupby(["cds_split", "source_class"]).size().to_string())

    if not args.skip_phash_check:
        print("Computing perceptual hashes ...")
        df["phash"] = [phash(ROOT / rel) for rel in df["relative_path"]]
        print("Auditing against the training manifest ...")
        leakage = cross_check(df, threshold=args.threshold, train_threshold=args.train_threshold)
        leakage["within_external_duplicates"] = duplicate_groups_within(df, threshold=args.threshold)
    else:
        df["phash"] = ""
        leakage = {"skipped": True}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.csv"
    df.to_csv(manifest_path, index=False)
    (OUT_DIR / "leakage_report.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")

    counts = {str(k): int(v) for k, v in df["class"].value_counts().items()}
    source = {}
    source_path = OUT_DIR / "source.json"
    if source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))

    lines = [
        "# CD&S external test set",
        "",
        "Independent field images from Purdue University's Agronomy Center for",
        "Research and Education (ACRE), collected in July 2020 with a handheld phone.",
        "",
        "## Source",
        "",
        f"- OSF: {source.get('dataset_url', 'https://osf.io/s6ru5/')}",
        f"- Paper: {source.get('paper', 'https://arxiv.org/abs/2110.12084')}",
        f"- Citation: {source.get('citation', 'Ahmad et al. (2021), arXiv:2110.12084')}",
        f"- License: {source.get('license_note', 'Not explicitly stated on OSF; cite the authors and verify terms before redistribution.')}",
        "",
        "## Files and labels",
        "",
        f"- Images: {len(df)} (raw field images only; augmented backgrounds excluded)",
        f"- Classes: GLS {counts.get('gray_leaf_spot', 0)}, NLB {counts.get('northern_leaf_blight', 0)}, "
        f"NLS {counts.get('northern_leaf_spot', 0)}",
        "- Mapping: `gls` -> `gray_leaf_spot` (class 0), `nlb` -> `northern_leaf_blight` (class 3),",
        "  `nls` -> `northern_leaf_spot` (class -1, unknown/open-set).",
        "- The model has four classes; CD&S contains no `common_rust` or `healthy` images.",
        "  A prediction of either class is therefore an error in closed-set evaluation.",
        "- The original CD&S `train` and `test` folders are both used because the model",
        "  is frozen and no CD&S image participates in fitting or model selection.",
        "- The paper reports 1,597 raw images; this public OSF copy contains 1,571.",
        "- A few JPEGs emit libjpeg \"extraneous bytes\" warnings but decode correctly.",
        "",
        "## Leakage audit",
        "",
        f"- Exact SHA-256 matches with the training set: {leakage.get('summary', {}).get('exact_matches', 'n/a')}",
        f"- Perceptual-hash matches (Hamming <= {args.threshold}): {leakage.get('summary', {}).get('perceptual_matches', 'n/a')}",
        f"- CD&S internal near-duplicate pairs (Hamming <= {args.threshold}): {leakage.get('within_external_duplicates', {}).get('n_pairs', 'n/a')}",
        "",
        "See `leakage_report.json` for every match.",
        "",
        "## Reproduction",
        "",
        "```powershell",
        "python src/download_external.py",
        "python src/build_external_manifest.py",
        "python src/evaluate_external.py --folds 5",
        "```",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nWrote {manifest_path}")
    print(json.dumps(leakage.get("summary", leakage), indent=2))
    print(f"Wrote {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
