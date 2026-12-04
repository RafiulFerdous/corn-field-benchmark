"""Detect near-duplicate images with perceptual hashes and assign group IDs.

Why: random train/test splits on plant datasets leak near-duplicates and inflate accuracy.
Every image in a duplicate cluster gets the same group_id, so splits can keep them together.

Usage:
    python src/dedup.py --threshold 5

Output: data/groups.csv (file_id, phash, group_id)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def phash(path: Path, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f"Cannot read image: {path}")
    size = hash_size * highfreq_factor
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(im))[:hash_size, :hash_size]
    med = np.median(dct[1:])
    return "".join("1" if v > med else "0" for v in dct.flatten())


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=10, help="Max Hamming distance for duplicates")
    parser.add_argument("--manifest", default="data/manifest.csv")
    args = parser.parse_args()

    df = pd.read_csv(ROOT / args.manifest)
    hashes = []
    for rel in df["relative_path"]:
        hashes.append(phash(ROOT / rel))

    n = len(hashes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Bucket by first 2 bits to avoid O(n^2) comparisons, then compare all pairs
    buckets: dict[str, list[int]] = {}
    for i, h in enumerate(hashes):
        buckets.setdefault(h[:4], []).append(i)

    pairs = 0
    for ids in buckets.values():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                if hamming(hashes[i], hashes[j]) <= args.threshold:
                    union(i, j)
                    pairs += 1

    groups = [find(i) for i in range(n)]
    unique = {g: k for k, g in enumerate(sorted(set(groups)))}
    out = pd.DataFrame(
        {
            "file_id": df["file_id"],
            "phash": hashes,
            "group_id": [unique[g] for g in groups],
        }
    )
    target = ROOT / "data" / "groups.csv"
    out.to_csv(target, index=False)

    sizes = out["group_id"].value_counts()
    print(f"Images: {n} | duplicate pairs: {pairs} | unique groups: {len(sizes)}")
    print(f"Groups with >1 image: {(sizes > 1).sum()} | largest group: {sizes.max()}")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
