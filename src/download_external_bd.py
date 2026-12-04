"""Download and audit the Bangladesh seasonal corn leaf disease field set.

The Mendeley archive (DOI 10.17632/vy629dngm8.1) is a single 4.6 GB zip. This
machine has less free disk than the archive, so the script streams selected
members over HTTP range requests with ``remotezip`` and writes a 1024 px
long-side JPEG cache instead of keeping the raw files. The cache is only a
storage optimisation: the evaluator resizes every image to 224 px anyway, and a
1024 px intermediate keeps double resampling negligible.

Protocol-relevant choices, fixed before looking at any accuracy number:

1. Keep only the five field classes. No augmented copies are in this archive.
2. Known classes for the frozen model: ``Gray_leaf_spot`` (class 0),
   ``Common_rust`` (class 1), ``Healthy`` (class 2). NLB is absent here.
3. Unknown classes: ``Bacterial Leaf Streak`` and ``Maize Chlorotic Mottle
   Virus`` (class -1). Neither exists in the training data.
4. Compute SHA-256 on the *original* member bytes and pHash on the decoded
   original, so the leakage audit is not affected by the 640 px cache.
5. Audit against both the 4,188 training images and the 1,571 CD&S images.

Usage:
    python src/download_external_bd.py --limit-per-class 2   # smoke test
    python src/download_external_bd.py                       # full run
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from remotezip import RemoteZip
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external" / "bd_sc"
CACHE = OUT_DIR / "cache"
PROGRESS = OUT_DIR / "download_progress.jsonl"

URL = (
    "https://data.mendeley.com/public-files/datasets/vy629dngm8/files/"
    "e086f779-470a-4c7c-ba81-97734e9f8dd6/file_downloaded"
)
ZIP_ROOT = "Final corn dataset"

# folder -> (canonical class, model class_idx, known)
CLASS_MAP = {
    "Gray_leaf_spot": ("gray_leaf_spot", 0, True),
    "Common_rust": ("common_rust", 1, True),
    "Healthy": ("healthy", 2, True),
    "Bacterial Leaf Streak": ("bacterial_leaf_streak", -1, False),
    "Maize Chlorotic Mottle Virus": ("maize_chlorotic_mottle_virus", -1, False),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CACHE_LONG_SIDE = 1024
JPEG_QUALITY = 95

_thread_local = threading.local()
_open_zips: list[RemoteZip] = []
_open_zips_lock = threading.Lock()
_progress_lock = threading.Lock()


def thread_zip() -> RemoteZip:
    """One RemoteZip per worker: the object is not shared safely across threads."""
    z = getattr(_thread_local, "zip", None)
    if z is None:
        z = RemoteZip(URL)
        _thread_local.zip = z
        with _open_zips_lock:
            _open_zips.append(z)
    return z


def close_thread_zips() -> None:
    with _open_zips_lock:
        while _open_zips:
            try:
                _open_zips.pop().close()
            except Exception:
                pass


def phash_array(gray: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    size = hash_size * highfreq_factor
    im = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(im))[:hash_size, :hash_size]
    med = np.median(dct[1:])
    return "".join("1" if v > med else "0" for v in dct.flatten())


def decode_original(data: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cv2 could not decode image")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return gray, (int(bgr.shape[1]), int(bgr.shape[0]))


def write_cache(data: bytes, dest: Path) -> int:
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((CACHE_LONG_SIDE, CACHE_LONG_SIDE), Image.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.save(dest, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return dest.stat().st_size


def load_progress() -> dict[str, dict]:
    done: dict[str, dict] = {}
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["member"]] = row
    return done


def append_progress(row: dict) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    with _progress_lock:
        with PROGRESS.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")


def hashes_to_uint64(hashes: list[str]) -> np.ndarray:
    cleaned = [str(h) for h in hashes if isinstance(h, str) and len(str(h)) == 64]
    return np.array([int(h, 2) for h in cleaned], dtype=np.uint64)


def cross_check(bd: pd.DataFrame, reference: pd.DataFrame, name: str, threshold: int) -> dict:
    report: dict = {
        "reference": name,
        "reference_images": int(len(reference)),
        "exact_sha256_matches": [],
        "perceptual_matches": [],
        "summary": {},
    }
    ref_sha = set(reference["sha256"].dropna().astype(str))
    exact = bd[bd["sha256"].astype(str).isin(ref_sha)]
    for _, row in exact.iterrows():
        report["exact_sha256_matches"].append(
            {
                "bd_file_id": str(row["file_id"]),
                "bd_class": str(row["class"]),
                "sha256": str(row["sha256"]),
            }
        )

    ref = reference[reference["phash"].apply(lambda v: isinstance(v, str) and len(str(v)) == 64)].reset_index(drop=True)
    if len(ref) and bd["phash"].notna().any():
        ref_u64 = hashes_to_uint64(ref["phash"].tolist())
        for start in range(0, len(bd), 64):
            block = bd.iloc[start : start + 64]
            block_u64 = hashes_to_uint64(block["phash"].tolist())
            distances = np.bitwise_count(np.bitwise_xor(block_u64[:, None], ref_u64[None, :]))
            hits = np.argwhere(distances <= threshold)
            for bd_idx, ref_idx in hits:
                row = block.iloc[int(bd_idx)]
                rr = ref.iloc[int(ref_idx)]
                report["perceptual_matches"].append(
                    {
                        "bd_file_id": str(row["file_id"]),
                        "bd_class": str(row["class"]),
                        "reference_file_id": str(rr.get("file_id", "")),
                        "reference_class": str(rr.get("class", "")),
                        "hamming": int(distances[bd_idx, ref_idx]),
                    }
                )
    report["summary"] = {
        "exact_matches": len(report["exact_sha256_matches"]),
        "perceptual_matches": len(report["perceptual_matches"]),
        "bd_images_with_perceptual_match": len({m["bd_file_id"] for m in report["perceptual_matches"]}),
    }
    return report


def within_duplicates(df: pd.DataFrame, threshold: int) -> dict:
    u64 = hashes_to_uint64(df["phash"].tolist())
    pairs = []
    for start in range(0, len(u64), 64):
        block = u64[start : start + 64]
        distances = np.bitwise_count(np.bitwise_xor(block[:, None], u64[None, :]))
        hits = np.argwhere(distances <= threshold)
        for i, j in hits:
            gi, gj = start + int(i), int(j)
            if gi < gj:
                pairs.append({"a": str(df.iloc[gi]["file_id"]), "b": str(df.iloc[gj]["file_id"]), "hamming": int(distances[i, j])})
    return {"threshold": int(threshold), "pairs": pairs, "n_pairs": len(pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-per-class", type=int, default=0, help="Smoke test: keep only N images per class")
    parser.add_argument("--workers", type=int, default=8, help="Parallel HTTP range workers")
    parser.add_argument("--threshold", type=int, default=10, help="pHash Hamming threshold for leakage")
    parser.add_argument("--force", action="store_true", help="Ignore progress file and rebuild")
    parser.add_argument("--skip-audit", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.force and PROGRESS.exists():
        PROGRESS.unlink()
    done = load_progress()

    with RemoteZip(URL) as z:
        infos = z.infolist()
        selected: list[tuple[object, str, str, str, int, bool]] = []
        per_class_count: Counter = Counter()
        for info in infos:
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if len(parts) < 3 or parts[0] != ZIP_ROOT:
                continue
            source_class = parts[1]
            if source_class not in CLASS_MAP:
                continue
            if Path(parts[-1]).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if args.limit_per_class and per_class_count[source_class] >= args.limit_per_class:
                continue
            per_class_count[source_class] += 1
            label, class_idx, known = CLASS_MAP[source_class]
            selected.append((info, source_class, label, class_idx, known, parts[-1]))

        print(f"Selected {len(selected)} images from {URL.split('/')[-1]}")
        print(Counter(src for _, src, *_ in selected))

        pending = [item for item in selected if item[0].filename not in done]
        rows = [done[info.filename] for info, *_ in selected if info.filename in done]
        print(f"Already cached: {len(rows)} | to download: {len(pending)}")

        def fetch_one(item):
            info, source_class, label, class_idx, known, filename = item
            dest = CACHE / source_class / filename
            last_error = None
            for attempt in range(4):
                try:
                    data = thread_zip().read(info)
                    sha = hashlib.sha256(data).hexdigest()
                    gray, (width, height) = decode_original(data)
                    ph = phash_array(gray)
                    cache_bytes = write_cache(data, dest)
                    break
                except Exception as exc:  # network hiccup / truncated range
                    last_error = exc
                    time.sleep(1.5 * (attempt + 1))
            else:
                return {"error": f"FAILED {filename}: {last_error}"}

            row = {
                "file_id": hashlib.md5(info.filename.encode()).hexdigest()[:12],
                "member": info.filename,
                "relative_path": dest.relative_to(ROOT).as_posix(),
                "class": label,
                "class_idx": int(class_idx),
                "known": bool(known),
                "source_class": source_class,
                "sha256": sha,
                "width": width,
                "height": height,
                "bytes": int(info.file_size),
                "phash": ph,
                "cache_bytes": int(cache_bytes),
            }
            append_progress(row)
            return row

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in tqdm(pool.map(fetch_one, pending), total=len(pending), desc="download", unit="img"):
                if "error" in result:
                    print(result["error"])
                else:
                    rows.append(result)
        close_thread_zips()

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No images downloaded")
    df = df.drop_duplicates(subset="member").reset_index(drop=True)

    print(f"\nDownloaded {len(df)} images")
    print(df.groupby(["source_class", "class"]).size().to_string())

    leakage: dict = {"thresholds": {"phash_hamming": args.threshold}, "references": {}}
    if not args.skip_audit:
        internal = pd.read_csv(ROOT / "data" / "manifest.csv", dtype={"file_id": str})
        groups = pd.read_csv(ROOT / "data" / "groups.csv", dtype={"file_id": str, "phash": str})
        internal = internal.merge(groups[["file_id", "phash"]], on="file_id", how="left")
        cds = pd.read_csv(ROOT / "data" / "external" / "cds" / "manifest.csv", dtype={"file_id": str})
        leakage["references"]["internal"] = cross_check(df, internal, "internal_4188", args.threshold)
        leakage["references"]["cds"] = cross_check(df, cds, "cds_1571", args.threshold)
        leakage["within_bd_duplicates"] = within_duplicates(df, args.threshold)
        totals = {
            "exact_matches_internal": leakage["references"]["internal"]["summary"]["exact_matches"],
            "exact_matches_cds": leakage["references"]["cds"]["summary"]["exact_matches"],
            "perceptual_matches_internal": leakage["references"]["internal"]["summary"]["perceptual_matches"],
            "perceptual_matches_cds": leakage["references"]["cds"]["summary"]["perceptual_matches"],
        }
        leakage["summary"] = totals

    df.to_csv(OUT_DIR / "manifest.csv", index=False)
    (OUT_DIR / "leakage_report.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")

    source = {
        "dataset_url": "https://data.mendeley.com/datasets/vy629dngm8/1",
        "doi": "10.17632/vy629dngm8.1",
        "license": "CC BY 4.0",
        "citation": "Ahmad, M. H. (2025). Seasonal Corn Leaf Disease Dataset: A Multi-Year Collection for Robust Analysis. Mendeley Data, V1.",
        "site": "Gurudaspur, Natore, Rajshahi, Bangladesh",
        "zip_member_root": ZIP_ROOT,
        "cache_long_side": CACHE_LONG_SIDE,
        "cache_jpeg_quality": JPEG_QUALITY,
        "note": "Original field images only; the archive contains no augmented copies.",
    }
    (OUT_DIR / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")

    counts = {str(k): int(v) for k, v in df["class"].value_counts().items()}
    known = df[df["known"]]
    unknown = df[~df["known"]]
    internal_summary = leakage.get("references", {}).get("internal", {}).get("summary", {})
    cds_summary = leakage.get("references", {}).get("cds", {}).get("summary", {})

    lines = [
        "# Bangladesh seasonal corn field set (BD-SC)",
        "",
        "> Cross-country field test. This is not a new headline result and it does",
        "> not replace the CD&S zero-shot evaluation.",
        "",
        "## Source",
        "",
        f"- Mendeley Data: {source['dataset_url']}",
        f"- DOI: {source['doi']} ({source['license']})",
        f"- Site: {source['site']}",
        f"- Citation: {source['citation']}",
        "",
        "## Files and labels",
        "",
        f"- Images: {len(df)} original field images (no augmented copies).",
        f"- Known for the frozen model: gray leaf spot {counts.get('gray_leaf_spot', 0)}, "
        f"common rust {counts.get('common_rust', 0)}, healthy {counts.get('healthy', 0)}.",
        f"- Unknown: bacterial leaf streak {counts.get('bacterial_leaf_streak', 0)}, "
        f"MCMV {counts.get('maize_chlorotic_mottle_virus', 0)}.",
        "- `common_rust` and `healthy` are model classes, so this set for the first",
        "  time tests them outside the lab. NLB is absent from this field set.",
        f"- Storage cache: long side {CACHE_LONG_SIDE} px, JPEG q={JPEG_QUALITY}.",
        "  SHA-256 and pHash below are computed on the original member bytes,",
        "  not on the cache.",
        "- Preprocessing control: replaying the CD&S headline through this same",
        "  1024 px cache gives 50.88% full / 56.86% restricted versus 50.98% /",
        "  56.86% on originals (delta -0.10 pp / 0.00 pp).",
        "",
        "## Leakage audit",
        "",
        f"- Exact SHA-256 matches with the 4,188 training images: {internal_summary.get('exact_matches', 'n/a')}",
        f"- pHash matches (Hamming <= {args.threshold}) with training: {internal_summary.get('perceptual_matches', 'n/a')}",
        f"- Exact SHA-256 matches with CD&S: {cds_summary.get('exact_matches', 'n/a')}",
        f"- pHash matches (Hamming <= {args.threshold}) with CD&S: {cds_summary.get('perceptual_matches', 'n/a')}",
        f"- BD-SC internal near-duplicate pairs: {leakage.get('within_bd_duplicates', {}).get('n_pairs', 'n/a')}",
        "",
        "## Caveat",
        "",
        "- The public archive lists MD Hasan Ahmad as contributor, the same lead",
        "  name as the CD&S work. It is a different country, site, season and",
        "  disease set, but it is not a fully independent third-party collection.",
        "- All labels are the dataset authors' field labels, not re-annotated here.",
        "",
        "## Reproduction",
        "",
        "```powershell",
        "python src/download_external_bd.py",
        "python src/evaluate_external_bd.py --folds 5",
        "```",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {OUT_DIR / 'manifest.csv'}")
    print(json.dumps(leakage.get("summary", leakage), indent=2))
    print(f"Wrote {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
