"""Download the CD&S field-maize dataset from OSF (independent external test set).

CD&S (Corn Disease and Severity) was collected at Purdue University's Agronomy
Center for Research and Education (ACRE) in July 2020 with a handheld phone.
It is *not* part of the Kaggle training source (PlantVillage + PlantDoc), so it
is a leakage-safe external test set.

We download only ``Dataset_Original`` (raw field images):
    train/gls, train/nlb, train/nls
    test/gls,  test/nlb,  test/nls

The original train/test folders are kept as ``cds_split`` metadata; evaluation
uses both, because the models are frozen and no CD&S image is used for fitting.

Usage:
    python src/download_external.py
    python src/download_external.py --dry-run
    python src/download_external.py --include-severity

Outputs:
    data/external/cds/raw/Dataset_Original/...
    data/external/cds/download_manifest.csv
    data/external/cds/source.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import ssl
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_ROOT = "https://api.osf.io/v2/nodes/{node}/files/osfstorage/"
USER_AGENT = "corn-external-validation/1.0 (research; contact: local)"
CITATION = (
    "Ahmad, A., Saraswat, D., El Gamal, A., & Johal, G. (2021). "
    "CD&S Dataset: Handheld Imagery Dataset Acquired Under Field Conditions "
    "for Corn Disease Identification and Severity Estimation. arXiv:2110.12084."
)


def api_get(url: str, retries: int = 6, timeout: int = 90) -> dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ssl.SSLError) as exc:
            last = exc
            wait = min(2 ** attempt, 30)
            print(f"  API retry {attempt + 1}/{retries} in {wait}s: {exc}")
            time.sleep(wait)
    raise RuntimeError(f"OSF API failed: {url}") from last


def list_folder(url: str) -> list[dict]:
    items: list[dict] = []
    next_url: str | None = url
    while next_url:
        if "page%5Bsize%5D" not in next_url and "page[size]" not in next_url:
            separator = "&" if "?" in next_url else "?"
            next_url = f"{next_url}{separator}page%5Bsize%5D=100"
        payload = api_get(next_url)
        items.extend(payload.get("data", []))
        next_url = payload.get("links", {}).get("next")
    return items


def find_child(url: str, name: str) -> str:
    for item in list_folder(url):
        attrs = item["attributes"]
        if attrs["kind"] == "folder" and attrs["name"] == name:
            return item["relationships"]["files"]["links"]["related"]["href"]
    raise SystemExit(f"Folder not found on OSF: {name}")


def collect_files(folder_url: str, prefix: str = "") -> list[dict]:
    files: list[dict] = []
    for item in list_folder(folder_url):
        attrs = item["attributes"]
        rel = f"{prefix}{attrs['name']}"
        if attrs["kind"] == "folder":
            files.extend(
                collect_files(item["relationships"]["files"]["links"]["related"]["href"], rel + "/")
            )
        else:
            files.append({"item": item, "relative_path": rel})
    return files


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, expected_sha: str | None, expected_size: int | None, retries: int = 4) -> str:
    """Download with resume, retry and SHA-256 verification. Returns status string."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        if not expected_sha or sha256_of(dest) == expected_sha:
            return "skipped"

    part = dest.with_suffix(dest.suffix + ".part")
    last: Exception | None = None
    for attempt in range(retries):
        start = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if start:
            headers["Range"] = f"bytes={start}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                # If the server ignored the Range request, restart from scratch.
                mode = "ab" if start and getattr(response, "status", 200) == 206 else "wb"
                if mode == "wb":
                    start = 0
                with part.open(mode) as out:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
        except Exception as exc:  # noqa: BLE001 - retry any network error
            last = exc
            wait = min(2 ** attempt, 20)
            time.sleep(wait)
            continue

        if expected_size is not None and part.stat().st_size != expected_size:
            last = RuntimeError(
                f"size mismatch for {dest}: {part.stat().st_size} != {expected_size}"
            )
            part.unlink(missing_ok=True)
            continue
        if expected_sha:
            actual = sha256_of(part)
            if actual != expected_sha:
                last = RuntimeError(f"SHA-256 mismatch for {dest}: {actual} != {expected_sha}")
                part.unlink(missing_ok=True)
                continue
        part.replace(dest)
        return "downloaded"

    raise RuntimeError(f"download failed after {retries} attempts: {url}") from last


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="s6ru5", help="OSF node id")
    parser.add_argument("--folder", default="Dataset_Original", help="Top-level OSF folder to download")
    parser.add_argument("--dest", default="data/external/cds/raw", help="Destination root")
    parser.add_argument("--include-severity", action="store_true", help="Also download Dataset_Severity (NLS severity only)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel download workers (default 4)")
    parser.add_argument("--dry-run", action="store_true", help="List files without downloading")
    args = parser.parse_args()

    dest_root = (ROOT / args.dest).resolve()
    api_root = API_ROOT.format(node=args.node)
    project = api_get(f"https://api.osf.io/v2/nodes/{args.node}/")
    title = project["data"]["attributes"]["title"]

    folders = [args.folder] + (["Dataset_Severity"] if args.include_severity else [])
    dataset_root = find_child(api_root, "CD&S")
    all_files: list[dict] = []
    for folder_name in folders:
        folder_url = find_child(dataset_root, folder_name)
        files = collect_files(folder_url, prefix=f"{folder_name}/")
        print(f"{folder_name}: {len(files)} files")
        all_files.extend(files)

    if args.dry_run:
        from collections import Counter

        counts = Counter("/".join(f["relative_path"].split("/")[1:-1]) for f in all_files)
        for key, value in sorted(counts.items()):
            print(f"  {key}: {value}")
        total_bytes = sum(int(f["item"]["attributes"].get("size") or 0) for f in all_files)
        print(f"Total: {len(all_files)} files, {total_bytes / 1e9:.2f} GB")
        return

    manifest_path = ROOT / "data" / "external" / "cds" / "download_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    total = len(all_files)
    downloaded = skipped = 0
    completed = 0
    started = time.time()
    lock = threading.Lock()

    def fetch(entry: dict) -> dict:
        item = entry["item"]
        attrs = item["attributes"]
        rel = entry["relative_path"]
        target = dest_root / rel
        hashes = (attrs.get("extra") or {}).get("hashes") or {}
        expected_sha = hashes.get("sha256")
        expected_size = attrs.get("size")
        url = item["links"]["download"]
        try:
            status = download_file(url, target, expected_sha, expected_size)
        except Exception as exc:
            return {
                "relative_path": rel,
                "cds_split": rel.split("/")[1] if len(rel.split("/")) > 2 else "",
                "source_class": rel.split("/")[2] if len(rel.split("/")) > 2 else "",
                "file_name": attrs["name"],
                "sha256": expected_sha or "",
                "size": expected_size or "",
                "osf_url": url,
                "status": "failed",
                "error": str(exc),
            }
        return {
            "relative_path": rel,
            "cds_split": rel.split("/")[1] if len(rel.split("/")) > 2 else "",
            "source_class": rel.split("/")[2] if len(rel.split("/")) > 2 else "",
            "file_name": attrs["name"],
            "sha256": expected_sha or "",
            "size": expected_size or "",
            "osf_url": url,
            "status": status,
            "error": "",
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, entry): entry for entry in all_files}
        for future in as_completed(futures):
            row = future.result()
            with lock:
                completed += 1
                if row["status"] == "downloaded":
                    downloaded += 1
                elif row["status"] == "skipped":
                    skipped += 1
                rows.append(row)
                if completed % 25 == 0 or completed == total:
                    elapsed = time.time() - started
                    print(
                        f"[{completed}/{total}] downloaded={downloaded} skipped={skipped} "
                        f"failed={sum(1 for r in rows if r['status'] == 'failed')} "
                        f"({elapsed / 60:.1f} min)",
                        flush=True,
                    )
                if row["status"] == "failed":
                    print(f"  FAILED {row['relative_path']}: {row['error']}", flush=True)

    rows.sort(key=lambda r: r["relative_path"])

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    source = {
        "node_id": args.node,
        "project_title": title,
        "osf_url": f"https://osf.io/{args.node}/",
        "dataset_url": "https://osf.io/s6ru5/",
        "paper": "https://arxiv.org/abs/2110.12084",
        "citation": CITATION,
        "downloaded_folders": folders,
        "license_note": (
            "The OSF project does not expose an explicit license field. "
            "Cite the CD&S paper; use for non-commercial research and verify terms "
            "with the authors before redistribution."
        ),
        "download_manifest": str(manifest_path.relative_to(ROOT)),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": sum(1 for r in rows if r["status"] == "failed"),
    }
    (manifest_path.parent / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    print(f"\nWrote {manifest_path}")
    print(f"Downloaded {downloaded}, skipped {skipped}, failed {source['failed']}")


if __name__ == "__main__":
    main()
