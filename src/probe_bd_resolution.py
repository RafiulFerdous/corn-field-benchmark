"""Resolution probe.

Question: is the collapse on the 200 px BD-SC subset caused by resolution, or by
different content? We take images that the model classifies well (large BD-SC
healthy photos, CD&S known images) and feed them through a 200 px cache, then
compare with the normal pipeline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

ROOT = Path("C:/Users/DFIT/Downloads/corn")
sys.path.insert(0, str(ROOT / "src"))
from evaluate_external import ExternalDataset, load_fold_model, predict_probs  # noqa: E402

TMP = Path("C:/Users/DFIT/AppData/Local/Temp/opencode")
LONG = 200


def make_cache(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    cache = TMP / f"res_probe_{tag}_{LONG}"
    cache.mkdir(parents=True, exist_ok=True)
    rel = []
    for _, r in df.iterrows():
        src = ROOT / r["relative_path"]
        dest = cache / f"{r['file_id']}.jpg"
        if not dest.exists():
            with Image.open(src) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((LONG, LONG), Image.LANCZOS)
                im.save(dest, "JPEG", quality=95, optimize=True)
        rel.append(str(dest))
    out = df.copy()
    out["relative_path"] = rel
    return out


def predict(df: pd.DataFrame) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "experiments" / "runs" / "efficientnet_b0_fold0_cwls"
    model, cfg, norm = load_fold_model(run, device)
    ds = ExternalDataset(df, int(cfg["img_size"]), norm)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    p = predict_probs(model, loader, device, tta=True, use_amp=device.type == "cuda")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p


def acc(p: np.ndarray, y: np.ndarray, cols: list[int]) -> tuple[float, float]:
    full = (p.argmax(1) == y).mean()
    c = np.array(cols)
    restr = (c[p[:, cols].argmax(1)] == y).mean()
    return float(full), float(restr)


manifest = pd.read_csv(ROOT / "data/external/bd_sc/manifest.csv", dtype={"file_id": str})
manifest["small"] = manifest.width < 500
bd = manifest[manifest.known & ~manifest.small]
healthy = bd[bd.source_class == "Healthy"].reset_index(drop=True)
out = {}

# A) BD large healthy, normal vs 200 px cache
y = healthy.class_idx.to_numpy()
cached = make_cache(healthy, "bd_healthy")
p200 = predict(cached)
p_orig = predict(healthy)
out["bd_large_healthy"] = {
    "n": int(len(y)),
    "orig_full": acc(p_orig, y, [0, 1, 2])[0],
    "orig_restr": acc(p_orig, y, [0, 1, 2])[1],
    "cache200_full": acc(p200, y, [0, 1, 2])[0],
    "cache200_restr": acc(p200, y, [0, 1, 2])[1],
}

# B) CD&S known, normal vs 200 px cache
cds = pd.read_csv(ROOT / "data/external/cds/manifest.csv", dtype={"file_id": str})
cds = cds[cds.known].reset_index(drop=True)
y2 = cds.class_idx.to_numpy()
cds_cached = make_cache(cds, "cds_known")
p200b = predict(cds_cached)
p_origb = predict(cds)
out["cds_known"] = {
    "n": int(len(y2)),
    "orig_full": acc(p_origb, y2, [0, 3])[0],
    "orig_restr": acc(p_origb, y2, [0, 3])[1],
    "cache200_full": acc(p200b, y2, [0, 3])[0],
    "cache200_restr": acc(p200b, y2, [0, 3])[1],
}

# C) BD small healthy, at native 200 (cache already 200): direct vs 4x upscale
small_h = manifest[(manifest.source_class == "Healthy") & manifest.small].reset_index(drop=True)
y3 = small_h.class_idx.to_numpy()
upscaled = small_h.copy()
cache = TMP / "res_probe_small_up"
cache.mkdir(parents=True, exist_ok=True)
rel = []
for _, r in small_h.iterrows():
    dest = cache / f"{r['file_id']}.jpg"
    if not dest.exists():
        with Image.open(ROOT / r["relative_path"]) as im:
            im = im.convert("RGB").resize((800, 800), Image.LANCZOS)
            im.save(dest, "JPEG", quality=95)
    rel.append(str(dest))
upscaled["relative_path"] = rel
p_small = predict(small_h)
p_up = predict(upscaled)
out["bd_small_healthy"] = {
    "n": int(len(y3)),
    "native200_full": acc(p_small, y3, [0, 1, 2])[0],
    "native200_restr": acc(p_small, y3, [0, 1, 2])[1],
    "upscaled800_full": acc(p_up, y3, [0, 1, 2])[0],
    "upscaled800_restr": acc(p_up, y3, [0, 1, 2])[1],
}

print(json.dumps(out, indent=2))
(ROOT / "docs/results/external_bd_sc_resolution_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
