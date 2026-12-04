# Maize (Corn) Leaf Disease Detection — Rebuild from Scratch

**Author:** Rafiul Ferdous · BSc in CSE, Daffodil International University (2021) · [GitHub](https://github.com/RafiulFerdous) · [LinkedIn](https://www.linkedin.com/in/rafiul-ferdous-70b08a174)

**Goal:** rebuild the 2020 undergraduate project as a **rigorous, reproducible research portfolio** that can be presented as prior research experience for a **research-based M.S. (thesis) program**.

**Current status (December 2026):**
- Old model files (`.h5`, `.model`, `.pkl`, `.json`) and `.idea/` were **deleted** on 2026-11-30.
- A free Kaggle dataset (4,188 images, 4 classes) has been downloaded into `data/raw/corn_kaggle/`.
- Python 3.12 environment with **PyTorch 2.11 + CUDA 12.8** (primary) and TensorFlow 2.21 (optional) at `.venv/`.
- **Completed:** leakage-safe 5-fold benchmark of 3 models (15 runs) **and** Stage A improvements
  (class weights, label smoothing, TTA, ensembles, paired significance tests, label-noise audit).
- **Completed:** Stage B 288 px fine-tune, which did **not** significantly beat Stage A
  (+0.10 pp, McNemar p = 0.70) and is therefore reported as a negative result.
- Final result: **EfficientNet-B0 + class weights + label smoothing + TTA = 96.92% ± 0.33%**
  (95% CI 96.51–97.33%, macro-F1 96.03%).
- **Completed:** zero-shot CD&S field validation (50.98% full), a post-hoc
  adaptation study (20-shot field probe: 87.1% GLS/NLB, 83.9% GLS recall; open-set
  rejection still ~8%), and a post-hoc explicit unknown-class study (with 20–275
  NLS examples, rejection rises to 83.2–91.0% at 95% known acceptance while
  accepted known accuracy stays 86.1–86.2%; known-unknown setting only).
- The old B.Sc. report remains outside this folder at `C:\Users\DFIT\Downloads\Final project report.pdf` (use it only as background; do not present its 99.68% number as a current result).

---

## 1. Why this rebuild matters for a research-based M.S.

Thesis-based M.S. admission is **lab-driven**. A professor cares about:

- Can you do rigorous, independent research (not just follow a tutorial)?
- Is your work reproducible (code, data provenance, seeds, real metrics)?
- Does your interest fit their lab (CV, smart farm, edge AI, domain adaptation)?
- Can you communicate it in English?

The old project reported 99.68% accuracy, but had a mismatched architecture, an incorrect loss function (`binary_crossentropy` with softmax), ambiguous splits, and likely near-duplicate leakage. **The rebuild turns that into a strength:**

> "I found flaws in my own earlier work and rebuilt it with leakage-safe evaluation and proper metrics."

---

## 2. Environment (important)

Your system Python is **3.15**, which has no TensorFlow wheels. Use the bundled Python 3.12 venv:

```powershell
# from this folder
.\.venv\Scripts\activate
python --version        # 3.12.x
python src/check_gpu.py
```

If you move the project to another machine:

```bash
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

TensorFlow is optional and lives in `requirements-tf.txt`. On native Windows it
runs CPU-only; all training here uses PyTorch.

---

## 2b. GPU training on your GTX 1650 Super

**Important fact:** TensorFlow 2.11+ has **no GPU support on native Windows**, even with CUDA installed. PyTorch, however, works natively. PyTorch 2.11 + CUDA 12.8 is already installed in `.venv` and your GPU is verified:

```
torch 2.11.0+cu128 | cuda available True | NVIDIA GeForce GTX 1650 SUPER
```

### Option A — PyTorch on native Windows (RECOMMENDED — working now)

Same configs, splits, class order and metrics as the TensorFlow pipeline; uses fp16 AMP so 4 GB VRAM is enough.

```powershell
# from this folder, with .venv activated
python src/train_torch.py --config configs/smoke.yaml --limit 200
python src/train_torch.py --config configs/baseline_cnn.yaml
python src/train_torch.py --config configs/efficientnet_b0.yaml
python src/train_torch.py --config configs/mobilenetv3.yaml

python src/evaluate_torch.py --model experiments/runs/custom_cnn_fold0/best.pt --split data/splits/split_fold_0.csv
```

Outputs go to `experiments/runs/<run_name>/` (`best.pt`, `last.pt`, `history.csv`) and `docs/results/` / `docs/figures/`.

If VRAM runs out, set `batch_size: 16` or `img_size: 192` in the config.

### Option B — WSL2 + TensorFlow (keeps the original TF/Keras code)

Only needed if you specifically want TensorFlow/TFLite. Your driver (621.40) supports WSL CUDA.

```powershell
wsl --install -d Ubuntu
```

Then in Ubuntu:

```bash
sudo apt update && sudo apt install -y python3.12-venv
cd /mnt/c/Users/DFIT/Downloads/corn
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install --upgrade pip
pip install "tensorflow[and-cuda]" numpy pandas scikit-learn opencv-python-headless pillow matplotlib kagglehub pyyaml
python src/check_gpu.py
python src/train.py --config configs/baseline_cnn.yaml
```

### Option C — DirectML (older TensorFlow; not recommended)

Paused/pre-alpha, Python ≤3.10, may need Keras 2 code edits:

```powershell
uv python install 3.10
uv venv --python 3.10 .venv-dml --seed
uv pip install --python .venv-dml\Scripts\python.exe "tensorflow-cpu==2.12.0" "tensorflow-directml-plugin==0.4.0.dev230202" numpy==1.24.4 pandas scikit-learn opencv-python-headless pillow matplotlib kagglehub pyyaml
```

### Framework choice for your MS application

Old report = Keras + TensorFlow backend. Recommended now: **PyTorch for training/research** (native GPU, modern research standard in CV/AI labs); TensorFlow/Keras only if you need TFLite mobile export. In your SOP: "used Keras/TensorFlow in undergrad, moved to PyTorch for research" — a positive growth story.

---

## 3. Data

### Primary dataset (already downloaded)

**Kaggle: Corn or Maize Leaf Disease Dataset**
https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset

| Kaggle folder | Canonical class | Index | Images |
|---|---|---:|---:|
| `Blight` | northern_leaf_blight | 3 | 1,146 |
| `Common_Rust` | common_rust | 1 | 1,306 |
| `Gray_Leaf_Spot` | gray_leaf_spot | 0 | 574 |
| `Healthy` | healthy | 2 | 1,162 |
| **Total** | | | **4,188** |

See `data/README.md` for other free Kaggle datasets to use as an **external test set** (never mix into training).

### Re-download at any time

```bash
python src/download_data.py --dest data/raw/corn_kaggle
```

---

## 4. Quick start — full pipeline

Run from the project root with the venv activated.

```bash
# 1) manifest: hashes, labels, image sizes
python src/build_manifest.py

# 2) near-duplicate detection (pHash) -> group IDs
python src/dedup.py --threshold 10

# 3) leakage-safe 5-fold grouped splits
python src/make_splits.py --n-splits 5 --seed 42

# 4) GPU smoke test (1 epoch, 200 images per split)
python src/train_torch.py --config configs/smoke.yaml --limit 200

# 5) real training runs on your GTX 1650 Super
python src/train_torch.py --config configs/baseline_cnn.yaml
python src/train_torch.py --config configs/efficientnet_b0.yaml
python src/train_torch.py --config configs/mobilenetv3.yaml

# 6) evaluate on the held-out test fold
python src/evaluate_torch.py --model experiments/runs/custom_cnn_fold0/best.pt --split data/splits/split_fold_0.csv

# 7) TensorFlow/Keras alternatives (CPU here, or WSL for GPU)
# python src/train.py --config configs/baseline_cnn.yaml
# python src/evaluate.py --model experiments/runs/custom_cnn_fold0/best.keras --split data/splits/split_fold_0.csv
# python src/export_tflite.py --model experiments/runs/custom_cnn_fold0/best.keras
```

Outputs:
- `data/manifest.csv`, `data/groups.csv`, `data/splits/*.csv`
- `experiments/runs/<name>/` — config, best model, history, final metrics
- `docs/results/*.json`, `docs/figures/*_confusion_matrix.png`
- `deployment/model.tflite`

### Final results — grouped 5-fold cross-validation

Runs all 3 models on all 5 folds (15 runs) and reports mean ± std on the test splits:

```bash
python src/run_all_folds.py --skip-existing   # reuse completed fold-0 runs
```

Drop `--skip-existing` to re-train everything. Results:
- `docs/results/cross_validation_folds.csv` — per-fold accuracy/F1
- `docs/results/cross_validation_summary.csv` / `.json` — mean ± std and 95% CI of the mean
- `docs/results/cross_validation_pooled_per_class.csv` — per-class P/R/F1 pooled over folds (`python src/summarize_cv.py`)

### 4b. Results (grouped 5-fold CV, all 4,188 images tested once)

| Model | Params | Accuracy (mean ± std) | 95% CI of mean | Macro F1 |
|---|---:|---:|---|---:|
| Custom CNN | 110K | 93.65% ± 0.84% | 92.60–94.70% | 91.81% ± 0.90% |
| **EfficientNet-B0** | 4.0M | **96.61% ± 0.78%** | 95.64–97.58% | **95.66% ± 1.02%** |
| MobileNetV3-Small | 1.5M | 95.51% ± 0.68% | 94.66–96.36% | 94.34% ± 1.02% |

Integrity: pHash duplicate groups never cross train/val/test; the 5 test folds are disjoint and cover all 4,188 images exactly once.

### 4c. Stage A — improvement experiments

Class weights (inverse frequency), label smoothing 0.1, 4-view TTA, and probability
ensembles. Reproduce everything with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_stage_a.ps1
# or resume a single stage: -Stage probs | train | eval
```

| Experiment | Accuracy (mean ± SD) | Macro F1 | Gray leaf spot F1 |
|---|---|---|---|
| **EfficientNet-B0 + cwls + TTA** | **96.92 ± 0.33%** | 96.03% | 90.4% |
| Ensemble: Custom CNN + EfficientNet + MobileNetV3 (TTA) | 96.90 ± 0.71% | 96.04% | 90.7% |
| Ensemble: EfficientNet cwls + MobileNetV3 + CNN (TTA) | 96.87 ± 0.73% | 96.06% | 90.9% |
| EfficientNet-B0 + TTA | 96.73 ± 0.31% | 95.79% | 90.0% |
| EfficientNet-B0 (no TTA) | 96.61 ± 0.78% | 95.66% | 89.7% |
| MobileNetV3-Small + TTA | 95.75 ± 0.88% | 94.61% | 87.6% |
| Custom CNN + TTA | 93.50 ± 0.91% | 91.60% | 80.0% |

Honest conclusion: the gain over baseline is **+0.19 pp, McNemar p = 0.33 — not
statistically significant**. The real improvement is fold stability (SD 0.78% →
0.33%). Ensembles do not beat the best single model because the members are too
correlated. Gray leaf spot stays at ~90% F1 for every variant.

Two reasons the dataset is near its ceiling:

1. **Label noise:** 5 pHash groups (and 2 byte-identical pairs) carry contradictory
   labels; details in [`docs/findings_label_noise.md`](docs/findings_label_noise.md).
2. **Hard pair:** 97 of 129 final-model errors are Gray leaf spot ↔ Northern leaf
   blight, which look similar on mixed-severity leaves.

Full table + statistics:
- `docs/results/final_comparison.csv` / `.md`
- `docs/results/model_comparison_stage_a.md` (paired bootstrap + McNemar)
- `docs/model_card.md` (final metrics, limitations)
- `docs/figures/final_*.png` (report figures)

### 4d. Stage B — 288 px fine-tune (negative result)

Each fold's 224 px cwls checkpoint was fine-tuned at 288 px for up to 8 epochs
(lr 5e-5, batch 16, same class weights + label smoothing). Reproduce with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_stage_b.ps1
```

| Variant | Accuracy (mean ± SD) | 95% CI of mean | Macro F1 | Gray leaf spot F1 |
|---|---|---|---|---|
| EfficientNet-B0 + cwls + 288 px + TTA | 97.02 ± 0.45% | 96.45–97.58% | 96.15% | 90.7% |
| **EfficientNet-B0 + cwls + TTA (224 px, final)** | **96.92 ± 0.33%** | 96.51–97.33% | 96.03% | 90.4% |

The 288 px gain is **+0.10 pp (95% CI −0.26 to +0.45), McNemar p = 0.70 — not
significant**, and it costs more variance (SD 0.33% → 0.45%) and ~3× the compute.
Following the rule fixed before training, Stage B is **not promoted**; the 224 px
model remains final. The experiment is reported as evidence that a saturated,
label-limited benchmark does not reward extra resolution.

> Methodology note: the first Stage B pass was discarded because training and
> evaluation used different input normalization (a code bug, not a model
> property). All Stage B numbers above come from a corrected rerun; the fix is
> recorded in `src/train_torch.py` / `src/evaluate_torch.py`.

Full Stage B table + paired tests:
- `docs/results/model_comparison_stage_b.md`
- `docs/results/b288_tta_summary.json`
- `docs/results/cross_validation_288_summary.csv`

### 4e. External validation — CD&S field images (zero-shot)

The frozen final model was tested on **CD&S** (Purdue ACRE, July 2020), 1,571 raw
field images, after a leakage audit found **0 exact SHA-256 and 0 pHash matches**
with the training set. For this zero-shot headline, no CD&S image was used for
training or selection.

| Metric | In-distribution | CD&S field |
|---|---|---|
| Accuracy (full 4-class) | 96.92% | **50.98%** |
| Accuracy (restricted GLS/NLB) | — | **56.86%** |
| GLS recall | 89.9% | **15.9%** |
| NLB recall | 95.1% | **100.0%** |
| ECE (15 bins) | — | 21.4% |
| Open-set AUROC (NLS unknown) | — | 0.673 |

The model collapses toward NLB on field images (826/1,020 known images predicted
NLB), misses GLS almost entirely, and calls 16% of known images `common_rust`
even though CD&S has no rust. NLS is rarely rejected (2.9% at 95% known
acceptance). This reproduces the published PlantVillage→CD&S collapse
(47–67%), so the gap is real domain shift rather than a pipeline bug.

Reproduce:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_external_cds.ps1
```

Results: `docs/results/external_cds_summary.md`, `docs/figures/external_cds_*.png`.

### 4f. Post-hoc adaptation on CD&S (separate protocol)

The zero-shot headline above is unchanged. This follow-up asks how many labelled
field images are needed to recover the collapsed GLS class. The CD&S `train`
split is used only for fitting; every reported number is on CD&S `test`. No TTA.

```powershell
.\.venv\Scripts\python.exe src\adapt_external.py
```

| Setting | Full 4-class | Restricted 2-class | GLS recall | AUROC | NLS rejected @95% |
|---|---:|---:|---:|---:|---:|
| Zero-shot (no TTA) | 51.5% | 59.2% | 20.6% | 0.597 | 5.1% |
| BN-adapted (label-free) | 24.7% | 63.2% | 77.8% | 0.400 | 3.2% |
| Few-shot probe, 5 shots/class | — | 80.7% | 75.6% | 0.568 | 6.7% |
| Few-shot probe, 20 shots/class | — | **87.1%** | **83.9%** | 0.576 | 7.1% |

Takeaway: the frozen features already separate GLS from NLB in field images —
five field labels per class recover most of the closed-set gap — but **open-set
rejection stays broken** (~8% of NLS rejected). Section 4g shows that explicit
unknown-class supervision, not more known labels, is what fixes the gate.

Results: `docs/results/adaptation_cds_summary.md`,
`docs/results/adaptation_cds_probe.csv`, `docs/figures/adaptation_cds_curve.png`.

### 4g. Post-hoc explicit unknown-class experiment (known-unknown)

The zero-shot headline is again unchanged. This follow-up asks whether labelling
the unknown fixes the safety gate. A 3-class logistic head is fitted on frozen
features for GLS, NLB, and **NLS-as-unknown** (`C = 1.0`, fixed in advance). The
CD&S `train` pool is reduced from 786 to 784 images by removing two train images
that are pHash near-duplicates of test images; all metrics are on CD&S `test`
(785 images: 509 known, 276 NLS), no TTA, 5 folds × 10 support draws.

```powershell
.\.venv\Scripts\python.exe src\openset_external.py --folds 5 --repeats 10 --k-values 5,10,20
```

| Features | Known / NLS support | Known acc (accepted) | GLS recall (accepted) | AUROC | NLS rejected @95% |
|---|---|---:|---:|---:|---:|
| Original | 5 / 5 | 81.1% | 73.5% | 0.848 | 42.7% |
| Original | 20 / 20 | **87.1%** | 81.5% | 0.927 | 67.7% |
| Original | 20 / all 275 | 86.9% | 80.6% | 0.962 | 81.3% |
| BN-adapted | 5 / 5 | 77.6% | 75.4% | 0.907 | 61.5% |
| BN-adapted | 20 / 20 | 86.2% | 83.1% | 0.965 | 83.2% |
| BN-adapted | 20 / all 275 | 86.1% | 82.4% | **0.983** | **91.0%** |

Takeaway: explicit unknown examples raise NLS rejection from ~8% to 43–91% at
95% known acceptance without losing accepted known accuracy. But NLS is a *seen
unknown* from the same field site, the CD&S `test` split was already used for the
headline, and the `all_unknown` heads need threshold calibration (at 0.5 they
also reject 73–100% of known images). This is a known-unknown result, not
open-world OOD. Removing the two near-duplicate train images changed AUROC by at
most 0.002, so leakage does not explain the gain.

Results: `docs/results/openset_cds_summary.md`,
`docs/results/openset_cds_metrics.json`, `docs/results/openset_cds_probe.csv`,
`docs/figures/openset_cds_curve.png`.

### 4h. Post-hoc cross-country field test — BD-SC (Bangladesh)

A second external field set, from a different country, was added after the CD&S
work: Mendeley Data `10.17632/vy629dngm8.1` (Gurudaspur, Natore, Bangladesh,
2,943 original files). The model was not trained, tuned, or thresholded on it.
Known: GLS, common rust, healthy. Unknown: bacterial leaf streak (BLS) and MCMV.
NLB is absent. The archive has no augmented copies.

```powershell
# download originals only, SHA-256 + pHash leakage audit (resume-safe)
.\.venv\Scripts\python.exe src\download_external_bd.py --workers 8

# frozen 5-fold zero-shot evaluation (4-view TTA)
.\.venv\Scripts\python.exe src\evaluate_external_bd.py --folds 5

# post-hoc robustness views + resolution probe
.\.venv\Scripts\python.exe src\analyze_bd_robustness.py
.\.venv\Scripts\python.exe src\probe_bd_resolution.py
```

| Metric | CD&S | BD-SC full set | BD-SC high-res (post-hoc) |
|---|---:|---:|---:|
| Accuracy (full 4-class) | 50.98% | **10.97%** [9.7–12.2] | 10.13% |
| Accuracy (restricted) | 56.86% | **24.60%** [22.9–26.3] | 30.01% |
| Macro-F1 (restricted) | 48.35% | 24.57% | 47.35%* |
| GLS recall | 15.9% | 24.3% | 22.8% |
| Rust / healthy recall | — / — | 97.7% / 16.0% | n/a / 90.3% |
| Unknown AUROC | 0.673 | 0.659 | 0.643 |
| Unknown rejected @95% known | 2.9% | 11.1% | 8.6% |
| ECE | 21.4% | 50.6% | — |

\*High-resolution macro-F1 is over GLS and healthy only; rust occurs exclusively
in the 200 px subset.

Key points:

- The aggregate drop is largely **class composition**: CD&S known images are
  ~49% NLB (recall ≈ 100%), BD-SC has no NLB and is 56% GLS. Balanced recall is
  57.9% (CD&S), 46.0% (BD-SC full), 56.6% (BD-SC high-res).
- NLB is again the field-image attractor (65% of known images predicted NLB);
  GLS recall is only 23–24%.
- Healthy transfers on close-up photos (90.3%) but not on the archive's 200 px
  population (4.0%).
- **Data-quality finding:** 1,311/2,943 files are exactly 200×200 px PNGs even
  though the dataset page calls all images high-resolution and lists 7,500
  augmented images that are absent from the zip. There are 1,168 within-set
  pHash pairs (20 cross-class). A resolution probe shows this is not a
  thumbnail artefact: CD&S and large BD healthy photos keep 59.1% / 96.5% when
  downscaled to 200 px, while the native-200 healthy files stay at 13.5% even
  when upscaled 4×.

The pre-specified headline remains CD&S (50.98% / 56.86%). BD-SC is a reported
stress test with an explicit data-quality caveat.

Results: `docs/results/external_bd_sc_summary.md`,
`docs/results/external_bd_sc_interpretation.md`,
`docs/results/external_bd_sc_robustness.md`,
`docs/results/external_bd_sc_resolution_probe.json`.

---

## 5. Roadmap

### Phase 1 — Data foundation *(done)*
- [x] Download public dataset
- [x] Create venv (PyTorch CUDA + TensorFlow)
- [x] Run `build_manifest.py`, `dedup.py`, `make_splits.py`
- [x] Inspect leakage report: 67 duplicate pairs, 4,123 groups, largest group 6

### Phase 2 — Correct benchmark *(done)*
- [x] Smoke test, then train 3 models × 5 folds
- [x] Metrics: accuracy + bootstrap 95% CI, macro-F1, per-class P/R, confusion matrix
- [x] Stage A: class weights, label smoothing, TTA, ensembles
- [x] Stage B: 288 px fine-tune (negative result, not promoted)
- [x] Paired bootstrap + McNemar significance tests
- [x] Label-noise audit (`docs/findings_label_noise.md`)
- [ ] Add HOG + SVM classical baseline
- [x] Fill comparison table and write `paper/draft.md`

### Phase 3 — Research contribution
- [x] External validation on CD&S field images (no retraining, 0 leakage matches)
- [ ] Collect 300–500 real smartphone field images (consent, anonymized GPS)
- [ ] Add severity estimation (segmentation/detection) **or** calibrated OOD rejection
- [x] Quantify the lab-to-field accuracy gap (96.92% → 50.98%)
- [x] Post-hoc adaptation study: BN + 5/10/20-shot field probes (87.1% at 20 shots)
- [x] Post-hoc explicit unknown-class study (NLS rejection 83.2–91.0%, known-unknown)
- [x] Post-hoc cross-country field test on BD-SC (10.97% / 24.60%; archive quality audit)

### Phase 4 — Deployment
- [ ] Quantized TFLite model (<10 MB, <100 ms)
- [ ] Minimal Android/Flutter demo, Bengali + English labels
- [ ] 60–90 s demo video, screenshots

### Phase 5 — Writing and application assets
- [x] Complete `docs/model_card.md`
- [x] Final comparison table + statistical tests (`docs/results/final_comparison.md`)
- [x] Report draft (`paper/draft.md`)
- [ ] Add real citations, then format for the target program
- [ ] Write SOP paragraph, CV bullet, 1-page research summary for POIs
- [ ] Email 4–6 potential advisors working on CV / smart farm / edge AI

---

## 6. Repository structure

```text
corn/
├── README.md                 # this file
├── requirements-torch.txt    # PyTorch 2.11 + CUDA 12.8 (primary)
├── requirements.txt          # common Python dependencies
├── requirements-tf.txt       # optional TensorFlow/Keras path
├── CITATION.cff
├── .gitignore
├── .venv/                    # Python 3.12 + PyTorch (local, not for git)
├── application/              # one-pager, email templates, CV bullets, SOP, Q&A
├── data/
│   ├── README.md
│   ├── raw/corn_kaggle/      # untouched images
│   ├── manifest.csv
│   ├── class_map.json
│   ├── groups.csv
│   └── splits/
├── configs/
├── scripts/
│   └── run_stage_a.ps1       # resumable probs → train → eval pipeline
├── src/
│   ├── download_data.py
│   ├── build_manifest.py
│   ├── dedup.py
│   ├── make_splits.py
│   ├── train_torch.py        # primary training (AMP, class weights, label smoothing)
│   ├── evaluate_torch.py     # metrics, TTA, saved probabilities
│   ├── run_all_folds.py      # 5-fold driver
│   ├── ensemble.py           # per-fold probability ensembles
│   ├── summarize_cv.py       # pooled per-class metrics
│   ├── compare_models.py     # paired bootstrap + McNemar
│   ├── collect_results.py    # final comparison table
│   ├── make_figures.py       # report figures
│   ├── make_final_figures.py # final-model figures
│   ├── audit_errors.py       # label-noise / error contact sheet
│   ├── download_external.py  # fetch CD&S
│   ├── build_external_manifest.py
│   ├── evaluate_external.py  # zero-shot field evaluation
│   ├── adapt_external.py     # BN + few-shot adaptation
│   ├── openset_external.py   # explicit unknown-class experiment
│   ├── download_external_bd.py   # Bangladesh BD-SC download + leakage audit
│   ├── evaluate_external_bd.py   # cross-country zero-shot evaluation
│   ├── probe_bd_resolution.py    # resolution control (post-hoc)
│   ├── analyze_bd_robustness.py  # high-res / duplicate-cluster views (post-hoc)
│   ├── train.py              # optional TensorFlow/Keras path
│   └── export_tflite.py
├── experiments/runs/
├── docs/
│   ├── model_card.md
│   ├── findings_label_noise.md
│   ├── results/
│   └── figures/
├── paper/
│   ├── outline.md
│   └── draft.md
└── deployment/
```

---

## 7. Application notes

- **Advisor fit matters most.** Email professors with a 1-page summary + GitHub link before applying.
- Use **English** materials unless the program requires another language.
- Useful keywords: *smart farm, precision agriculture, plant disease detection, edge AI, on-device inference, domain adaptation, uncertainty calibration, data-centric AI*.
- Verify intake and funding deadlines on each official university site. Do not rely on old blog posts.
- If the lab is general CV/ML (not agriculture), emphasize transferable methods: leakage-safe evaluation, grouped CV, calibration, edge deployment.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Kaggle images are curated → high accuracy | Report it as a benchmark; add external/field set |
| Class imbalance (`gray_leaf_spot` smallest) | Use macro-F1 and per-class recall |
| Near-duplicates inflate accuracy | pHash dedup + grouped splits |
| External datasets are messy or inconsistent | Audit resolution, duplicates, and cross-class pairs before trusting a headline (BD-SC case) |
| CPU training is slow | Use `--epochs 1 --limit 200` smoke tests; consider Colab/Kaggle GPU for full runs |
| Deadline pressure | Phases 1–2 + paper/SOP assets are the minimum viable portfolio |

---

## 9. Next action

The benchmark, Stage A, Stage B, the CD&S external validation, the post-hoc
adaptation study, the post-hoc explicit unknown-class study, and the
cross-country BD-SC field test are complete.

Remaining high-value work, in order:

1. **Validate rejection on truly held-out unknowns:** the open-set result uses a
   *seen* unknown (NLS) from the same site; BD-SC adds BLS/MCMV from a different
   country but only 11.1% are rejected at 95% known acceptance, and the archive
   is not a clean benchmark. A held-out target-country field set is still the
   missing piece.
2. **Turn the draft into an application packet:** add citations to
   `paper/draft.md`, then write the SOP paragraph, CV bullet, and 1-page summary.
3. **Optional:** add the HOG + SVM classical baseline and deploy a quantized
   TFLite demo if a portfolio demo is needed.
