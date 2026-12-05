# Maize leaf disease: what survives a leakage-safe evaluation

**Author:** Rafiul Ferdous · BSc in CSE, Daffodil International University (2021)
· [GitHub](https://github.com/RafiulFerdous) · [LinkedIn](https://www.linkedin.com/in/rafiul-ferdous-70b08a174)

This started as a 2020 undergraduate project that reported 99.68% accuracy. I
don't believe that number anymore. The model had the wrong loss for a softmax
head, the split was not documented well, and near-duplicate leaves were probably
on both sides of it.

So I rebuilt the whole thing. I deduplicated the images with pHash, made grouped
5-fold splits, and trained three models under the same conditions. On that
benchmark the best model gets 96.92% ± 0.33%. Then I froze it and ran it on field
images from the US and Bangladesh without any retraining. Accuracy dropped to
50.98% and 10.97%. That drop is what this repo is about.

**Status (Dec 2026).** The old Keras files are gone. The training set is the
Kaggle corn dataset (4,188 images, 4 classes). Everything runs in a Python 3.12
venv with PyTorch 2.11 + CUDA 12.8; TensorFlow is optional and only used for the
old Keras path and TFLite export.

The main run is a 5-fold benchmark of three models. EfficientNet-B0 with class
weights, label smoothing, and 4-view TTA is the final model: 96.92% ± 0.33%
(95% CI 96.51–97.33%, macro-F1 96.03%). A 288 px fine-tune added +0.10 pp and was
not significant (McNemar p = 0.70), so I kept the simpler model.

The external results are 50.98% on CD&S and 10.97% on BD-SC. With 20 labelled
field images per class, restricted accuracy comes back to 87.1%. Adding an
explicit unknown class raises NLS rejection to 83.2–91.0% at 95% known
acceptance, but that is a known-unknown setting, not open-world OOD.

---

## 1. Why I rebuilt it

The old project was a Keras model with a softmax output and binary
cross-entropy. The split wasn't documented well, and I couldn't rule out
near-duplicates. It reported 99.68%, which is the kind of number that falls
apart the moment someone else runs it.

I wanted to know how much of that accuracy was real. That meant checking for
duplicates before splitting, grouping images by source, and testing on field
images that were never part of training. The rebuild took longer than the
original project, but it answers a question I can actually defend.

---

## 2. Environment

I ran this on Windows with Python 3.12 in `.venv`. The system Python on my
machine is 3.15, which has no TensorFlow wheels, so everything stays in the venv:

```powershell
# from this folder
.\.venv\Scripts\activate
python --version        # 3.12.x
python src/check_gpu.py
```

If you clone this on another machine:

```bash
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

TensorFlow is optional and lives in `requirements-tf.txt`. On native Windows it
runs CPU-only; all training here uses PyTorch.

---

## 2b. GPU training on my GTX 1650 Super

I trained on a 4 GB GTX 1650 Super. That is a small card, so the configs use
small batches and fp16 AMP. A different GPU is fine; nothing here is tied to
this model. If you have more memory, raise the batch size.

TensorFlow 2.11+ has no GPU support on native Windows, even with CUDA installed.
PyTorch works natively, so PyTorch is the training path here. This is the card I
actually used:

```
torch 2.11.0+cu128 | cuda available True | NVIDIA GeForce GTX 1650 SUPER
```

### Option A — PyTorch on native Windows (what I used)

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

### Option B — WSL2 + TensorFlow (only if you need the old TF code)

I only used this path when I needed TensorFlow/TFLite. My driver supports WSL
CUDA; check yours before spending time here.

```powershell
wsl --install -d Ubuntu
```

Then in Ubuntu:

```bash
sudo apt update && sudo apt install -y python3.12-venv
cd /mnt/c/path/to/corn
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install --upgrade pip
pip install "tensorflow[and-cuda]" numpy pandas scikit-learn opencv-python-headless pillow matplotlib kagglehub pyyaml
python src/check_gpu.py
python src/train.py --config configs/baseline_cnn.yaml
```

### Option C — DirectML (older TensorFlow; I don't recommend it)

Paused/pre-alpha, Python ≤3.10, may need Keras 2 code edits:

```powershell
uv python install 3.10
uv venv --python 3.10 .venv-dml --seed
uv pip install --python .venv-dml\Scripts\python.exe "tensorflow-cpu==2.12.0" "tensorflow-directml-plugin==0.4.0.dev230202" numpy==1.24.4 pandas scikit-learn opencv-python-headless pillow matplotlib kagglehub pyyaml
```

### Why PyTorch

My old code was Keras + TensorFlow. PyTorch was the better fit for this rebuild:
native GPU on Windows, easier AMP, and a simpler research loop. I kept
TensorFlow only for the optional TFLite export.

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

## 4. Running the pipeline

Run these from the project root with `.venv` active. Steps 1–3 build the
manifest, remove near-duplicates, and make the 5-fold splits. Step 4 is a quick
smoke test so you can check the GPU before starting a full run.

```bash
# 1) manifest: hashes, labels, image sizes
python src/build_manifest.py

# 2) near-duplicate detection (pHash) -> group IDs
python src/dedup.py --threshold 10

# 3) leakage-safe 5-fold grouped splits
python src/make_splits.py --n-splits 5 --seed 42

# 4) GPU smoke test (1 epoch, 200 images per split)
python src/train_torch.py --config configs/smoke.yaml --limit 200

# 5) real training runs on my GTX 1650 Super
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

My card has 4 GB, so the configs use small batches. If you have a bigger card,
raise the batch size; if you only have a CPU, stick to the smoke test or use a
cloud GPU.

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
| Accuracy (restricted GLS/NLB) | n/a | **56.86%** |
| GLS recall | 89.9% | **15.9%** |
| NLB recall | 95.1% | **100.0%** |
| ECE (15 bins) | 7.9% | 21.4% |
| Open-set AUROC (NLS unknown) | n/a | 0.673 |

`n/a` means the metric is undefined in that column, not missing: restricted accuracy
needs an external set whose classes differ from training, and open-set AUROC needs
unknown-disease images, which the internal test does not contain. The in-distribution
ECE comes from the same 4,188 held-out TTA predictions (8.4 ± 0.6 pp across folds,
Brier 0.057, NLL 0.167; `docs/results/indomain_calibration.md`). Its error is
**under**-confidence, whereas the field error is over-confidence.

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
in the 200 px subset. A dash in the high-res column means the metric was not
computed for that view, not that it is zero.

What stands out:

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

## 5. What I've done and what's left

### Data
- [x] Download the public dataset
- [x] Create the venv (PyTorch CUDA + optional TensorFlow)
- [x] Run `build_manifest.py`, `dedup.py`, `make_splits.py`
- [x] Check the leakage report: 67 duplicate pairs, 4,123 groups, largest group 6

### Benchmark
- [x] Smoke test, then train 3 models × 5 folds
- [x] Accuracy + bootstrap 95% CI, macro-F1, per-class P/R, confusion matrix
- [x] Class weights, label smoothing, TTA, ensembles
- [x] 288 px fine-tune (negative result, not promoted)
- [x] Paired bootstrap + McNemar tests
- [x] Label-noise audit (`docs/findings_label_noise.md`)
- [ ] HOG + SVM baseline
- [x] Comparison table and `paper/draft.md`

### Field work
- [x] CD&S external validation (no retraining, 0 leakage matches)
- [x] Quantify the lab-to-field gap (96.92% → 50.98%)
- [x] Post-hoc adaptation: BN + 5/10/20-shot probes (87.1% at 20 shots)
- [x] Post-hoc explicit unknown-class study (83.2–91.0% NLS rejection)
- [x] Post-hoc BD-SC field test (10.97% / 24.60%; archive quality audit)
- [ ] Collect 300–500 new field images with consent
- [ ] Severity estimation **or** better calibrated OOD rejection

### Deployment
- [ ] Quantized TFLite model (<10 MB, <100 ms)
- [ ] Minimal Android/Flutter demo, Bengali + English labels
- [ ] 60–90 s demo video and screenshots

### Writing
- [x] `docs/model_card.md`
- [x] Final comparison table + statistical tests (`docs/results/final_comparison.md`)
- [x] Paper draft (`paper/draft.md`)
- [ ] Finish citations and format as a short paper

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

## 7. Practical notes

- All test numbers are from frozen folds. I did not tune on a test split after
  seeing it.
- BD-SC is a stress test, not a clean benchmark. Its 200×200 px files and
  near-duplicates are part of the result, not a detail to hide.
- Fold SD is not an independent-sample CI because the five checkpoints share
  training data.
- Configs and seeds are in the repo. Small differences across GPUs and drivers
  are normal.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Kaggle images are curated → high accuracy | Report it as a benchmark; add external/field set |
| Class imbalance (`gray_leaf_spot` smallest) | Use macro-F1 and per-class recall |
| Near-duplicates inflate accuracy | pHash dedup + grouped splits |
| External datasets are messy or inconsistent | Audit resolution, duplicates, and cross-class pairs before trusting a headline (BD-SC case) |
| CPU training is slow | Use `--epochs 1 --limit 200` smoke tests; full runs need a GPU (I used a 4 GB card) |

---

## 9. What I'd do next

The benchmark, CD&S validation, adaptation study, open-set study, and BD-SC
field test are done. What I'd do next, in order:

1. **Test rejection on truly held-out unknowns.** The open-set result uses a
   *seen* unknown (NLS) from the same site. BD-SC adds BLS/MCMV from a different
   country, but only 11.1% are rejected at 95% known acceptance and the archive
   is not clean. A held-out field set is still the missing piece.
2. **Add the HOG + SVM baseline and a quantized TFLite demo.** The first makes
   the deep models easier to judge; the second makes the project usable without
   a workstation.
3. **Write it up as a short paper.** The draft is mostly there; it needs the
   remaining citations and a final pass on the tables.
