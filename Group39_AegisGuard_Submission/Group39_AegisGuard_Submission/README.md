# Improving AegisGuard: Leakage-Free, Memory-Efficient and Granularity-Aware Hybrid Intrusion Detection for Industrial IoT

ML Semester Project, FAST-NUCES Islamabad (Phase 1)

Reproduction and improvement of **"AegisGuard: A Multi-Stage Hybrid Intrusion Detection System with Optimized Feature Selection for Industrial IoT Security"** (Abou Elasaad, Sayed, El-Dakroury — *Sensors* 25(22):6958, 2025, doi:10.3390/s25226958) on laptop-class hardware using the CIC-IoT 2023 dataset.

**Group 39:** Talha Habib (24I-0029), Abdul Ghafoor (24I-0118) — Instructor: Ahmed Raza

## Folder structure

```
submission/
├── README.md                     ← this file
├── requirements.txt              ← pinned dependencies
├── code/
│   ├── AegisGuard_Laptop_v6.ipynb   ← full pipeline (run top to bottom)
│   └── inference_timing.py          ← optional: measures prediction latency
└── report/
    ├── report.tex                ← LaTeX source (IEEE conference format)
    ├── IEEEtran.cls              ← IEEE class file (Overleaf already has it)
    ├── report.pdf                ← compiled report
    └── figures/                  ← PNGs produced by the notebook
```

## 1. Environment setup

Python **3.11** is required (tested on 3.11.9, Windows 11; also works on Linux).

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

GPU is optional. XGBoost (`device='cuda'`) and CatBoost (`task_type='GPU'`) fall back to CPU automatically if no CUDA GPU is found (the notebook checks this in Cell 1b). Tested on an NVIDIA Quadro T2000 (4 GB).

**Hardware used:** 32 GB RAM, ~8 GB free disk. Fast mode needs about 6 GB RAM peak.

## 2. Dataset

* **CIC-IoT 2023**, Canadian Institute for Cybersecurity, University of New Brunswick
  Download page: <https://www.unb.ca/cic/datasets/iotdataset-2023.html>
* Download the **`MERGED_CSV`** folder as a ZIP (63 CSV files, 39 features + `Label`).
* Put the ZIP at `<BASE_DIR>/data/MERGED_CSV.zip`. **Do not extract it** — the notebook streams files directly from the ZIP.

## 3. Configuration

Open the notebook and edit **Cell 1**:

| Setting | Value used in report | Meaning |
|---|---|---|
| `BASE_DIR` | your project folder | contains `data/`; `outputs/` and `models/` are created |
| `LOAD_MODE` | `'fast'` | `'fast'` = first `ROWS_PER_FILE` rows of each file; `'enriched'` = random 3 % of all rows + extra real minority rows (slower, more representative) |
| `ROWS_PER_FILE` | `20000` | rows per CSV in fast mode |
| `LABEL_SCHEME` | `'auto'` | picks the finest scheme with validation accuracy ≥ `TARGET_ACC`; or force `'fine'`, `'flood_merged'`, `'category7'`, `'binary'`, … |
| `TARGET_ACC` | `0.90` | threshold for the auto scheme |
| `RANDOM_STATE` | `42` | seed for Python, NumPy, splits, samplers, models, Optuna |
| `RUN_OPTUNA` | `True` | set `False` to skip tuning (saves ~15 min) |

## 4. Running

```bash
jupyter notebook code/AegisGuard_Laptop_v6.ipynb
```
Then **Kernel → Restart & Run All**. Cells run in this order:

1. Config → 1b. Environment / version check
2. Load & de-duplicate data from the ZIP
3. Split 64/16/20, median imputation, log1p + Min–Max, label-granularity diagnostic
4. Class balancing (cap → SMOTE → ENN → ADASYN → cap), training set only
5. Quantum-inspired trust-weighted feature selection (39 → 18 features)
6. Train RF, ET, LightGBM, XGBoost, CatBoost
7. Soft-voting ensemble, test evaluation
8. Optuna tuning of the top-2 models
9. Final results, confusion matrix, per-class F1, model comparison
10. SHAP explanations
11. Save model bundle

**Expected runtime (fast mode, laptop above):** ≈ 25 minutes total (≈ 10 min without Optuna).

## 5. Outputs

* `outputs/` — `class_distribution.png`, `feature_scores.png`, `confusion_matrix_*.png`, `per_class_f1.png`, `model_comparison.png`, `shap_importance.png`, result CSVs (model metrics, per-class report, granularity diagnostic, selected features).
* `models/` — individual models (`*.pkl`) and `aegisguard_bundle.pkl` (imputer, scaler, selected features, label encoder, ensemble) for inference.

> Delete any old files in `outputs/` and `models/` from earlier notebook versions before a fresh run, so only current results remain.

## 6. Results obtained (test set, 178,319 flows)

| Setting | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| 28 classes (`flood_merged`), soft-voting ensemble | **97.49 %** | 97.30 % | 62.18 % |
| 7 attack families | 98.34 % | — | — |
| Binary (benign vs. attack) | 98.62 % | — | 90.30 % |

Inference speed (laptop CPU, 5-model soft-voting ensemble): **9,973 flows/s** in batches of 10,000 (0.10 ms/flow); 252 ms when sent one flow at a time. Paper: ≈487 samples/s and 0.42 s/sample.

Paper reports 99.6 % (abstract) / 99.71 % (Table 4). See Section 8 of the report for the comparison and the reasons for the gap.

## 7. Reproducibility notes

* All seeds are fixed to 42; library versions are printed by Cell 1b.
* GPU training in XGBoost/CatBoost is not bit-for-bit deterministic, so reruns can differ slightly in the 3rd–4th decimal.
* Fast mode uses the first rows of each file, not a random sample. Use `LOAD_MODE='enriched'` for a more representative run.

## 8. Inference time

After the notebook has run, measure prediction latency (results above came from this script):
```bash
python code/inference_timing.py --base_dir <BASE_DIR>
```

## 9. Compiling the report

```bash
cd report
latexmk -pdf report.tex      # or: pdflatex report.tex  (twice)
```
