<div align="center">

# 🛡️ AegisGuard

### Leakage-Free, Memory-Efficient Machine Learning for Granularity-Aware Intrusion Detection in Industrial IoT

**A practical, reproducible hybrid IDS study for resource-constrained hardware**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IoT%202023-2F855A)](https://www.unb.ca/cic/datasets/iotdataset-2023.html)
[![Focus](https://img.shields.io/badge/Focus-Industrial%20IoT%20Security-6B46C1)](#)

</div>

---

## The project

Industrial IoT devices are valuable targets, but intrusion detection must work with constrained compute and highly imbalanced traffic. This project reproduces and extends **AegisGuard** with a leakage-conscious, memory-aware machine-learning pipeline and evaluates detection at multiple label granularities.

The full project notebook, inference timing utility, original group README, and IEEE-style report are preserved in [`Group39_AegisGuard_Submission/`](Group39_AegisGuard_Submission/Group39_AegisGuard_Submission/).

## Results at a glance

Evaluation on a held-out test set of **178,319 network flows**:

| Detection setup | Accuracy | Weighted F1 | Macro F1 |
|---|---:|---:|---:|
| 28 classes — soft-voting ensemble | **97.49%** | **97.30%** | 62.18% |
| 7 attack families | 98.34% | — | — |
| Binary — benign vs. attack | 98.62% | — | 90.30% |

On the reported laptop CPU, the five-model ensemble processed **9,973 flows/s** in batches of 10,000. Fine-grained results are included alongside coarser label schemes to make the class-imbalance trade-offs visible.

<div align="center">

| Model comparison | Final confusion matrix |
|:---:|:---:|
| ![Model comparison](Group39_AegisGuard_Submission/Group39_AegisGuard_Submission/report/figures/model_comparison.png) | ![Final confusion matrix](Group39_AegisGuard_Submission/Group39_AegisGuard_Submission/report/figures/confusion_matrix_final.png) |

</div>

## What’s inside

- **Leakage-conscious workflow:** split data before fitting preprocessing and balancing steps.
- **Memory-aware data loading:** stream CSVs directly from the CIC-IoT ZIP archive; fast and enriched sampling modes are available.
- **Imbalanced-class handling:** training-set balancing with capping, SMOTE, ENN, and ADASYN.
- **Feature selection:** quantum-inspired trust-weighted scoring.
- **Hybrid classification:** Random Forest, Extra Trees, LightGBM, XGBoost, CatBoost, and soft voting.
- **Explainability and evaluation:** SHAP, per-class metrics, confusion matrices, and comparisons across label granularities.

## Get started

### 1. Set up Python

Python **3.11** is required. GPU acceleration is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r Group39_AegisGuard_Submission\Group39_AegisGuard_Submission\requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

### 2. Add the dataset

Download the **CIC-IoT 2023 `MERGED_CSV` ZIP** from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html). Place it here without extracting it:

```text
data/MERGED_CSV.zip
```

The dataset is not included in this repository.

### 3. Run the notebook

Open the notebook:

```powershell
jupyter notebook Group39_AegisGuard_Submission\Group39_AegisGuard_Submission\code\AegisGuard_Laptop_v6.ipynb
```

In the first configuration cell, set `BASE_DIR` to the path of your cloned repository, then use **Kernel → Restart & Run All**. The notebook writes generated results and model artifacts to `outputs/` and `models/`.

To measure inference time after training, run:

```powershell
python Group39_AegisGuard_Submission\Group39_AegisGuard_Submission\code\inference_timing.py --base_dir "C:\path\to\Machine_Learning_Research_Paper"
```

## Repository map

```text
Group39_AegisGuard_Submission/
└── Group39_AegisGuard_Submission/
    ├── README.md          # original project instructions, kept unchanged
    ├── requirements.txt
    ├── code/              # end-to-end notebook and inference timing script
    └── report/            # report source, PDF, and figures
outputs/                   # saved evaluation tables and visualizations
```

The local Python environment, downloaded dataset, and serialized model files are intentionally excluded: they are large, machine-specific, or reproducible by running the notebook.

## Research reference

This work reproduces and improves on **“AegisGuard: A Multi-Stage Hybrid Intrusion Detection System with Optimized Feature Selection for Industrial IoT Security”** by Abou Elasaad, Sayed, and El-Dakroury, *Sensors*, 25(22), 6958 (2025). See the [project report](Group39_AegisGuard_Submission/Group39_AegisGuard_Submission/report/report.pdf) for methodology and comparison details.

---

<div align="center">

**Built as an ML semester research project at FAST-NUCES Islamabad · Group 39**

</div>
