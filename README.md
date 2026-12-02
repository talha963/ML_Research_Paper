<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=220&section=header&text=Same%20Name,%20Different%20Meaning&fontSize=40&fontColor=ffffff&fontAlignY=36&animation=fadeIn&desc=Cross-Dataset%20Evaluation%20of%20AegisGuard%20for%20IoT%20Intrusion%20Detection&descSize=17&descAlignY=58" width="100%" alt="header"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3500&pause=900&color=36BCF7&center=true&vCenter=true&width=760&lines=99.7%25+accurate+in+one+dataset...;...below+chance+on+a+new+network+(MCC+-25.9);Why%3F+Same+feature+name%2C+different+meaning.;Fix%3A+label-free+stable-feature+selection+(-27.2+%E2%86%92+53.1)" alt="typing summary"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-02569B?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-DANN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

![Datasets](https://img.shields.io/badge/Datasets-4-2EA44F?style=flat-square)
![Experiments](https://img.shields.io/badge/Experiments-E1--E20-8A2BE2?style=flat-square)
![Seeds](https://img.shields.io/badge/Seeds-42%20·%207%20·%20123-blue?style=flat-square)
![Stats](https://img.shields.io/badge/Tests-Wilcoxon%20%2B%20Holm-orange?style=flat-square)
![Paper](https://img.shields.io/badge/Paper-IEEE%20format-00629B?style=flat-square&logo=ieee&logoColor=white)

**Group 39** · Talha Habib (24I-0029) · Abdul Ghafoor (24I-0118)
<br/>FAST-NUCES Islamabad · Machine Learning, Fall 2026 · Instructor: Ahmed Raza

📄 **[Read the paper (PDF)](paper/Group39_Phase2_Paper.pdf)** &nbsp;·&nbsp; 🧪 **[Code](notebook/phase_2/)** &nbsp;·&nbsp; 📊 **[Results](phase2_results/tables/)**

</div>

---

## 🧭 In one minute

> **Base paper:** Abou Elasaad et al., *"AegisGuard"*, Sensors 25(22):6958, 2025. It reports **~99.7% accuracy**, but trains and tests on the **same** dataset.
> **Our question:** does it still work when it is trained on one IoT network and used on **another**?

| | Finding |
|---|---|
| 💥 **It collapses** | MCC falls from **91–98** (same dataset) to **−25.9** (new network). Ten different learners fail the same way. |
| 🔍 **Why** | 12 of the 39 shared features have the **same name but a different meaning** in each dataset (for example `Number`). They carry about **75%** of the models' SHAP attribution. |
| 🛠️ **Our fix** | Keep only features whose distribution is similar in both networks (KS < 0.25 on **unlabelled** traffic, so no target labels are needed): **−27.2 → 53.1** MCC. |
| 🚧 **Where it stops** | Between datasets built with **different feature extractors** (CIC IoT-DIAD 2024, TON_IoT). There, about **1%** labelled target data is needed. |

---

## 🗺️ How the study works

```mermaid
flowchart LR
    A["📦 4 datasets<br/>CIC-IoT 2023 · CIC-IoMT 2024<br/>CIC IoT-DIAD 2024 · TON_IoT"] --> B["🔗 Align<br/>39 shared features<br/>4 families / 10 techniques"]
    B --> C["📐 Shift diagnosis<br/>KS per feature<br/>domain classifier · SHAP"]
    C --> D["🛠️ Methods<br/>AegisGuard · LightGBM<br/>stable features (ours)<br/>CORAL · IW · DANN"]
    D --> E["🤖 10 learners<br/>trees · linear · k-NN<br/>NB · MLP"]
    E --> F["📊 Evaluation<br/>in- vs cross-dataset MCC<br/>3 seeds · Wilcoxon + Holm"]
```

---

## 📊 Main result

<div align="center">

**Cross-dataset MCC (%), mean over 3 seeds** &nbsp;·&nbsp; A = CIC-IoT 2023, B = CIC-IoMT 2024

| Method | A→B<br/>4 families | B→A<br/>4 families | A→B<br/>10 techniques | B→A<br/>10 techniques |
|:---|:---:|:---:|:---:|:---:|
| AegisGuard (full) | −25.9 | 4.5 | 26.5 | 56.6 |
| LightGBM, all features | −27.2 | −13.6 | −3.0 | 85.8 |
| CORAL | 0.0 | 6.1 | 44.6 | 62.6 |
| DANN | 35.2 | 9.8 | 39.5 | 41.0 |
| ⭐ **Stable features (ours)** | **53.1** | **35.0** | **61.8** | **89.9** |

</div>

<details>
<summary><b>📈 More key numbers (click to open)</b></summary>

<br/>

- **117 of 120** learner/setting pairs improve with stable features (*p* = 5×10⁻²¹).
- Beats **CORAL** and **importance weighting** in **12 of 12** paired comparisons.
- **On par with DANN** (18 vs 18, *p* = 0.77), and stable features also improve DANN (27 of 36).
- Random rows instead of the first rows: same conclusion in **12 of 12** cases.
- More training data does **not** help; **1%** labelled target data does.
- A single LightGBM is as accurate as the 5-model AegisGuard ensemble and about **2× faster** (109 vs 193 ms per 10k flows).

</details>

---

## 🗂️ Repository structure

```
📁 notebook/phase_2/          Phase 2 code (all paper results come from these scripts)
   ├── config.py              paths, seeds (42, 7, 123), sample sizes
   ├── datasets.py            loaders + label alignment for the four datasets
   ├── aegis_core.py          AegisGuard, stable-feature selection, CORAL, importance weighting, DANN
   ├── run_experiments.py     experiments E1–E20
   ├── make_tables.py         tables, figures, Wilcoxon/Holm tests
   ├── shift_check.py         per-feature KS shift check
   ├── check_data.py          checks the datasets are found
   ├── README.md              detailed description of every experiment
   └── requirements.txt       dependencies
📁 phase2_results/tables/     final result tables (CSV + LaTeX)
📁 phase2_results/figures/    final figures
📁 paper/                     Phase 2 paper: PDF, LaTeX source, references

📁 Group39_AegisGuard_Submission/   Phase 1 (base-paper reproduction): notebook, report
📁 outputs/                         Phase 1 outputs
```

> [!IMPORTANT]
> **Phase 2 does not use the Phase 1 notebook (`AegisGuard_Laptop_v6.ipynb`).**
> All Phase 2 experiments run with the Python scripts in `notebook/phase_2/`.

---

## 💾 Datasets

Not included (too large). Download them from the original sources:

| | Dataset | Source | Place it at |
|:--:|---|---|---|
| **A** | CIC-IoT 2023 | [unb.ca](https://www.unb.ca/cic/datasets/iotdataset-2023.html) | `data/MERGED_CSV.zip` (not extracted) |
| **B** | CIC-IoMT 2024 | [unb.ca](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html) | `data/CICIoMT2024/` (train/ + test/) |
| **C** | CIC IoT-DIAD 2024 | [unb.ca](https://www.unb.ca/cic/datasets/iot-diad-2024.html) | `data/DIAD.zip` *(optional, E11)* |
| **D** | TON_IoT (network) | [unsw.edu.au](https://research.unsw.edu.au/projects/toniot-datasets) | `data/TON_IoT/train_test_network.csv` *(optional, E15)* |

---

## 🚀 How to reproduce

<details open>
<summary><b>1️⃣ Environment</b> (Python 3.11)</summary>

```powershell
python -m venv aegis_env
.\aegis_env\Scripts\Activate.ps1
python -m pip install -r notebook/phase_2/requirements.txt
# DANN (E13, E18) needs PyTorch. GPU version shown; use the CPU wheel without a GPU:
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
```
</details>

<details open>
<summary><b>2️⃣ Paths</b></summary>

Set `BASE_DIR` in `notebook/phase_2/config.py` to your project folder.
</details>

<details open>
<summary><b>3️⃣ Run</b></summary>

```powershell
cd notebook/phase_2
python check_data.py                          # checks the datasets (~1 min)
python run_experiments.py --exp e1 --quick    # smoke test, a few minutes (results not valid)
python run_experiments.py                     # all experiments E1–E20 (many hours)
python make_tables.py                         # tables + figures -> phase2_results/
```

Single experiment: `python run_experiments.py --exp e8 --seeds 42`.
Finished runs are skipped, so you can stop and restart at any time.
Per-run files (`phase2_results/e*.csv`) are regenerated by the scripts; the final tables are in `phase2_results/tables/`.
</details>

---

## 🔎 Where each paper result comes from

| Paper result | Experiment | Table in `phase2_results/tables/` |
|---|:---:|---|
| **RQ1**: collapse on a new network | E1, E2 | `e2_*` |
| **RQ2**: shifted features, SHAP, within-class shift | E10, E16, E17 | `e10_*`, `e16_shap`, `e17_class_shift` |
| **RQ3**: label-free methods, CORAL, IW, DANN | E6, E9, E13, E18 | `e9_*`, `e13_dann`, `e18_dann_sensitivity` |
| **RQ4**: ten learners | E8 | `e8_*` |
| **RQ4**: third and fourth dataset | E11, E15 | `e11_*`, `e15_*` |
| **RQ4**: labelled target data, training size | E4, E12 | `e4_*`, `e12_*` |
| Ablation and robustness | E3, E7, E14, E19, E20 | `e3_*`, `e7_*`, `e14_*`, `e19_class_conditional`, `e20_sampling` |
| Statistical tests | all | `stat_tests` |
| Cost (training / prediction time) | timings logged during the runs | `cost` |

<sub>The research-question numbers in `notebook/phase_2/README.md` are the internal working numbers used during the project; this table follows the paper's numbering.</sub>

---

## 🤝 Authors

| | Contribution |
|---|---|
| **Talha Habib** (24I-0029) | base-paper analysis, experiments, writing |
| **Abdul Ghafoor** (24I-0118) | literature review, methodology, analysis |

## 🤖 Use of AI tools

The authors used Claude (Anthropic), an AI assistant, to help write and debug the code and to draft and edit text.
All experiments were run by the authors, and every number is produced by the scripts in this repository.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=110&section=footer" width="100%" alt="footer"/>

</div>
