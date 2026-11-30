# Phase 2: Does AegisGuard Generalise to a Different IoT Network?

Group 39: Talha Habib (24I-0029), Abdul Ghafoor (24I-0118). Instructor: Ahmed Raza.
Base paper: Abou Elasaad et al., "AegisGuard", *Sensors* 25(22):6958, 2025.

## Research questions

| | Question | Experiment |
|---|---|---|
| RQ1 | How much does AegisGuard lose when it is trained on one IoT network and tested on another? | E1, E2 |
| RQ2 | Do its stages (four-step balancing, Q-score feature selection, five-model ensemble) help or hurt under this shift, compared with a lean model? | E2, E3 |
| RQ3 | How much labelled data from the new network is needed to recover? | E4 |
| RQ4 | Can one detector trained on both datasets recognise the attacks of both (more attack types than either dataset alone)? | E5 |
| RQ6 | Does self-training on unlabelled traffic of the new network (confident pseudo-labels, or pseudo-labels smoothed with k-means clusters) improve further? | E7 |
| RQ5 | Does label-free harmonisation (dropping features whose distribution differs between datasets, and scaling each dataset with its own statistics) restore transfer without any target labels? | E6 |
| RQ8 | How does the stable-feature method compare with established label-free domain adaptation (CORAL, importance weighting), how separable are the two datasets, and how sensitive is the method to its KS threshold? | E9, E10 |
| RQ9 | Do the findings hold for a third dataset recorded with a different feature extractor (CIC IoT-DIAD 2024, CICFlowMeter), and does training on two datasets transfer better to the third? | E11 |
| RQ7 | Are the collapse and the stable-feature fix specific to tree ensembles, or do they hold for ten different learners (trees, linear, distance-based, probabilistic, neural network)? | E8 |

Datasets: **A = CIC-IoT 2023** (as in Phase 1) and **B = CIC-IoMT 2024**. Both were produced by the
Canadian Institute for Cybersecurity with the same feature extractor, so the 39 features can be matched
by name (B calls the TTL feature `Duration`; the code maps it automatically).

| Experiment | Train → Test | Labels | Variants | Seeds |
|---|---|---|---|---|
| E1 in-dataset | A→A, B→B | each dataset's own attacks (DoS/DDoS merged per technique) | full, lean | 42 |
| E2 cross-dataset | A→B, B→A (+ in-dataset test) | `shared4` (benign, DoS/DDoS, recon, ARP spoofing) and `shared_fine` (10 techniques in both) | full, lean | 42, 7, 123 |
| E3 ablation under shift | A→B, B→A | `shared4` | full, no_balancing, all_features, single_lgbm, lean, lean_no_iat | 42 |
| E4 few-shot adaptation | source + 0/1/5/10/100 % of target (all features, and stable features), and target-only | `shared4` | lean, lean_stable | 42, 7, 123 |
| E5 joint detector | A+B → A and B | `unified` (all attacks of both) and `family` | full, lean | 42 |
| E6 harmonised transfer | A→B, B→A (+ in-dataset test) | `shared4`, `shared_fine` | lean_stable, lean_domnorm, lean_stable_domnorm, full_stable_domnorm | 42, 7, 123 |
| E7 self-training | A→B, B→A (+ in-dataset test) | `shared4`, `shared_fine` | stable-feature model (round 0), self_train and cluster_self_train, rounds 1–2 | 42, 7, 123 |
| E8 ten learners | A→B, B→A (+ in-dataset test) | `shared4`, `shared_fine` | zoo (all features), zoo_stable (stable features) | 42, 7, 123 |
| E9 domain adaptation baselines | A→B, B→A (+ in-dataset test) | `shared4`, `shared_fine` | lean_coral, lean_iw, lean_stable_iw (compared with lean of E2 and lean_stable of E6) | 42, 7, 123 |
| E13 DANN baseline | A↔B (+ C directions if DIAD present) | `shared4`, `shared_fine` | NN and DANN, all vs. stable features | 42, 7, 123 |
| E14 adversarial feature removal | A↔B (+ C directions) | `shared4`, `shared_fine` | stable features refined until domain AUC ≤ 0.9 / 0.8 / 0.7; and from all features (≤ 0.8) | 42, 7, 123 |
| E15 fourth dataset, other lab | A/B/C ↔ D (TON_IoT), A+B→D, A+B+C→D | `shared4` | full, lean, lean_coral, lean_stable | 42, 7, 123 |
| E16 SHAP attribution | A→B, B→A | `shared4` | lean with all vs. stable features | 42, 7, 123 |
| E17 class-conditional shift | every pair of datasets | `shared4` families | KS per feature within each family (diagnosis; uses labels) | 42 |
| E18 DANN sensitivity | A↔B | `shared4`, `shared_fine` | DANN + stable features: 15 epochs ×0.3 / ×3 domain weight, 30 epochs | 42, 7, 123 |
| E19 class-conditional stable features (final) | A↔B (+ C directions) | `shared4`, `shared_fine` | stable (KS), stable_cc (KS within pseudo-label classes, label-free), stable_cc_oracle (true target labels, diagnosis only) | 42, 7, 123 |
| E20 sampling check (final) | A↔B, first rows vs. random rows of every file | `shared4`, `shared_fine` | lean with all vs. stable features | 42, 7, 123 |
| E12 learning curve | A→B, B→A (+ in-dataset test) with 5, 10, 25, 50, 100 % of the source training data | `shared4`, `shared_fine` | lean, lean_stable | 42, 7, 123 |
| E11 third dataset | A→C, C→A, B→C, C→B, and A+B→C, A+C→B, B+C→A | `shared4`, `shared_fine` | full, lean, lean_coral, lean_stable (two-source: lean, lean_stable) | 42, 7, 123 |
| E10 shift diagnostics | (a) A vs. B domain classifier; (b) A→B, B→A | (b) `shared4`, `shared_fine` | (a) all features and KS < 0.10 … 0.50; (b) lean_ks with KS threshold 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50 | 42, 7, 123 |

*full* = Phase 1 AegisGuard (balancing, Q-score selection, five models, soft voting).
*lean* = one LightGBM model, all 39 features, no balancing (the best simple setting from the Phase 1 ablation).
Benign-vs-attack (binary) results are derived from the `shared4` predictions.

**Why E6.** `shift_check.py` showed that several features with the same name are computed differently in
the two releases (e.g. `Number` is 100 for floods but about 10 for benign traffic in CIC-IoT 2023 and
about 9.5 for everything in CIC-IoMT 2024; `Header_Length`, `IAT` and `Variance` differ by orders of
magnitude). E6 removes such features automatically: a feature is kept only if the two-sample KS statistic
between the **unlabelled** training rows of both datasets is below 0.25 (`stable`). Optionally each dataset
is also mapped to [0, 1] with a quantile transform fitted on its own unlabelled training rows (`domnorm`).
Neither step uses target labels or target test data.

**E7** starts from the best label-free model of E6 (stable features only, one LightGBM) and
uses the unlabelled training traffic of the new network: (a) *self_train* adds rows whose predicted
probability is at least 0.9 with the predicted class as label, then retrains; (b) *cluster_self_train*
first groups the unlabelled rows with k-means (100 clusters, on quantile-scaled target features); a cluster whose predictions agree for at
least 60 % of its rows gives that label to all its rows (confidence at least 0.7), then retrains. At most
50,000 pseudo-labelled rows per class; 2 rounds. Target labels are only used to score the test set.
**E8** trains ten learners on the same data, each reported separately: the five AegisGuard models
(Random Forest, Extra Trees, LightGBM, XGBoost, CatBoost) plus Decision Tree, Logistic Regression,
k-NN (k = 5), Gaussian Naive Bayes and an MLP (128-64 hidden units, early stopping), and their soft-voting
ensemble. No balancing or feature selection. Logistic Regression and the MLP are trained on a stratified
sample of at most 150,000 rows and k-NN on at most 50,000 rows (they are slow on the full data). Each
learner is trained once with all 39 features and once with the stable features of E6.

**E9** compares the stable-feature method with two standard label-free domain-adaptation methods, all with
one LightGBM and no target labels: *CORAL* (Sun et al., AAAI 2016) maps the source features to the mean
and covariance of the unlabelled target rows; *importance weighting* (Bickel et al., JMLR 2009) weights each
source row by p(target|x)/p(source|x) from a logistic-regression domain classifier (weights clipped to
[0.1, 10], mean 1). The table also reports the domain AUC and the effective sample size of the weights.

**E10** (a) trains a LightGBM *domain classifier* to tell CIC-IoT 2023 rows from CIC-IoMT 2024 rows
(3-fold cross-validated AUC; 0.5 = the datasets look the same, 1.0 = every row reveals its dataset), with
all features and with the features kept at each KS threshold. (b) repeats the stable-feature model for KS
thresholds 0.10–0.50 to show how sensitive the results are to the 0.25 used in E6.

**E11** adds **C = CIC IoT-DIAD 2024** (flow-based CSVs in `data/DIAD.zip`, made with `get_diad.js`
(browser console on the DIAD "Browse dataset" page; downloads only the first 20 MB of each needed CSV, enough
for the 20,000 rows used) and `make_diad_zip.ps1` (packs them into the zip); a folder `data/DIAD/` with
the website's folder structure also works; labels come from the folder names because the CSV label column is empty). DIAD was produced
by CICFlowMeter (bidirectional flows), not by the packet-window extractor of A and B, so its 84 features are
mapped to the canonical names by meaning (`datasets.diad_to_canonical`):

| Canonical | DIAD (CICFlowMeter) |
|---|---|
| Header_Length | Fwd Header Length + Bwd Header Length |
| Protocol Type | Protocol |
| Rate | Flow Packets/s |
| fin/syn/rst/psh/ack/ece/cwr_flag_number | <flag> Flag Count / total packets (share of packets with the flag) |
| ack/syn/fin/rst_count | <flag> Flag Count |
| HTTP, HTTPS, DNS, Telnet, SMTP, SSH, IRC, DHCP | source or destination port 80/8080, 443, 53, 23, 25, 22, 6667/194, 67/68 |
| TCP, UDP, ICMP, IGMP | Protocol = 6, 17, 1, 2; IPv = 1 |
| Tot sum | Total Length of Fwd Packet + Total Length of Bwd Packet |
| Min, Max, AVG, Std, Variance | Packet Length Min, Max, Mean, Std, Variance |
| Tot size | Average Packet Size |
| IAT | Flow IAT Mean |
| Number | Total Fwd Packet + Total Bwd packets |
| Time_To_Live, ARP, LLC | no counterpart (missing; dropped whenever DIAD is involved) |

Flow ID, IP addresses, ports (except for the protocol indicators) and timestamps are never used as features.
DIAD has no official split, so it is split 80/20 per seed like CIC-IoT 2023 (first 20,000 rows per file,
duplicates removed). BruteForce, Mirai, Web-Based and DNS spoofing folders are ignored. E11 also trains a
domain classifier for every pair of datasets and records how many features are stable for every direction
(`e11_stable_features.csv`); if fewer than 3 features are stable, the stable-feature model is skipped.

**E13** adds the standard neural domain-adaptation baseline, DANN (Ganin et al., JMLR 2016): an MLP feature
extractor (128-64), a label head and a domain head behind a gradient-reversal layer, trained on labelled source
rows and unlabelled target rows (no target labels). "NN" is the same network without the domain head. Both are run
with all common features and with stable features. Requires PyTorch (`pip install torch`; uses the GPU if present).

**E14** refines the stable features with a label-free multivariate step: a domain classifier (source vs. target
rows) is trained repeatedly and the feature it relies on most (LightGBM gain) is dropped until its AUC is ≤ 0.9,
0.8 or 0.7 (at least 8 features kept). The removal path is saved in `e14_feature_path.csv`.

**E15** adds **D = TON_IoT** (UNSW Canberra; `Train_Test_Network.csv`, Zeek connection features), a dataset
from another lab and another feature extractor. Mapped features: protocol and service/port indicators,
`Number` = src_pkts + dst_pkts, `Tot sum` = src_ip_bytes + dst_ip_bytes, `AVG`/`Tot size` = bytes per packet,
`Rate` = packets / duration, `IAT` = duration / (packets - 1), `Header_Length` = IP bytes - payload bytes
(21 of 39 features). Labels: normal → BENIGN, dos/ddos → DoS/DDoS, scanning → reconnaissance, mitm → ARP-spoofing
family (TON_IoT's MITM attacks were made with Ettercap: ARP spoofing, ICMP redirection, port stealing, DHCP
spoofing). Other TON_IoT attacks are not used. 4-family task only (TON_IoT does not label techniques).
Put the file at `data/TON_IoT/Train_Test_Network.csv`.

**E16** measures how much of the LightGBM decision rests on the 12 shifted features (SHAP values from LightGBM's
`pred_contrib`, on 5,000 source and 5,000 target test rows), with all features and with stable features.

**E17** asks whether a shifted feature changed its *meaning* or only reflects a different *mix of attacks*: the
KS statistic is computed within each shared attack family (labels of both datasets are used, for diagnosis only).
**E18** checks how sensitive DANN is to its two main settings (domain-loss weight and training length).
`make_tables.py` also adds Holm-adjusted p-values to `stat_tests` and a `cost` table (training and prediction time).

**E12** checks whether the amount of training data changes the conclusions: the source training set is
sub-sampled (stratified per class) to 5, 10, 25, 50 and 100 %, and the lean model is trained with all
features and with stable features. If MCC stops improving well before 100 %, more data would not change the
results (in-dataset or cross-dataset).

`make_tables.py` also runs **Wilcoxon signed-rank tests** on paired cross-dataset MCC (E8: all vs. stable
features over learners × seeds; E9: stable features vs. each baseline over settings × seeds) → `stat_tests`.
E1, E3 and E5 now run all three seeds (seed 42 results are kept; only seeds 7 and 123 are added).

All decisions use validation data taken from the **training** datasets only; target test data is never
used for training, tuning or model selection.

## Folder layout

```
phase2/
├── README.md            this file
├── config.py            paths and settings (edit BASE_DIR)
├── datasets.py          loading, feature alignment, label mapping (both datasets)
├── aegis_core.py        the Phase 1 AegisGuard pipeline as reusable functions
├── check_data.py        Step 1: checks both datasets before any run
├── shift_check.py       feature-distribution shift between the datasets (KS statistic per feature)
├── run_experiments.py   Step 3: runs E1 to E5, resumable
└── make_tables.py       Step 4: builds all paper tables (CSV + LaTeX) and figures
```

## Setup

Same environment as Phase 1 (`pip install -r requirements.txt`, Python 3.11).

1. Keep `MERGED_CSV.zip` (CIC-IoT 2023) in `<BASE_DIR>\data\` as in Phase 1.
2. Download the **CSV** files of CIC-IoMT 2024 from <https://www.unb.ca/cic/datasets/iomt-dataset-2024.html>
   (WiFi and MQTT attacks, `train` and `test` folders) into `<BASE_DIR>\data\CICIoMT2024\`. Sub-folders are
   fine; Bluetooth/profiling files are skipped automatically.
3. Open `config.py` and set `BASE_DIR` (default `D:\ML_Research_Implementation`).

## Running (from the `phase2` folder, with the environment active)

```bash
python check_data.py                       # 1. ~1 min: file list, labels, shared features
python run_experiments.py --quick          # 2. ~5-10 min: smoke test on a tiny sample (results not valid)
python shift_check.py                      #    ~1 min: which features differ between the two datasets
python run_experiments.py --exp e1 e2      # 3. the real runs, one or more experiments at a time
python run_experiments.py --exp e3
python run_experiments.py --exp e4
python run_experiments.py --exp e5
python run_experiments.py --exp e6
python run_experiments.py --exp e7
python run_experiments.py --exp e8
python run_experiments.py --exp e9 e10
python run_experiments.py --exp e1 e3 e5     # adds seeds 7 and 123 (seed 42 is skipped)
python run_experiments.py --exp e11          # needs data/DIAD.zip (first run builds the DIAD cache)
python run_experiments.py --exp e12          # learning curve: 5-100 % of the training data
python run_experiments.py --exp e13 e14      # DANN baseline and adversarial feature removal
python run_experiments.py --exp e15 e16      # TON_IoT (data/TON_IoT/Train_Test_Network.csv) and SHAP
python run_experiments.py --exp e17 e18      # class-conditional shift and DANN sensitivity
python make_tables.py                      # 4. tables and figures for the paper
```

Each finished run is saved immediately and skipped on a restart, so the script can be stopped
(Ctrl+C) and started again. Use `--seeds 42` to run a single seed first.
Rough times on the Phase 1 laptop: E1 ~15 min, E2 ~1.5 h (3 seeds), E3 ~30 min, E4 ~45 min, E5 ~20 min,
E6 ~1 h (3 seeds), E7 ~45 min (3 seeds), E8 ~2–3 h (3 seeds; k-NN prediction is the slowest part), E9 ~1.5 h, E10 ~2 h, extra seeds for E1/E3/E5 ~2 h, E11 ~2 h.

## Outputs (`<BASE_DIR>\phase2_results\`)

* `e1.csv` … `e11.csv` (+ `e10_domain_classifier.csv`, `e11_domain_classifier.csv`, `e11_stable_features.csv`): one row per model and test set (accuracy, weighted precision/recall/F1, macro F1,
  MCC, macro FPR, benign false-alarm rate, attack detection rate, composite score, selected model,
  training rows, features, minutes, prediction time per 10,000 flows).
* `e*_per_class.csv`: F1 per class for the selected model.
* `confusion/`: confusion matrices of every run.
* `tables/`: summary tables as CSV and LaTeX (`\input{}` them in the paper).
* `figures/`: `fig_cross_dataset.png`, `fig_few_shot.png`, `fig_harmonisation.png`, `fig_self_training.png`, `fig_per_class_cross.png`,
  `fig_feature_shift.png` (from `shift_check.py`), `cm_*.png`.
* `e6_stable_features_AtoB.csv` / `_BtoA.csv`: KS statistic of every feature and whether it was kept.
* `feature_shift.csv`, `class_profile_distance.csv`: output of `shift_check.py`.
* `run_log.txt`: full log of every run.

## Reproducibility

* Seeds 42, 7 and 123 (`config.SEEDS`). Each seed changes the CIC-IoT 2023 split, resampling and models.
* CIC-IoMT 2024 uses its official train/test split. Exact duplicates are removed inside each split,
  and test rows identical to a training row are removed (no train/test leakage), as in Phase 1.
* CIC-IoT 2023 loading is identical to Phase 1 (`fast` mode, first 20,000 rows per file, duplicates
  removed). Set `CICIOT_MODE = 'enriched'` for one full pass with more real rows of rare attacks.
* Model parameters are identical to Phase 1 (`aegis_core.py`). GPU is used for XGBoost/CatBoost when
  available; GPU training is not bit-for-bit deterministic.


## Final run: E19 and E20

```
python run_experiments.py --exp e19 e20
python make_tables.py
```
No change to `config.py` is needed. **E19** (about 1–2 h): the stable-feature model gives pseudo-labels to unlabelled target
rows (confidence ≥ 0.9); the KS test is then repeated *within* each pseudo-label class, and features that differ within at
least half of the classes are also removed (they changed meaning even for the same kind of traffic). Still no target labels.
The oracle uses true target labels instead and only shows the upper bound. Outputs: `e19.csv`, `e19_feature_sets.csv`,
tables `e19_class_conditional`, Wilcoxon rows in `stat_tests`.
**E20** (first run reads every CSV once to draw 20,000 random rows per file, then cached as
`phase2_cache/ciciot_random_*.pkl` and `ciciomt_random_*.pkl`): repeats the main A↔B comparison with random rows instead of
the first rows. Outputs: `e20.csv`, tables `e20_sampling`, `e20_stable_overlap`, Wilcoxon row in `stat_tests`.
