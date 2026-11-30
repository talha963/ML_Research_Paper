"""
Phase 2 configuration. Edit the paths below, nothing else is required.

Folder layout expected on disk:
    BASE_DIR/
        data/MERGED_CSV.zip              CIC-IoT 2023 (same file as Phase 1, not extracted)
        data/CICIoMT2024/                CIC-IoMT 2024 CSV files (any sub-folders; train/ and test/ kept)
        phase2_results/                  created automatically: CSV tables, figures, logs
        phase2_cache/                    created automatically: cached loaded datasets
"""
import os

BASE_DIR = r'D:\ML\ML_Research_Implementation'

CICIOT_ZIP   = os.path.join(BASE_DIR, 'data', 'MERGED_CSV.zip')
CICIOMT_DIR  = os.path.join(BASE_DIR, 'data', 'CICIoMT2024')
RESULTS_DIR  = os.path.join(BASE_DIR, 'phase2_results')
DIAD_DIR     = os.path.join(BASE_DIR, 'data', 'DIAD.zip')
TON_PATH     = os.path.join(BASE_DIR, 'data', 'TON_IoT', 'train_test_network.csv')
CACHE_DIR    = os.path.join(BASE_DIR, 'phase2_cache')

# ---- loading -------------------------------------------------------------
# CIC-IoT 2023: 'fast' = first CICIOT_ROWS_PER_FILE rows of each CSV (identical to Phase 1)
#               'enriched' = one pass over ALL rows: CICIOT_NATURAL_FRACTION of every file as the
#                            natural sample + up to CICIOT_EXTRA_PER_CLASS extra real rows per class
#                            (training only). Gives far more real rows of rare attacks. First run is slow
#                            (one full pass), then cached.
CICIOT_MODE            = 'fast'
CICIOT_ROWS_PER_FILE   = 20000
CICIOT_NATURAL_FRACTION = 0.03
CICIOT_EXTRA_PER_CLASS  = 20000

# CIC-IoMT 2024: rows read per CSV file (files are per attack; many attacks are split over several files)
CICIOMT_ROWS_PER_FILE  = 20000
DIAD_ROWS_PER_FILE     = 20000
MIN_ROWS_PER_CLASS = 30       # classes with fewer rows are dropped (cannot be split three ways)

# ---- experiments ---------------------------------------------------------
SEEDS        = [42, 7, 123]   # main cross-dataset experiments are repeated over these seeds
FEW_SHOT_PCT = [0, 1, 5, 10, 100]   # % of the target training data added in the adaptation study
USE_GPU      = 'auto'         # 'auto' | True | False  (XGBoost / CatBoost)

for _p in (RESULTS_DIR, CACHE_DIR):
    os.makedirs(_p, exist_ok=True)
