"""
Step 1: check both datasets before running any experiment (takes about a minute).

    python check_data.py

Prints: every CIC-IoMT 2024 CSV file with the attack label read from its name, the train/test split,
how many of the 39 CIC-IoT 2023 features it contains, the shared feature list, and the label overlap.
Saves the file table to phase2_results/ciciomt_files.csv.
"""
import io, os, zipfile
import pandas as pd

import config as C
import datasets as D

print(f"CIC-IoT 2023 zip : {C.CICIOT_ZIP}  exists={os.path.exists(C.CICIOT_ZIP)}")
print(f"CIC-IoMT 2024    : {C.CICIOMT_DIR}  exists={os.path.exists(C.CICIOMT_DIR)}\n")

# ---- CIC-IoT 2023 columns and labels (first rows of each file)
with zipfile.ZipFile(C.CICIOT_ZIP) as z:
    files = sorted(f for f in z.namelist() if f.lower().endswith('.csv'))
    head = pd.read_csv(io.TextIOWrapper(z.open(files[0])), nrows=5)
colsA = set(D.canonical_columns(head.columns).values())
print(f"CIC-IoT 2023: {len(files)} CSV files, {len(colsA)} of 39 canonical features found")

# ---- CIC-IoMT 2024 files
t = D.scan_ciciomt2024(C.CICIOMT_DIR)
if t.empty:
    raise SystemExit("No CSV files found in CICIOMT_DIR. Check the path in config.py.")
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
print(f"\nCIC-IoMT 2024: {len(t)} CSV files ({t.usable.sum()} usable, {(~t.usable).sum()} skipped: "
      f"fewer than 30 matching features, e.g. Bluetooth/profiling files)\n")
print(t.to_string(index=False))
t.to_csv(os.path.join(C.RESULTS_DIR, 'ciciomt_files.csv'), index=False)

u = t[t.usable]
unknown = u[u.label.isna()]
if len(unknown):
    print("\n!!! These file names could not be mapped to an attack label. Send this list:")
    print("\n".join(unknown.file))

first = os.path.join(C.CICIOMT_DIR, u.file.iloc[0])
colsB_raw = pd.read_csv(first, nrows=0).columns
colsB = set(D.canonical_columns(colsB_raw).values())
shared = [f for f in D.CANONICAL_FEATURES if f in colsA and f in colsB]
print(f"\nShared features: {len(shared)} of 39")
print("Missing from CIC-IoMT 2024:", sorted(set(D.CANONICAL_FEATURES) - colsB) or 'none')
print("CIC-IoMT 2024 columns not used:", [c for c in colsB_raw if c not in D.canonical_columns(colsB_raw)])

print("\nLabels per split (number of files):")
print(u.groupby(['label', 'split']).size().unstack(fill_value=0).to_string())

labsB = set(u.label.dropna())
for s in ('shared4', 'shared_fine'):
    print(f"\nScheme '{s}': CIC-IoMT 2024 labels ->",
          sorted({D.SCHEMES[s](l) for l in labsB} - {None}))
print("\nCIC-IoMT 2024 attacks NOT in CIC-IoT 2023 (new attacks for the joint model):",
      sorted(l for l in labsB if D.family(l) == 'MQTT'))
print("\nCheck finished.")
