"""
Feature-shift check between CIC-IoT 2023 (A) and CIC-IoMT 2024 (B)   (about 1 minute)

    python shift_check.py

For each shared class (benign, DoS/DDoS, recon, ARP spoofing) and each of the 39 features it compares
the two datasets: medians, and the Kolmogorov-Smirnov statistic (0 = same distribution, 1 = no overlap).
Saves phase2_results/feature_shift.csv and phase2_results/figures/fig_feature_shift.png,
and prints the features that differ most. Uses the cached data from run_experiments.py.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

import config as C
import datasets as D

dfA, _ = D.load_ciciot2023(C.CICIOT_ZIP, C.CACHE_DIR, C.CICIOT_MODE, C.CICIOT_ROWS_PER_FILE,
                           C.CICIOT_NATURAL_FRACTION, C.CICIOT_EXTRA_PER_CLASS, 42, C.MIN_ROWS_PER_CLASS)
trB, teB = D.load_ciciomt2024(C.CICIOMT_DIR, C.CACHE_DIR, C.CICIOMT_ROWS_PER_FILE, C.MIN_ROWS_PER_CLASS)
B = pd.concat([trB, teB], ignore_index=True)
feats = [f for f in D.CANONICAL_FEATURES if f in dfA.columns and f in B.columns]

XA, yA = D.apply_scheme(dfA, 'shared4')
XB, yB = D.apply_scheme(B, 'shared4')
print("Class counts (shared4):")
print(pd.DataFrame({'CIC-IoT 2023': pd.Series(yA).value_counts(), 'CIC-IoMT 2024': pd.Series(yB).value_counts()}).to_string())

rng = np.random.default_rng(0)
rows = []
for cls in sorted(set(yA) & set(yB)):
    a, b = XA[yA == cls], XB[yB == cls]
    a = a.iloc[rng.choice(len(a), min(len(a), 5000), replace=False)]
    b = b.iloc[rng.choice(len(b), min(len(b), 5000), replace=False)]
    for f in feats:
        va, vb = a[f].dropna().to_numpy(), b[f].dropna().to_numpy()
        ks = ks_2samp(va, vb).statistic if len(va) and len(vb) else np.nan
        rows.append({'class': cls, 'feature': f, 'KS': ks,
                     'median_A': np.median(va) if len(va) else np.nan,
                     'median_B': np.median(vb) if len(vb) else np.nan,
                     'p95_A': np.percentile(va, 95) if len(va) else np.nan,
                     'p95_B': np.percentile(vb, 95) if len(vb) else np.nan})
shift = pd.DataFrame(rows)
shift.to_csv(os.path.join(C.RESULTS_DIR, 'feature_shift.csv'), index=False)

mean_ks = shift.groupby('feature')['KS'].mean().sort_values(ascending=False)
print("\nMean KS statistic per feature over the shared classes (1 = completely different):")
print(mean_ks.round(3).to_string())

pd.set_option('display.width', 220)
for cls in sorted(shift['class'].unique()):
    s = shift[shift['class'] == cls].sort_values('KS', ascending=False).head(8)
    print(f"\n{cls}: most shifted features")
    print(s[['feature', 'KS', 'median_A', 'median_B', 'p95_A', 'p95_B']].round(4).to_string(index=False))

# same-class similarity vs. cross-class: does a B class look more like a DIFFERENT A class?
print("\nNearest A class for each B class (median profile, log-scaled, Euclidean):")
lg = lambda v: np.sign(v) * np.log1p(np.abs(v))
medA = XA.assign(c=yA).groupby('c')[feats].median().apply(lg)
medB = XB.assign(c=yB).groupby('c')[feats].median().apply(lg)
dist = pd.DataFrame([[np.linalg.norm(medB.loc[b] - medA.loc[a]) for a in medA.index] for b in medB.index],
                    index=[f'B:{b}' for b in medB.index], columns=[f'A:{a}' for a in medA.index])
print(dist.round(2).to_string())
dist.to_csv(os.path.join(C.RESULTS_DIR, 'class_profile_distance.csv'))

os.makedirs(os.path.join(C.RESULTS_DIR, 'figures'), exist_ok=True)
fig, ax = plt.subplots(figsize=(7.5, 3))
mean_ks.plot(kind='bar', ax=ax, color='#4C72B0')
ax.set_ylabel('Mean KS statistic'); ax.set_ylim(0, 1)
ax.set_title('Feature distribution shift between CIC-IoT 2023 and CIC-IoMT 2024 (same classes)')
plt.xticks(rotation=75, fontsize=7); fig.tight_layout()
fig.savefig(os.path.join(C.RESULTS_DIR, 'figures', 'fig_feature_shift.png'), dpi=150)
print("\nSaved feature_shift.csv, class_profile_distance.csv and figures/fig_feature_shift.png")
