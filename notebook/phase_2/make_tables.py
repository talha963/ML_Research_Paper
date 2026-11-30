"""
Builds every table and figure for the Phase 2 paper from phase2_results/*.csv.

    python make_tables.py

Writes phase2_results/tables/*.csv and *.tex (LaTeX booktabs, ready for the IEEE template)
and phase2_results/figures/*.png. Prints a short summary of the main findings.
Only the model selected on validation data (composite score) is reported, as in Phase 1.
"""
import os, re, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config as C

R = C.RESULTS_DIR
TAB = os.path.join(R, 'tables'); FIG = os.path.join(R, 'figures')
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
METRICS = ['accuracy', 'f1_macro', 'mcc', 'benign_far', 'attack_detection']
NICE = {'accuracy': 'Acc.', 'f1_macro': 'Macro F1', 'mcc': 'MCC', 'benign_far': 'Benign FAR',
        'attack_detection': 'Attack det.', 'f1': 'Weighted F1'}
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})


def load(exp, per_class=False):
    p = os.path.join(R, f'{exp}{"_per_class" if per_class else ""}.csv')
    return pd.read_csv(p) if os.path.exists(p) else None


def selected(df):
    return df[(df['selected'] == True) & (~df['model'].str.contains('binary view'))].copy()


def mean_std(df, by, cols):
    g = df.groupby(by)[cols]
    m, s, n = g.mean(), g.std(), g.size()
    out = m.copy()
    for c in cols:
        out[c] = [f"{100*a:.2f} ± {100*b:.2f}" if n.loc[i] > 1 and not np.isnan(b) else f"{100*a:.2f}"
                  for i, a, b in zip(m.index, m[c], s[c])]
    out['seeds'] = n
    return out.reset_index()


def to_latex(df, path, caption, label):
    cols = list(df.columns)
    esc = lambda x: str(x).replace('%', r'\%').replace('_', r'\_').replace('±', r'$\pm$').replace('->', r'$\rightarrow$')
    lines = [r'\begin{table}[!t]', r'  \caption{' + caption + '}', r'  \label{' + label + '}',
             r'  \centering', r'  \footnotesize', r'  \begin{tabular}{@{}' + 'l' * 1 + 'r' * (len(cols) - 1) + '@{}}',
             r'    \toprule', '    ' + ' & '.join(r'\textbf{' + esc(c) + '}' for c in cols) + r' \\', r'    \midrule']
    for _, row in df.iterrows():
        lines.append('    ' + ' & '.join(esc(v) for v in row.values) + r' \\')
    lines += [r'    \bottomrule', r'  \end{tabular}', r'\end{table}']
    open(path, 'w', encoding='utf-8').write('\n'.join(lines))


def save(df, name, caption):
    df.to_csv(os.path.join(TAB, name + '.csv'), index=False)
    to_latex(df, os.path.join(TAB, name + '.tex'), caption, 'tab:' + name)
    print(f"\n=== {name}: {caption}\n" + df.to_string(index=False))


def strong_attacks(pc, thr=0.9):
    """Number of attack classes (not BENIGN) with F1 >= thr, per run_key and test."""
    a = pc[(pc['class'] != 'BENIGN') & (pc['support'] > 0)]          # only classes present in that test set
    return (a.assign(ok=a.f1 >= thr).groupby(['run_key', 'test'])
             .agg(attack_classes=('class', 'size'), detected_f1_90=('ok', 'sum')).reset_index())


# ===================================================================== E1
e1, p1 = load('e1'), load('e1', True)
if e1 is not None:
    s = selected(e1).merge(strong_attacks(p1), on=['run_key', 'test'], how='left')
    t = mean_std(s, ['train', 'variant'], ['accuracy', 'f1_macro', 'mcc'])
    extra = s.groupby(['train', 'variant']).agg(classes=('n_classes', 'first'), attacks=('attack_classes', 'first'),
                                                strong=('detected_f1_90', 'mean')).reset_index()
    t = t.merge(extra, on=['train', 'variant'])
    t['strong'] = t['strong'].round(1)
    t = t[['train', 'variant', 'classes', 'accuracy', 'f1_macro', 'mcc', 'attacks', 'strong', 'seeds']]
    t.columns = ['Dataset', 'Variant', 'Classes', 'Acc.', 'Macro F1', 'MCC', 'Attack classes', 'Attacks with F1>=0.9', 'Seeds']
    save(t, 'e1_in_dataset', 'In-dataset results on each dataset\'s own fine labels, mean $\\pm$ std over seeds (test set, \\%)')

# ===================================================================== E2
e2 = load('e2')
if e2 is not None:
    s = selected(e2)
    s['setting'] = np.where(s['test'].str.contains('cross'), 'cross', 'in-dataset')
    t = mean_std(s, ['scheme', 'direction', 'variant', 'setting'], METRICS)
    t.columns = ['Labels', 'Train->Test', 'Variant', 'Setting'] + [NICE[m] for m in METRICS] + ['Seeds']
    save(t, 'e2_cross_dataset', 'In-dataset vs.\\ cross-dataset performance, mean $\\pm$ std over seeds (\\%)')

    b = e2[e2['model'].str.contains('binary view')].copy()
    if len(b):
        b['setting'] = np.where(b['test'].str.contains('cross'), 'cross', 'in-dataset')
        tb = mean_std(b, ['direction', 'variant', 'setting'], ['accuracy', 'mcc', 'benign_far', 'attack_detection'])
        tb.columns = ['Train->Test', 'Variant', 'Setting', 'Acc.', 'MCC', 'Benign FAR', 'Attack det.', 'Seeds']
        save(tb, 'e2_binary_view', 'Benign vs.\\ attack view of the 4-family models (\\%)')

    # generalisation gap (in-dataset minus cross), per seed, then mean
    g = s.pivot_table(index=['scheme', 'direction', 'variant', 'seed'], columns='setting', values='mcc').reset_index()
    g['gap'] = g['in-dataset'] - g['cross']
    gg = g.groupby(['scheme', 'direction', 'variant'])['gap'].agg(['mean', 'std']).reset_index()
    gg['MCC drop (pp)'] = [f"{100*m:.1f} ± {100*sd:.1f}" if not np.isnan(sd) else f"{100*m:.1f}" for m, sd in zip(gg['mean'], gg['std'])]
    save(gg[['scheme', 'direction', 'variant', 'MCC drop (pp)']].rename(
        columns={'scheme': 'Labels', 'direction': 'Train->Test', 'variant': 'Variant'}),
        'e2_generalisation_gap', 'Generalisation gap: MCC in-dataset minus MCC cross-dataset (percentage points)')

    # figure: MCC in-dataset vs cross, shared4
    f = s[s.scheme == 'shared4'].groupby(['direction', 'variant', 'setting'])['mcc'].agg(['mean', 'std']).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    labels = [f"{d}\n{v}" for d in sorted(f.direction.unique()) for v in ('full', 'lean')]
    x = np.arange(len(labels)); w = 0.38
    for k, (st, col) in enumerate((('in-dataset', '#4C72B0'), ('cross', '#DD8452'))):
        vals = [f[(f.direction == d) & (f.variant == v) & (f.setting == st)] for d in sorted(f.direction.unique()) for v in ('full', 'lean')]
        ax.bar(x + (k - 0.5) * w, [100 * r['mean'].iloc[0] if len(r) else 0 for r in vals], w,
               yerr=[100 * np.nan_to_num(r['std'].iloc[0]) if len(r) else 0 for r in vals], label=st, color=col, capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('MCC (%)'); ax.set_ylim(-50, 105)
    ax.axhline(0, color='black', lw=0.7)
    ax.set_title('4-family task, in-dataset vs. cross-dataset\n(A = CIC-IoT 2023, B = CIC-IoMT 2024)', fontsize=9)
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_cross_dataset.png')); plt.close(fig)

# ===================================================================== E3
e3 = load('e3')
if e3 is not None:
    s = selected(e3); s = s[s.test.str.contains('cross')]
    order = ['full', 'no_balancing', 'all_features', 'single_lgbm', 'lean', 'lean_no_iat']
    t = mean_std(s, ['direction', 'variant'], ['accuracy', 'f1_macro', 'mcc'])
    mm = s.groupby(['direction', 'variant'])['mcc'].mean()
    t['Δ MCC vs full (pp)'] = [round(100 * (mm[(d, v)] - mm.get((d, 'full'), np.nan)), 2) for d, v in zip(t.direction, t.variant)]
    t['Features'] = [int(s[(s.direction == d) & (s.variant == v)].n_features.median()) for d, v in zip(t.direction, t.variant)]
    t['ms per 10k flows'] = [round(s[(s.direction == d) & (s.variant == v)].pred_ms_per_10k.mean(), 1) for d, v in zip(t.direction, t.variant)]
    t['o'] = t.variant.map({v: i for i, v in enumerate(order)}); t = t.sort_values(['direction', 'o'])
    t = t[['direction', 'variant', 'Features', 'accuracy', 'f1_macro', 'mcc', 'Δ MCC vs full (pp)', 'ms per 10k flows', 'seeds']]
    t.columns = ['Train->Test', 'Variant', 'Features', 'Acc.', 'Macro F1', 'MCC', 'Δ MCC vs full (pp)', 'ms per 10k flows', 'Seeds']
    save(t, 'e3_ablation_shift', 'Which AegisGuard stage helps under dataset shift (cross-dataset test), mean $\\pm$ std (\\%)')

# ===================================================================== E4
e4 = load('e4')
if e4 is not None:
    s = selected(e4)
    t = mean_std(s, ['direction', 'setting', 'target_pct'], ['accuracy', 'f1_macro', 'mcc'])
    t.columns = ['Train->Test', 'Training data', 'Target %', 'Acc.', 'Macro F1', 'MCC', 'Seeds']
    save(t, 'e4_few_shot', 'Adding a small share of target-network training data (target test set, \\%)')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, d in zip(axes, sorted(s.direction.unique())):
        for st, mk in (('source+target', 'o-'), ('source+target (stable features)', 'd-'), ('target-only', 's--')):
            q = s[(s.direction == d) & (s.setting == st)].groupby('target_pct')['mcc'].agg(['mean', 'std'])
            if len(q):
                xs = q.index.values.astype(float); xs[xs == 0] = 0.3
                ax.errorbar(xs, 100 * q['mean'], yerr=100 * q['std'].fillna(0), fmt=mk, capsize=2, label=st)
        ax.set_xscale('log'); ax.set_xticks([0.3, 1, 5, 10, 100]); ax.set_xticklabels(['0', '1', '5', '10', '100'])
        ax.set_xlabel('Target training data used (%)'); ax.set_title(d); ax.grid(alpha=.3)
    axes[0].set_ylabel('MCC on target test (%)'); axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_few_shot.png')); plt.close(fig)

# ===================================================================== E5 vs E1
e5, p5 = load('e5'), load('e5', True)
if e5 is not None:
    s = selected(e5).merge(strong_attacks(p5), on=['run_key', 'test'], how='left')
    t = mean_std(s, ['scheme', 'variant', 'test'], ['accuracy', 'f1_macro', 'mcc'])
    extra = s.groupby(['scheme', 'variant', 'test']).agg(classes=('n_classes', 'first'), attacks=('attack_classes', 'first'),
                                                         strong=('detected_f1_90', 'mean')).reset_index()
    t = t.merge(extra, on=['scheme', 'variant', 'test']); t['strong'] = t['strong'].round(1)
    t = t[['scheme', 'variant', 'test', 'classes', 'accuracy', 'f1_macro', 'mcc', 'attacks', 'strong', 'seeds']]
    t.columns = ['Labels', 'Variant', 'Test set', 'Classes (joint)', 'Acc.', 'Macro F1', 'MCC', 'Attack classes in test', 'Attacks with F1>=0.9', 'Seeds']
    save(t, 'e5_joint_model', 'One joint detector trained on both datasets, mean $\\pm$ std over seeds (\\%)')
    u = p5[(p5.scheme == 'unified') & (p5['class'] != 'BENIGN') & (p5['support'] > 0)]   # absent attacks left blank
    if len(u):
        pv = u.pivot_table(index='class', columns=['variant', 'test'], values='f1', aggfunc='mean').round(3)
        pv.to_csv(os.path.join(TAB, 'e5_per_attack_f1.csv'))
        print("\n=== e5_per_attack_f1 (joint model, F1 per attack type)\n" + pv.to_string())

# ===================================================================== E6 vs E2 (harmonisation)
e6 = load('e6')
if e6 is not None and e2 is not None:
    both = pd.concat([selected(e2), selected(e6)], ignore_index=True)
    both = both[both.test.str.contains('cross')]
    order = ['full', 'lean', 'lean_stable', 'lean_domnorm', 'lean_stable_domnorm', 'full_stable_domnorm']
    both = both[both.variant.isin(order)]
    t = mean_std(both, ['scheme', 'direction', 'variant'], ['accuracy', 'f1_macro', 'mcc'])
    t['o'] = t['variant'].map({v: i for i, v in enumerate(order)})
    t = t.sort_values(['scheme', 'direction', 'o']).drop(columns='o')
    feats_n = both.groupby('variant')['n_features'].median()
    t.insert(3, 'Features', t['variant'].map(feats_n).astype(int))
    t.columns = ['Labels', 'Train->Test', 'Variant', 'Features', 'Acc.', 'Macro F1', 'MCC', 'Seeds']
    save(t, 'e6_harmonisation', 'Cross-dataset results: naive transfer (E2) vs.\\ label-free harmonisation (E6), mean $\\pm$ std (\\%)')

    f = both[both.scheme == 'shared4'].groupby(['direction', 'variant'])['mcc'].agg(['mean', 'std']).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3))
    dirs = sorted(f.direction.unique()); w = 0.8 / len(order)
    for k, v in enumerate(order):
        q = [f[(f.direction == d) & (f.variant == v)] for d in dirs]
        ax.bar(np.arange(len(dirs)) + (k - len(order) / 2 + 0.5) * w,
               [100 * x['mean'].iloc[0] if len(x) else 0 for x in q], w,
               yerr=[100 * np.nan_to_num(x['std'].iloc[0]) if len(x) else 0 for x in q], capsize=2, label=v)
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(range(len(dirs))); ax.set_xticklabels(dirs); ax.set_ylabel('Cross-dataset MCC (%)')
    ax.set_title('4-family task: naive transfer vs. label-free harmonisation')
    ax.legend(fontsize=7, frameon=False, ncol=3); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_harmonisation.png')); plt.close(fig)

for f in sorted(glob.glob(os.path.join(R, 'e6_stable_features_*.csv'))):
    sf = pd.read_csv(f)
    print(f"\n=== {os.path.basename(f)}: kept {sf.kept.sum()} of {len(sf)} features")
    print(sf.round(3).to_string(index=False))

# ===================================================================== E7 self-training
e7 = load('e7')
if e7 is not None:
    s = selected(e7); s = s[s.test.str.contains('cross')]
    s['method'] = s.variant.str.replace(r'_r\d+$', '', regex=True)
    s['round'] = s.variant.str.extract(r'_r(\d+)$')[0].astype(int)
    t = mean_std(s, ['scheme', 'direction', 'method', 'round'], ['accuracy', 'f1_macro', 'mcc'])
    t.columns = ['Labels', 'Train->Test', 'Method', 'Round', 'Acc.', 'Macro F1', 'MCC', 'Seeds']
    save(t, 'e7_self_training', 'Self-training on unlabelled target traffic (round 0 = stable-feature model of E6), mean $\\pm$ std (\\%)')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    q = s[s.scheme == 'shared4']
    for ax, d in zip(axes, sorted(q.direction.unique())):
        base = q[(q.direction == d) & (q['round'] == 0)].mcc
        for meth, mk in (('self_train', 'o-'), ('cluster_self_train', 's--')):
            g = q[(q.direction == d) & (q.method == meth)].groupby('round')['mcc'].agg(['mean', 'std'])
            g.loc[0] = [base.mean(), base.std()]; g = g.sort_index()
            ax.errorbar(g.index, 100 * g['mean'], yerr=100 * g['std'].fillna(0), fmt=mk, capsize=2, label=meth)
        ax.set_title(d); ax.set_xlabel('Self-training round'); ax.set_xticks(sorted(q['round'].unique())); ax.grid(alpha=.3)
    axes[0].set_ylabel('Cross-dataset MCC (%)'); axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_self_training.png')); plt.close(fig)

# ===================================================================== E8 ten learners
e8 = load('e8')
if e8 is not None:
    m = e8[~e8['model'].str.contains('binary view')].copy()          # every learner, not only the selected one
    m['setting'] = np.where(m['test'].str.contains('cross'), 'cross', 'in-dataset')
    m['feature_set'] = np.where(m['variant'] == 'zoo_stable', 'stable', 'all')
    m = m[~((m.setting == 'in-dataset') & (m.feature_set == 'stable'))]   # in-dataset reported with all features
    m['col'] = m['direction'] + ' ' + np.where(m.setting == 'in-dataset', 'in-dataset',
                                               'cross, ' + m['feature_set'] + ' features')
    order_models = ['Random Forest', 'Extra Trees', 'LightGBM', 'XGBoost', 'CatBoost', 'Decision Tree',
                    'Logistic Regression', 'k-NN', 'Naive Bayes', 'MLP', 'Ensemble (soft vote)']
    cols = ['A->B in-dataset', 'A->B cross, all features', 'A->B cross, stable features',
            'B->A in-dataset', 'B->A cross, all features', 'B->A cross, stable features']
    for scheme, label in (('shared4', '4 families'), ('shared_fine', '10 shared techniques')):
        q = m[m.scheme == scheme]
        if not len(q):
            continue
        g = q.groupby(['model', 'col'])['mcc'].agg(['mean', 'std', 'size'])
        txt = g.apply(lambda r: f"{100*r['mean']:.1f} ± {100*r['std']:.1f}" if r['size'] > 1 else f"{100*r['mean']:.1f}", axis=1)
        tab = txt.unstack('col').reindex(index=[x for x in order_models if x in txt.index.get_level_values(0)],
                                         columns=[c for c in cols if c in txt.index.get_level_values(1)])
        tab = tab.reset_index().rename(columns={'model': 'Model'})
        save(tab, f'e8_models_{scheme}', f'MCC of ten learners, {label}: in-dataset and cross-dataset with all vs.\\ stable features, mean $\\pm$ std (\\%)')
        mean_tab = g['mean'].unstack('col')
        a, b = 'cross, all features', 'cross, stable features'
        for d in ('A->B', 'B->A'):
            if f'{d} {a}' in mean_tab and f'{d} {b}' in mean_tab:
                diff = (mean_tab[f'{d} {b}'] - mean_tab[f'{d} {a}']).drop('Ensemble (soft vote)', errors='ignore')
                print(f"  {scheme} {d}: stable features improve cross MCC for {(diff > 0).sum()} of {len(diff)} learners "
                      f"(median change {100*diff.median():+.1f} pp); cross MCC with all features ranges "
                      f"{100*mean_tab[f'{d} {a}'].min():.1f} to {100*mean_tab[f'{d} {a}'].max():.1f}")

    q = m[(m.scheme == 'shared4') & (m.setting == 'cross')]
    if len(q):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
        for ax, d in zip(axes, ('A->B', 'B->A')):
            g = q[q.direction == d].groupby(['model', 'feature_set'])['mcc'].agg(['mean', 'std']).reset_index()
            names = [x for x in order_models if x in set(g.model)]
            y = np.arange(len(names))
            for fs, mk, col, off in (('all', 'o', '#DD8452', -0.15), ('stable', 's', '#08519c', 0.15)):
                r = g[g.feature_set == fs].set_index('model').reindex(names)
                ax.errorbar(100 * r['mean'], y + off, xerr=100 * r['std'].fillna(0), fmt=mk, color=col,
                            capsize=2, ms=4, label=f'{fs} features')
            ax.axvline(0, color='black', lw=0.6); ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7)
            ax.set_title(d.replace('->', '→')); ax.set_xlabel('Cross-dataset MCC (%)'); ax.grid(axis='x', alpha=.3)
        axes[0].invert_yaxis()                       # shared y axis: invert once
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=8, ncol=2, loc='lower center')
        fig.suptitle('4-family task: every learner, all vs. stable features', fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, 'fig_models_cross.png')); plt.close(fig)


# ===================================================================== E9 vs E2/E6: established domain adaptation
e9 = load('e9')
if e9 is not None:
    parts = [selected(e9)]
    if e2 is not None: parts.append(selected(e2)[lambda d: d.variant == 'lean'])
    if e6 is not None: parts.append(selected(e6)[lambda d: d.variant == 'lean_stable'])
    q = pd.concat(parts, ignore_index=True); q = q[q.test.str.contains('cross')]
    order = ['lean', 'lean_coral', 'lean_iw', 'lean_stable', 'lean_stable_iw']
    nice = {'lean': 'No adaptation', 'lean_coral': 'CORAL', 'lean_iw': 'Importance weighting',
            'lean_stable': 'Stable features (ours)', 'lean_stable_iw': 'Stable features + importance weighting'}
    t = mean_std(q[q.variant.isin(order)], ['scheme', 'direction', 'variant'], ['accuracy', 'f1_macro', 'mcc'])
    t['o'] = t.variant.map({v: i for i, v in enumerate(order)}); t = t.sort_values(['scheme', 'direction', 'o']).drop(columns='o')
    if 'domain_auc' in e9:
        diag = selected(e9).groupby(['scheme', 'direction', 'variant'])[['domain_auc', 'iw_ess']].mean().reset_index()
        t = t.merge(diag, on=['scheme', 'direction', 'variant'], how='left')
        t['domain_auc'] = t['domain_auc'].round(3); t['iw_ess'] = (100 * t['iw_ess']).round(1)
    t['variant'] = t['variant'].map(nice)
    t.columns = ['Labels', 'Train->Test', 'Method', 'Acc.', 'Macro F1', 'MCC', 'Seeds'] + \
                (['Domain AUC', 'Eff. sample size (%)'] if 'domain_auc' in t else [])
    save(t, 'e9_domain_adaptation', 'Cross-dataset MCC: stable features vs.\\ established label-free domain adaptation, mean $\\pm$ std (\\%)')

# ===================================================================== E10 domain classifier + KS sweep
dc_path = os.path.join(R, 'e10_domain_classifier.csv')
if os.path.exists(dc_path):
    dc = pd.read_csv(dc_path)
    g = dc.groupby('feature_set', sort=False).agg(n=('n_features', 'median'), auc=('domain_auc', 'mean'),
                                                   auc_sd=('domain_auc', 'std'), acc=('domain_acc', 'mean'),
                                                   top=('top_features', 'first')).reset_index()
    g['AUC'] = [f"{a:.3f} ± {b:.3f}" if not np.isnan(b) else f"{a:.3f}" for a, b in zip(g.auc, g.auc_sd)]
    g['Acc. (%)'] = (100 * g.acc).round(1)
    t = g[['feature_set', 'n', 'AUC', 'Acc. (%)', 'top']]
    t.columns = ['Features', 'Count', 'Domain AUC', 'Domain acc. (%)', 'Most telling features (seed 1)']
    save(t, 'e10_domain_classifier', 'How easily a classifier tells CIC-IoT 2023 rows from CIC-IoMT 2024 rows (0.5 = indistinguishable)')

e10 = load('e10')
if e10 is not None:
    s = selected(e10); s = s[s.test.str.contains('cross')]
    t = mean_std(s, ['scheme', 'direction', 'ks_threshold'], ['mcc'])
    t.insert(3, 'Features', [int(s[(s.scheme == a) & (s.direction == b) & (s.ks_threshold == c)].n_features.median())
                             for a, b, c in zip(t.scheme, t.direction, t.ks_threshold)])
    t.columns = ['Labels', 'Train->Test', 'KS threshold', 'Features', 'Cross MCC', 'Seeds']
    save(t, 'e10_ks_sweep', 'Sensitivity of the stable-feature method to the KS threshold (cross-dataset MCC, \\%)')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, sc, title in zip(axes, ('shared4', 'shared_fine'), ('4 families', '10 shared techniques')):
        for d, mk in (('A->B', 'o-'), ('B->A', 's--')):
            g = s[(s.scheme == sc) & (s.direction == d)].groupby('ks_threshold')['mcc'].agg(['mean', 'std'])
            if len(g):
                ax.errorbar(g.index, 100 * g['mean'], yerr=100 * g['std'].fillna(0), fmt=mk, capsize=2, label=d.replace('->', '→'))
        ax.axvline(0.25, color='grey', lw=0.7, ls=':'); ax.set_title(title); ax.set_xlabel('KS threshold'); ax.grid(alpha=.3)
    axes[0].set_ylabel('Cross-dataset MCC (%)'); axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_ks_sweep.png')); plt.close(fig)


# ===================================================================== E11 third dataset (DIAD)
e11 = load('e11')
if e11 is not None:
    s11 = selected(e11)
    cr = s11[s11.test.str.contains('cross')]
    order = ['full', 'lean', 'lean_coral', 'lean_stable']
    t = mean_std(cr, ['scheme', 'direction', 'variant'], ['accuracy', 'f1_macro', 'mcc'])
    t['o'] = t.variant.map({v: i for i, v in enumerate(order)})
    t['src_n'] = t.direction.str.count(r'\+')
    t = t.sort_values(['scheme', 'src_n', 'direction', 'o']).drop(columns=['o', 'src_n'])
    t.insert(3, 'Features', [int(cr[(cr.scheme == a) & (cr.direction == b) & (cr.variant == c)].n_features.median())
                             for a, b, c in zip(t.scheme, t.direction, t.variant)])
    t.columns = ['Labels', 'Train->Test', 'Variant', 'Features', 'Acc.', 'Macro F1', 'MCC', 'Seeds']
    save(t, 'e11_third_dataset', 'Transfer with a third dataset (C = CIC IoT-DIAD 2024, other feature extractor) and leave-one-dataset-out training, cross-dataset test, mean $\\pm$ std (\\%)')

    ind = s11[s11.test.str.contains('in-dataset') & (s11.direction == 'C->A')]       # one direction = one run per seed
    if len(ind):
        ti = mean_std(ind, ['scheme', 'variant'], ['accuracy', 'f1_macro', 'mcc'])
        ti.columns = ['Labels', 'Variant', 'Acc.', 'Macro F1', 'MCC', 'Seeds']
        save(ti, 'e11_diad_in_dataset', 'In-dataset results on CIC IoT-DIAD 2024 (common features, test split, \\%)')

    # 3 x 3 transfer matrix (rows = training dataset, columns = test dataset), A<->B taken from E2 / E6
    def cell(src, tgt, variant, scheme):
        if src == tgt:
            pool = [x for x in (e11, e2 if variant in ('lean', 'full') else e6) if x is not None]
            q = pd.concat([selected(x) for x in pool], ignore_index=True)
            q = q[(q.scheme == scheme) & (q.variant == variant) & q.direction.str.startswith(src + '->') &
                  ~q.direction.str.contains(r'\+') & q.test.str.contains('in-dataset')]
        else:
            src_df = e11 if 'C' in (src, tgt) else (e2 if variant in ('lean', 'full') else e6)
            if src_df is None:
                return np.nan
            q = selected(src_df)
            q = q[(q.scheme == scheme) & (q.variant == variant) & (q.direction == f'{src}->{tgt}') & q.test.str.contains('cross')]
        return 100 * q.mcc.mean() if len(q) else np.nan
    labels = {'A': 'CIC-IoT\n2023', 'B': 'CIC-IoMT\n2024', 'C': 'DIAD\n2024'}
    for scheme in ('shared4', 'shared_fine'):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.1))
        for ax, (variant, title) in zip(axes, (('lean', 'all common features'), ('lean_stable', 'stable features'))):
            M = np.array([[cell(r, c, variant, scheme) for c in 'ABC'] for r in 'ABC'])
            im = ax.imshow(M, cmap='RdYlGn', vmin=-40, vmax=100)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, '–' if np.isnan(M[i, j]) else f"{M[i, j]:.0f}", ha='center', va='center', fontsize=9)
            ax.set_xticks(range(3)); ax.set_xticklabels([labels[k] for k in 'ABC'], fontsize=7)
            ax.set_yticks(range(3)); ax.set_yticklabels([labels[k] for k in 'ABC'], fontsize=7)
            ax.set_xlabel('Tested on'); ax.set_title(title, fontsize=9)
        axes[0].set_ylabel('Trained on'); axes[1].set_yticklabels([])
        fig.colorbar(im, ax=axes, shrink=0.8, label='MCC (%)')
        fig.suptitle(f"Transfer matrix, {'4 families' if scheme == 'shared4' else '10 shared techniques'} (diagonal = in-dataset)", fontsize=9)
        fig.savefig(os.path.join(FIG, f'fig_transfer_matrix_{scheme}.png'), bbox_inches='tight'); plt.close(fig)

sf11 = os.path.join(R, 'e11_stable_features.csv')
if os.path.exists(sf11):
    sf = pd.read_csv(sf11).groupby('direction').agg(common=('common', 'median'), stable=('stable', 'median'),
                                                     kept=('kept', 'first')).reset_index()
    sf.columns = ['Train->Test', 'Common features', 'Stable features (KS < 0.25)', 'Kept (seed 1)']
    save(sf, 'e11_stable_features', 'Features available and stable for each transfer direction')

dc11 = os.path.join(R, 'e11_domain_classifier.csv')
if os.path.exists(dc11):
    dc = pd.read_csv(dc11)
    g = dc.groupby(['pair', 'feature_set']).agg(n=('n_features', 'median'), auc=('domain_auc', 'mean'),
                                                 sd=('domain_auc', 'std')).reset_index()
    g['Domain AUC'] = [f"{a:.3f} ± {b:.3f}" if not np.isnan(b) else f"{a:.3f}" for a, b in zip(g.auc, g.sd)]
    g = g[['pair', 'feature_set', 'n', 'Domain AUC']]; g.columns = ['Datasets', 'Features', 'Count', 'Domain AUC']
    save(g, 'e11_domain_classifier', 'Separability of each pair of datasets (domain classifier AUC; 0.5 = indistinguishable)')


# ===================================================================== E12 learning curve (amount of training data)
e12 = load('e12')
if e12 is not None:
    s12 = selected(e12)
    s12['setting'] = np.where(s12.test.str.contains('cross'), 'cross', 'in-dataset')
    t = mean_std(s12, ['scheme', 'direction', 'variant', 'setting', 'train_pct'], ['mcc'])
    rows = s12.groupby(['scheme', 'direction', 'variant', 'setting', 'train_pct'])['train_rows'].median().astype(int).values
    t.insert(5, 'Training rows', rows)
    t.columns = ['Labels', 'Train->Test', 'Features', 'Setting', 'Train %', 'Training rows', 'MCC', 'Seeds']
    t['Features'] = t['Features'].map({'lean': 'all', 'lean_stable': 'stable'})
    save(t, 'e12_learning_curve', 'Effect of the amount of source training data (stratified sub-samples), mean $\\pm$ std MCC (\\%)')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    style = {('lean', 'in-dataset'): ('o-', '#4C72B0', 'all features, in-dataset'),
             ('lean', 'cross'): ('o--', '#DD8452', 'all features, cross'),
             ('lean_stable', 'in-dataset'): ('s-', '#55A868', 'stable features, in-dataset'),
             ('lean_stable', 'cross'): ('s--', '#C44E52', 'stable features, cross')}
    for ax, sc, title in zip(axes, ('shared4', 'shared_fine'), ('4 families', '10 shared techniques')):
        for d, alpha in (('A->B', 1.0), ('B->A', 0.45)):
            for (v, st), (mk, col, lab) in style.items():
                g = s12[(s12.scheme == sc) & (s12.direction == d) & (s12.variant == v) & (s12.setting == st)] \
                    .groupby('train_pct')['mcc'].agg(['mean', 'std'])
                if len(g):
                    ax.errorbar(g.index, 100 * g['mean'], yerr=100 * g['std'].fillna(0), fmt=mk, color=col, alpha=alpha,
                                capsize=2, ms=3, label=f"{d.replace('->', '→')}, {lab}")
        ax.set_xscale('log'); ax.set_xticks([5, 10, 25, 50, 100]); ax.set_xticklabels(['5', '10', '25', '50', '100'])
        ax.axhline(0, color='black', lw=0.6); ax.set_xlabel('Source training data used (%)'); ax.set_title(title); ax.grid(alpha=.3)
    axes[0].set_ylabel('MCC (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=2, loc='lower center')
    fig.tight_layout(rect=(0, 0.22, 1, 1)); fig.savefig(os.path.join(FIG, 'fig_learning_curve.png')); plt.close(fig)


# ===================================================================== E13 DANN / E14 adversarial removal
def _ref_lightgbm():
    """Cross-dataset rows of LightGBM with all features (lean) and stable features (lean_stable), every direction."""
    parts = []
    for df, keep in ((e2 if 'e2' in globals() else None, ['lean']), (load('e6'), ['lean_stable']),
                     (load('e11'), ['lean', 'lean_stable'])):
        if df is not None:
            q = selected(df); q = q[q.variant.isin(keep) & q.test.str.contains('cross') & ~q.direction.str.contains(r'\+')]
            parts.append(q)
    return pd.concat(parts, ignore_index=True) if parts else None

ref = _ref_lightgbm()
e13 = load('e13')
if e13 is not None:
    m = e13[(e13.model.isin(['NN', 'DANN'])) & e13.test.str.contains('cross')].copy()
    m['method'] = m.model + np.where(m.variant == 'dann_stable', ' + stable', '')
    q = m[['scheme', 'direction', 'method', 'seed', 'mcc']]
    if ref is not None:
        r = ref.copy(); r['method'] = r.variant.map({'lean': 'LightGBM', 'lean_stable': 'LightGBM + stable'})
        q = pd.concat([q, r[['scheme', 'direction', 'method', 'seed', 'mcc']]], ignore_index=True)
    order = ['NN', 'DANN', 'LightGBM', 'NN + stable', 'DANN + stable', 'LightGBM + stable']
    g = q.groupby(['scheme', 'direction', 'method'])['mcc'].agg(['mean', 'std', 'size']).reset_index()
    g['v'] = [f"{100*a:.1f} ± {100*b:.1f}" if n > 1 else f"{100*a:.1f}" for a, b, n in zip(g['mean'], g['std'], g['size'])]
    t = g.pivot_table(index=['scheme', 'direction'], columns='method', values='v', aggfunc='first')
    t = t[[c for c in order if c in t.columns]].reset_index()
    t.columns = ['Labels', 'Train->Test'] + list(t.columns[2:])
    save(t, 'e13_dann', 'Cross-dataset MCC: DANN vs.\\ the same network without adaptation (NN) and LightGBM, all vs.\\ stable features, mean $\\pm$ std (\\%)')
    E13Q = q

e14 = load('e14')
if e14 is not None:
    s14 = selected(e14); s14 = s14[s14.test.str.contains('cross')]
    q = s14[['scheme', 'direction', 'variant', 'seed', 'mcc', 'n_kept', 'domain_auc_final']]
    if ref is not None:
        r = ref[ref.variant == 'lean_stable'].copy(); r['variant'] = 'stable (KS only)'
        r['n_kept'] = r['n_features']; r['domain_auc_final'] = np.nan
        q = pd.concat([q, r[['scheme', 'direction', 'variant', 'seed', 'mcc', 'n_kept', 'domain_auc_final']]], ignore_index=True)
    order = ['stable (KS only)', 'stable_adv0.9', 'stable_adv0.8', 'stable_adv0.7', 'all_adv0.8']
    g = q.groupby(['scheme', 'direction', 'variant']).agg(mean=('mcc', 'mean'), std=('mcc', 'std'), n=('mcc', 'size'),
                                                          feats=('n_kept', 'median'), auc=('domain_auc_final', 'mean')).reset_index()
    g['MCC'] = [f"{100*a:.1f} ± {100*b:.1f}" if n > 1 else f"{100*a:.1f}" for a, b, n in zip(g['mean'], g['std'], g['n'])]
    g['o'] = g.variant.map({v: i for i, v in enumerate(order)}); g = g.sort_values(['scheme', 'direction', 'o'])
    t = g[['scheme', 'direction', 'variant', 'feats', 'auc', 'MCC']].copy()
    t['feats'] = t.feats.round(0); t['auc'] = t.auc.round(3)
    t.columns = ['Labels', 'Train->Test', 'Features', 'Kept', 'Domain AUC', 'Cross MCC']
    save(t, 'e14_adversarial_removal', 'Stable features refined by adversarial feature removal (domain AUC after removal; LightGBM), mean $\\pm$ std (\\%)')
    E14Q = q
    fp = os.path.join(R, 'e14_feature_path.csv')
    if os.path.exists(fp):
        path = pd.read_csv(fp)
        path = path[path.start == 'stable']
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for d, g2 in path[path.seed == path.seed.min()].groupby('direction'):
            ax.plot(g2.n_features, g2.domain_auc, marker='o', ms=3, label=d.replace('->', '→'))
        ax.invert_xaxis(); ax.set_xlabel('Features kept'); ax.set_ylabel('Domain-classifier AUC')
        for t_ in (0.9, 0.8, 0.7): ax.axhline(t_, color='grey', lw=0.5, ls=':')
        ax.grid(alpha=.3); ax.legend(fontsize=6, frameon=False); fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'fig_adversarial_path.png')); plt.close(fig)


# ===================================================================== E15 TON_IoT (other lab)
e15 = load('e15')
if e15 is not None:
    c15 = selected(e15); c15 = c15[c15.test.str.contains('cross')]
    order = ['full', 'lean', 'lean_coral', 'lean_stable']
    t = mean_std(c15, ['direction', 'variant'], ['accuracy', 'f1_macro', 'mcc'])
    t['o'] = t.variant.map({v: i for i, v in enumerate(order)}); t['n'] = t.direction.str.count(r'\+')
    t = t.sort_values(['n', 'direction', 'o']).drop(columns=['o', 'n'])
    t.insert(2, 'Features', [int(c15[(c15.direction == d) & (c15.variant == v)].n_features.median()) for d, v in zip(t.direction, t.variant)])
    t.columns = ['Train->Test', 'Variant', 'Features', 'Acc.', 'Macro F1', 'MCC', 'Seeds']
    save(t, 'e15_ton_iot', 'Transfer to and from TON\\_IoT (D, other lab, Zeek features), 4 families, cross-dataset, mean $\\pm$ std (\\%)')
    ind = selected(e15); ind = ind[ind.test.str.contains('in-dataset') & (ind.direction == 'D->A')]
    if len(ind):
        ti = mean_std(ind, ['variant'], ['accuracy', 'f1_macro', 'mcc'])
        ti.columns = ['Variant', 'Acc.', 'Macro F1', 'MCC', 'Seeds']
        save(ti, 'e15_ton_in_dataset', 'In-dataset results on TON\\_IoT (4 families, mapped features, \\%)')
for name, cap in (('e15_domain_classifier', 'Separability of TON\\_IoT from each CIC dataset (domain AUC)'),
                  ('e15_stable_features', 'Features available and stable for each TON\\_IoT direction')):
    fpath = os.path.join(R, name + '.csv')
    if os.path.exists(fpath):
        d = pd.read_csv(fpath)
        if 'domain_auc' in d:
            g = d.groupby(['pair', 'feature_set']).agg(n=('n_features', 'median'), auc=('domain_auc', 'mean'),
                                                        sd=('domain_auc', 'std')).reset_index()
            g['Domain AUC'] = [f"{a:.3f} ± {b:.3f}" if not np.isnan(b) else f"{a:.3f}" for a, b in zip(g.auc, g.sd)]
            g = g[['pair', 'feature_set', 'n', 'Domain AUC']]; g.columns = ['Datasets', 'Features', 'Count', 'Domain AUC']
        else:
            g = d.groupby('direction').agg(common=('common', 'median'), stable=('stable', 'median'), kept=('kept', 'first')).reset_index()
            g.columns = ['Train->Test', 'Common', 'Stable', 'Kept (seed 1)']
        save(g, name, cap)

# ===================================================================== E16 SHAP attribution
sp = os.path.join(R, 'e16_shap.csv')
if os.path.exists(sp):
    sh = pd.read_csv(sp)
    agg = sh[sh.shifted].groupby(['direction', 'feature_set', 'rows', 'seed'])['shap_share'].sum().reset_index()
    full = sh.groupby(['direction', 'feature_set', 'rows', 'seed']).size().reset_index()[['direction', 'feature_set', 'rows', 'seed']]
    agg = full.merge(agg, how='left').fillna({'shap_share': 0.0})
    t = agg.groupby(['direction', 'feature_set', 'rows'])['shap_share'].agg(['mean', 'std']).reset_index()
    t['Shifted-feature share (%)'] = [f"{100*a:.1f} ± {100*b:.1f}" for a, b in zip(t['mean'], t['std'].fillna(0))]
    tops = (sh.groupby(['direction', 'feature_set', 'rows', 'feature'])['shap_share'].mean().reset_index()
              .sort_values('shap_share', ascending=False).groupby(['direction', 'feature_set', 'rows'])
              .feature.apply(lambda x: ', '.join(x.head(3))).reset_index(name='Top-3 features'))
    t = t.merge(tops, on=['direction', 'feature_set', 'rows'])[['direction', 'feature_set', 'rows', 'Shifted-feature share (%)', 'Top-3 features']]
    t.columns = ['Train->Test', 'Features', 'Explained rows', 'Shifted-feature share (%)', 'Top-3 features']
    save(t, 'e16_shap', 'Share of SHAP attribution on the 12 shifted features (LightGBM, 4 families, mean $\\pm$ std over seeds)')
    q = sh[(sh.direction == 'A->B') & (sh.rows == 'source')].groupby(['feature_set', 'feature']).agg(
        v=('shap_share', 'mean'), shifted=('shifted', 'first')).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.0))
    for ax, fs, title in zip(axes, ('all', 'stable'), ('all 39 features', 'stable features')):
        g = q[q.feature_set == fs].sort_values('v', ascending=False).head(10)[::-1]
        ax.barh(g.feature, 100 * g.v, color=['#C44E52' if x else '#4C72B0' for x in g.shifted])
        ax.set_title(f'A→B model, {title}', fontsize=9); ax.set_xlabel('Share of |SHAP| (%)'); ax.tick_params(labelsize=7)
    from matplotlib.patches import Patch
    fig.legend([Patch(color='#C44E52'), Patch(color='#4C72B0')], ['shifted (KS ≥ 0.25)', 'stable'], ncol=2,
               frameon=False, fontsize=8, loc='lower center')
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FIG, 'fig_shap.png')); plt.close(fig)


# ===================================================================== E17 class-conditional shift / E18 DANN sensitivity
cp = os.path.join(R, 'e17_class_shift.csv')
if os.path.exists(cp):
    cs = pd.read_csv(cp)
    g = cs.groupby(['pair', 'feature']).agg(ks_overall=('ks_overall', 'first'), ks_class_median=('ks_class', 'median'),
                                            classes=('cls', 'size'),
                                            shifted_classes=('ks_class', lambda v: int((v >= 0.25).sum()))).reset_index()
    g['overall_shifted'] = g.ks_overall >= 0.25
    g['within_shifted'] = g.shifted_classes >= np.ceil(g.classes / 2)
    t = g.groupby('pair').apply(lambda d: pd.Series({
        'Common features': len(d),
        'Shifted overall (KS>=0.25)': int(d.overall_shifted.sum()),
        '... also shifted within classes': int((d.overall_shifted & d.within_shifted).sum()),
        'Stable overall but shifted within classes': int((~d.overall_shifted & d.within_shifted).sum())})).reset_index()
    t.columns = ['Datasets'] + list(t.columns[1:])
    save(t, 'e17_class_shift', 'Class-conditional shift: features whose distribution differs within the same attack family (KS $\\ge$ 0.25 in at least half of the shared families)')
    g.round(3).to_csv(os.path.join(TAB, 'e17_class_shift_features.csv'), index=False)

e18 = load('e18')
if e18 is not None:
    q = e18[(e18.model == 'DANN') & e18.test.str.contains('cross')][['scheme', 'direction', 'variant', 'seed', 'mcc']]
    e13_ = load('e13')
    if e13_ is not None:
        d13 = e13_[(e13_.model == 'DANN') & (e13_.variant == 'dann_stable') & e13_.test.str.contains('cross') &
                   e13_.direction.isin(['A->B', 'B->A'])][['scheme', 'direction', 'seed', 'mcc']].assign(variant='ep15_lam1 (default)')
        q = pd.concat([q, d13], ignore_index=True)
    t = mean_std(q, ['scheme', 'direction', 'variant'], ['mcc'])
    t.columns = ['Labels', 'Train->Test', 'DANN setting', 'Cross MCC', 'Seeds']
    save(t, 'e18_dann_sensitivity', 'Sensitivity of DANN + stable features to training length and domain-loss weight, mean $\\pm$ std (\\%)')

# ===================================================================== E19 class-conditional stable features / E20 sampling
e19 = load('e19')
if e19 is not None:
    q = selected(e19)[lambda d: d.test.str.contains('cross')]
    t = q.pivot_table(index=['scheme', 'direction'], columns='variant', values='mcc', aggfunc='mean')
    t = (100 * t).round(1).reset_index()
    fsp = os.path.join(R, 'e19_feature_sets.csv')
    if os.path.exists(fsp):
        fs = pd.read_csv(fsp).drop_duplicates(['seed', 'direction', 'scheme', 'method'], keep='last')
        nf = fs.pivot_table(index=['scheme', 'direction'], columns='method', values='n_features', aggfunc='mean').round(1)
        nf.columns = [f'#feat {c}' for c in nf.columns]
        pa = fs[fs.method == 'stable_cc'].groupby(['scheme', 'direction']).pseudo_acc.mean().mul(100).round(1).rename('Pseudo-label acc. (%)')
        t = t.merge(nf.reset_index(), on=['scheme', 'direction']).merge(pa.reset_index(), on=['scheme', 'direction'])
    t = t.rename(columns={'scheme': 'Labels', 'direction': 'Train->Test', 'stable': 'Stable (KS)',
                          'stable_cc': 'Class-cond. (pseudo)', 'stable_cc_oracle': 'Class-cond. (oracle)'})
    save(t, 'e19_class_conditional', 'Class-conditional stable features with pseudo-labels (label-free) and with true target labels (oracle): cross-dataset MCC (\\%), mean over seeds')

e20 = load('e20')
if e20 is not None:
    q = selected(e20)
    q = q.assign(split=np.where(q.test.str.contains('cross'), 'cross', 'in-dataset'))
    t = mean_std(q, ['scheme', 'direction', 'split', 'variant', 'sampling'], ['mcc'])
    t = t.pivot_table(index=['scheme', 'direction', 'split', 'variant'], columns='sampling', values='mcc', aggfunc='first').reset_index()
    t.columns = ['Labels', 'Train->Test', 'Test', 'Features'] + [f'MCC, {c} rows' for c in t.columns[4:]]
    save(t, 'e20_sampling', 'First 20,000 rows of each file vs. 20,000 random rows of each file: MCC (\\%), mean $\\pm$ std over seeds')
    fsp = os.path.join(R, 'e20_feature_sets.csv')
    if os.path.exists(fsp):
        fs = pd.read_csv(fsp).drop_duplicates(['seed', 'sampling', 'direction'], keep='last')
        out = []
        for (sd, d), g in fs.groupby(['seed', 'direction']):
            if set(g.sampling) >= {'first', 'random'}:
                a_ = set(g[g.sampling == 'first'].features.iloc[0].split(';')); b_ = set(g[g.sampling == 'random'].features.iloc[0].split(';'))
                out.append(dict(seed=sd, direction=d, first=len(a_), random=len(b_), common=len(a_ & b_),
                                jaccard=round(len(a_ & b_) / max(len(a_ | b_), 1), 3)))
        if out:
            save(pd.DataFrame(out), 'e20_stable_overlap', 'Stable feature sets chosen from first rows vs. random rows (Jaccard overlap)')

# ===================================================================== cost
cost = []
for exp, variants in (('e3', ['full', 'lean']), ('e13', ['dann', 'dann_stable'])):
    d = load(exp)
    if d is not None:
        d = d[d.test.str.contains('cross') & ~d.model.str.contains('binary')]
        if exp == 'e3': d = d[d.selected == True]
        for v in variants:
            x = d[d.variant == v]
            if len(x):
                cost.append(dict(Model={'full': 'AegisGuard (5 models)', 'lean': 'LightGBM', 'dann': 'NN + DANN',
                                        'dann_stable': 'NN + DANN, stable features'}[v],
                                 **{'Training (min per run)': round(x.minutes.median(), 2),
                                    'Prediction (ms per 10k flows)': round(x.pred_ms_per_10k.median(), 1)}))
if cost:
    save(pd.DataFrame(cost), 'cost', 'Median training time per run and prediction time (laptop; XGBoost/CatBoost/DANN on GPU)')

# ===================================================================== statistical tests (Wilcoxon signed-rank)
from scipy.stats import wilcoxon
def wtest(a, b, label, n_note):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    if len(d) < 5 or np.allclose(d, 0):
        return None
    st, p = wilcoxon(b, a)
    return {'Comparison': label, 'Pairs': n_note, 'Better': int((d > 0).sum()), 'Worse': int((d < 0).sum()),
            'Median Δ MCC (pp)': round(100 * float(np.median(d)), 1), 'W': float(st), 'p-value': float(p)}

tests = []
if e8 is not None:
    z = e8[(~e8['model'].str.contains('binary view')) & (e8.model != 'Ensemble (soft vote)') & e8.test.str.contains('cross')]
    pv = z.pivot_table(index=['scheme', 'direction', 'model', 'seed'], columns='variant', values='mcc').dropna().reset_index()
    for (sc, d), g in pv.groupby(['scheme', 'direction']):
        r = wtest(g['zoo'], g['zoo_stable'], f'E8 {sc} {d}: stable vs. all features', f"{len(g)} (learners x seeds)")
        if r: tests.append(r)
    r = wtest(pv['zoo'], pv['zoo_stable'], 'E8 all settings: stable vs. all features', f"{len(pv)}")
    if r: tests.append(r)
if e9 is not None:
    base = pd.concat(parts, ignore_index=True); base = base[base.test.str.contains('cross')]
    pv = base.pivot_table(index=['scheme', 'direction', 'seed'], columns='variant', values='mcc')
    for other in ('lean', 'lean_coral', 'lean_iw', 'lean_stable_iw'):
        if other in pv and 'lean_stable' in pv:
            g = pv[[other, 'lean_stable']].dropna()
            r = wtest(g[other], g['lean_stable'], f'E9: stable features vs. {nice[other]}', f"{len(g)} (settings x seeds)")
            if r: tests.append(r)
if 'E13Q' in globals():
    pv = E13Q.pivot_table(index=['scheme', 'direction', 'seed'], columns='method', values='mcc')
    for a_, b_ in (('NN', 'DANN'), ('DANN', 'DANN + stable'), ('DANN + stable', 'LightGBM + stable')):
        if a_ in pv and b_ in pv:
            g = pv[[a_, b_]].dropna(); r = wtest(g[a_], g[b_], f'E13: {b_} vs. {a_}', f"{len(g)} (settings x seeds)")
            if r: tests.append(r)
if e15 is not None:
    pv = selected(e15)[lambda d: d.test.str.contains('cross')].pivot_table(index=['direction', 'seed'], columns='variant', values='mcc')
    for other in ('lean', 'lean_coral'):
        if other in pv and 'lean_stable' in pv:
            g = pv[[other, 'lean_stable']].dropna(); r = wtest(g[other], g['lean_stable'], f'E15 (TON_IoT): stable features vs. {other}', f"{len(g)} (directions x seeds)")
            if r: tests.append(r)
if 'E14Q' in globals():
    pv = E14Q.pivot_table(index=['scheme', 'direction', 'seed'], columns='variant', values='mcc')
    for v in ('stable_adv0.9', 'stable_adv0.8', 'stable_adv0.7', 'all_adv0.8'):
        if v in pv and 'stable (KS only)' in pv:
            g = pv[['stable (KS only)', v]].dropna(); r = wtest(g['stable (KS only)'], g[v], f'E14: {v} vs. stable (KS only)', f"{len(g)} (settings x seeds)")
            if r: tests.append(r)
if e19 is not None:
    pv = selected(e19)[lambda d: d.test.str.contains('cross')].pivot_table(index=['scheme', 'direction', 'seed'], columns='variant', values='mcc')
    for v in ('stable_cc', 'stable_cc_oracle'):
        if v in pv and 'stable' in pv:
            g = pv[['stable', v]].dropna(); r = wtest(g['stable'], g[v], f'E19: {v} vs. stable (KS)', f"{len(g)} (settings x seeds)")
            if r: tests.append(r)
if e20 is not None:
    pv = selected(e20)[lambda d: d.test.str.contains('cross')].pivot_table(index=['scheme', 'direction', 'seed', 'sampling'], columns='variant', values='mcc')
    r_ = pv.xs('random', level='sampling') if 'random' in pv.index.get_level_values('sampling') else None
    if r_ is not None and {'all', 'stable'} <= set(r_.columns):
        g = r_[['all', 'stable']].dropna(); r = wtest(g['all'], g['stable'], 'E20 (random rows): stable vs. all features', f"{len(g)} (settings x seeds)")
        if r: tests.append(r)
if tests:
    tt = pd.DataFrame(tests)
    pv_ = tt['p-value'].to_numpy(float); order = np.argsort(pv_); holm = np.empty(len(pv_)); run_ = 0.0
    for r_, i_ in enumerate(order):
        run_ = max(run_, min(1.0, (len(pv_) - r_) * pv_[i_])); holm[i_] = run_
    tt['Holm p'] = holm
    for c_ in ('p-value', 'Holm p'):
        tt[c_] = tt[c_].map(lambda p: f"{p:.2e}" if p < 0.001 else f"{p:.3f}")
    save(tt, 'stat_tests', 'Wilcoxon signed-rank tests on paired cross-dataset MCC (Better/Worse = pairs where the second method is higher/lower)')

# ===================================================================== per-class F1 under shift
p2, p6 = load('e2', True), load('e6', True)
if p2 is not None:
    parts = [p2[(p2.variant == 'lean')].assign(method='naive (all 39 features)')]
    if p6 is not None:
        parts.append(p6[(p6.variant == 'lean_stable')].assign(method='stable features'))
    q = pd.concat(parts, ignore_index=True)
    q = q[(q.scheme == 'shared_fine') & (q.test.str.contains('cross')) & (q.support > 0)]
    if len(q):
        pv = q.groupby(['direction', 'method', 'class'])['f1'].mean().unstack(['direction', 'method']).round(3)
        pv.to_csv(os.path.join(TAB, 'per_class_cross.csv'))
        print("\n=== per_class_cross (F1 per attack technique on the other dataset, lean model, mean over seeds)\n" + pv.to_string())
        fig, ax = plt.subplots(figsize=(7, 3.6))
        cols = {('A->B', 'naive (all 39 features)'): '#9ecae1', ('A->B', 'stable features'): '#08519c',
                ('B->A', 'naive (all 39 features)'): '#fdae6b', ('B->A', 'stable features'): '#d94801'}
        pv.plot(kind='bar', ax=ax, width=0.8, color=[cols.get(c, 'grey') for c in pv.columns])
        ax.set_ylabel('F1 on the other dataset'); ax.set_ylim(0, 1.05)
        ax.legend([f"{d}, {mth}" for d, mth in pv.columns], fontsize=7, frameon=False, ncol=2,
                  loc='lower center', bbox_to_anchor=(0.5, 1.0))
        ax.set_xlabel(''); plt.xticks(rotation=40, ha='right'); fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'fig_per_class_cross.png')); plt.close(fig)

# ===================================================================== confusion matrices (cross, seed 42)
for f in sorted(glob.glob(os.path.join(R, 'confusion', 'e2__*shared4*s42__*cross*.csv'))):
    # file name example: e2__e2_AtoB_shared4_full_s42__CICIoMT2024_cross.csv
    cm = pd.read_csv(f, index_col=0)
    cmn = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(cmn.values, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.index, fontsize=7)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cmn.values[i, j]:.2f}", ha='center', va='center', fontsize=7,
                    color='white' if cmn.values[i, j] > 0.5 else 'black')
    name = os.path.basename(f).replace('.csv', '')
    m = re.search(r'_(AtoB|BtoA)_shared4_(.+?)_s42', name)
    ax.set_title(f"{m.group(1).replace('to', '→') if m else ''} ({m.group(2) if m else ''})", fontsize=8)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"cm_{(m.group(1) + '_' + m.group(2)) if m else name}.png")); plt.close(fig)

print(f"\nTables: {TAB}\nFigures: {FIG}")
