"""
Phase 2 experiments: does AegisGuard generalise to a different IoT network, and do its stages help?

    python run_experiments.py --exp e1 e2 e3 e4 e5            # everything (several hours)
    python run_experiments.py --exp e2 --seeds 42             # one experiment, one seed
    python run_experiments.py --exp e2 --quick                # smoke test on a small subsample

E1  In-dataset baselines on each dataset's own fine labels            (A->A, B->B)
E2  Cross-dataset, full AegisGuard vs lean model, shared labels        (A->B, B->A, + in-dataset)
E3  Which AegisGuard stage helps or hurts under dataset shift          (ablation, seed 42)
E4  Few-shot adaptation: add 0/1/5/10/100 % of target training data     (+ target-only baseline)
E5  One joint detector trained on both datasets (union of all attacks)
E6  Label-free harmonisation for a new network: stable features (KS on unlabelled data) and
    per-dataset normalisation, compared with the naive transfer of E2
E19 Class-conditional stable features (pseudo-labels; label-free) + oracle
E20 First rows vs. random rows of every file (sampling check)
E7  Stable features (best of E6) + self-training on unlabelled target traffic: confident pseudo-labels,
    or k-means cluster smoothing of the pseudo-labels, 2 rounds (still no target labels)

A = CIC-IoT 2023, B = CIC-IoMT 2024. Every run writes rows to phase2_results/<exp>.csv and is skipped
if it is already there, so the script can be stopped and restarted.
"""
import argparse, json, os, re, sys, time, traceback

import numpy as np
import pandas as pd

import config as C
import datasets as D
import aegis_core as A

LOG_FILE = os.path.join(C.RESULTS_DIR, 'run_log.txt')

def log(msg=''):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as fh:
        fh.write(line + '\n')


# ------------------------------------------------------------------ result storage
def done_keys(exp):
    path = os.path.join(C.RESULTS_DIR, f'{exp}.csv')
    if not os.path.exists(path):
        return set()
    return set(pd.read_csv(path)['run_key'].unique())

def _append_csv(path, df):
    """Appends rows; if the columns differ from the existing file, rewrites it with the union of columns."""
    if os.path.exists(path):
        old_cols = list(pd.read_csv(path, nrows=0).columns)
        if list(df.columns) == old_cols:
            df.to_csv(path, mode='a', header=False, index=False); return
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)

def save_rows(exp, rows):
    _append_csv(os.path.join(C.RESULTS_DIR, f'{exp}.csv'), pd.DataFrame(rows))

def save_per_class(exp, key, extras, meta):
    rows = []
    for test, t in extras['per_class'].items():
        t = t.copy(); t['test'] = test; t['run_key'] = key
        for k, v in meta.items(): t[k] = v
        rows.append(t)
    _append_csv(os.path.join(C.RESULTS_DIR, f'{exp}_per_class.csv'), pd.concat(rows, ignore_index=True))

def save_confusion(exp, key, extras):
    folder = os.path.join(C.RESULTS_DIR, 'confusion'); os.makedirs(folder, exist_ok=True)
    for test, cm in extras['cm'].items():
        name = re.sub(r'[\\/:*?"<>| ()]+', '_', f'{exp}__{key.replace("->", "to")}__{test}').strip('_')
        pd.DataFrame(cm, index=extras['classes'], columns=extras['classes']).to_csv(
            os.path.join(folder, name + '.csv'))


def binary_rows(extras, base):
    """Benign-vs-attack metrics derived from multi-class predictions (no extra training)."""
    out = []
    classes = extras['classes']
    if 'BENIGN' not in classes:
        return out
    b = classes.index('BENIGN')
    for test, (yt, yp) in extras.get('pred', {}).items():
        r = A.evaluate((yt != b).astype(int), (yp != b).astype(int), 2, 0)
        r.update(base); r.update(test=test, model=extras['selected_model'] + ' (binary view)',
                                  scheme=base['scheme'] + '->binary', selected=True, n_test=len(yt))
        out.append(r)
    return out


def run(exp, key, variant, train_df, train_lab, tests, seed, meta, keys, overrides=None, base=None, force=False,
        target_ref=None):
    """Trains one configuration and saves its rows. base = VARIANTS entry used for the settings
    (default: variant). force=True runs even if the key is done (rows are then not saved twice)."""
    if key in keys and not force:
        log(f"  skip (already done): {key}")
        return None
    save_it = key not in keys
    cfg = A.variant_config(base or variant, **(overrides or {}))
    log(f"  run {key}: {len(train_lab):,} training rows, {len(set(train_lab))} classes")
    t0 = time.time()
    try:
        rows, ex = A.run_pipeline(train_df, train_lab, tests, cfg, seed, log=log, keep_predictions=True,
                                  keep_models=True, target_ref=target_ref)
    except Exception:
        log("  FAILED:\n" + traceback.format_exc()); return None
    base_meta = dict(meta, exp=exp, run_key=key, variant=variant, seed=seed,
                selected_model=ex['selected_model'], adasyn_fallback=ex['adasyn_fallback'],
                n_classes=len(ex['classes']), features=';'.join(ex['selected_features']),
                minutes=round((time.time() - t0) / 60, 2), **ex.get('adapt_info', {}))
    base = base_meta
    for r in rows:
        for k, v in base.items():
            r.setdefault(k, v)
        r['pred_ms_per_10k'] = round(ex['pred_time_per_10k'][r['test']] * 1000, 1)
    if meta.get('scheme') == 'shared4':
        rows += binary_rows(ex, base)
    if save_it:
        save_rows(exp, rows); save_per_class(exp, key, ex, dict(meta, variant=variant, seed=seed))
        save_confusion(exp, key, ex); keys.add(key)
    sel = [r for r in rows if r['selected'] and '(binary view)' not in r['model']]
    for r in sel:
        log(f"    -> {r['test']:>14s}: acc {r['accuracy']:.4f}  macroF1 {r['f1_macro']:.4f}  "
            f"MCC {r['mcc']:.4f}  ({r['model']})")
    return ex


# ------------------------------------------------------------------ data
def load_all(quick=False):
    dfA, extraA = D.load_ciciot2023(C.CICIOT_ZIP, C.CACHE_DIR, C.CICIOT_MODE, C.CICIOT_ROWS_PER_FILE,
                                    C.CICIOT_NATURAL_FRACTION, C.CICIOT_EXTRA_PER_CLASS, 42,
                                    C.MIN_ROWS_PER_CLASS, log)
    trB, teB = D.load_ciciomt2024(C.CICIOMT_DIR, C.CACHE_DIR, C.CICIOMT_ROWS_PER_FILE, C.MIN_ROWS_PER_CLASS, log)
    shared = [f for f in D.CANONICAL_FEATURES if f in dfA.columns and f in trB.columns]
    missing = sorted(set(D.CANONICAL_FEATURES) - set(shared))
    log(f"Shared features: {len(shared)} of {len(D.CANONICAL_FEATURES)}" + (f" (missing: {missing})" if missing else ""))
    cols = shared + [D.LABEL]
    dfA, extraA, trB, teB = dfA[cols], (extraA[cols] if len(extraA) else extraA), trB[cols], teB[cols]
    dfC = None
    if os.path.exists(C.DIAD_DIR) and not D.scan_diad(C.DIAD_DIR).empty:
        dfC = D.load_diad(C.DIAD_DIR, C.CACHE_DIR, C.DIAD_ROWS_PER_FILE, C.MIN_ROWS_PER_CLASS, log)[cols]
    dfD = None
    if os.path.exists(C.TON_PATH):
        dfD = D.load_ton(C.TON_PATH, C.CACHE_DIR, C.MIN_ROWS_PER_CLASS, log)[cols]
    if quick:
        dfA, trB, teB = (sample_per_class(dfA, 0, n=1500), sample_per_class(trB, 0, n=1500),
                         sample_per_class(teB, 0, n=400))
        dfD = sample_per_class(dfD, 0, n=1500) if dfD is not None else None
        dfC = sample_per_class(dfC, 0, n=1500) if dfC is not None else None
        extraA = extraA.iloc[0:0]
        log("QUICK MODE: small subsample, results are NOT valid for the paper")
    return dfA, extraA, trB, teB, dfC, dfD


def datasets_for_seed(dfA, extraA, trB, teB, seed, dfC=None, dfD=None):
    trA, teA = D.split_natural(dfA, seed)
    if len(extraA):
        trA = pd.concat([trA, extraA], ignore_index=True)     # extra real rows: training only
    out = {'A': (trA, teA), 'B': (trB, teB)}
    if dfC is not None:
        out['C'] = D.split_natural(dfC, seed)                 # DIAD has no official split
    if dfD is not None:
        out['D'] = D.split_natural(dfD, seed)                 # TON_IoT: stratified 80/20 per seed
    return out

NAMES = {'A': 'CICIoT2023', 'B': 'CICIoMT2024', 'C': 'DIAD2024', 'D': 'TON_IoT'}


def sample_per_class(df, seed, pct=None, n=None):
    """Stratified sample: pct % of every class (at least 1 row), or at most n rows per class."""
    rng = np.random.default_rng(seed)
    idx = []
    for _, ids in df.groupby(D.LABEL).indices.items():
        k = len(ids) if pct is None else max(1, int(round(len(ids) * pct / 100)))
        k = k if n is None else min(k, n)
        idx.append(rng.choice(ids, min(k, len(ids)), replace=False))
    return df.iloc[np.sort(np.concatenate(idx))].reset_index(drop=True)


def stratified_fraction(df, pct, seed):
    if pct >= 100:
        return df
    if pct <= 0:
        return df.iloc[0:0]
    return sample_per_class(df, seed, pct=pct)


# ------------------------------------------------------------------ experiments
def e1(data_by_seed, seeds):
    keys = done_keys('e1')
    for seed in seeds:
        data = data_by_seed(seed)
        for ds in ('A', 'B'):
            tr, te = data[ds]
            Xtr, ytr = D.apply_scheme(tr, 'unified'); Xte, yte = D.apply_scheme(te, 'unified')
            for v in ('full', 'lean'):
                key = f"e1|{ds}->{ds}|unified|{v}|s{seed}"
                run('e1', key, v, Xtr, ytr, {NAMES[ds]: (Xte, yte)}, seed,
                    dict(train=NAMES[ds], scheme='unified', direction=f'{ds}->{ds}'), keys)


def e2(data_by_seed, seeds):
    keys = done_keys('e2')
    for seed in seeds:
        data = data_by_seed(seed)
        for scheme in ('shared4', 'shared_fine'):
            for src, tgt in (('A', 'B'), ('B', 'A')):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for v in ('full', 'lean'):
                    key = f"e2|{src}->{tgt}|{scheme}|{v}|s{seed}"
                    run('e2', key, v, Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}'), keys)


def e3(data_by_seed, seeds):
    keys = done_keys('e3')
    for seed in seeds:
      data = data_by_seed(seed)
      for src, tgt in (('A', 'B'), ('B', 'A')):
        Xtr, ytr = D.apply_scheme(data[src][0], 'shared4')
        tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], 'shared4'),
                 f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], 'shared4')}
        for v in ('full', 'no_balancing', 'all_features', 'single_lgbm', 'lean', 'lean_no_iat'):
            key = f"e3|{src}->{tgt}|shared4|{v}|s{seed}"
            run('e3', key, v, Xtr, ytr, tests, seed,
                dict(train=NAMES[src], scheme='shared4', direction=f'{src}->{tgt}'), keys)


def e4(data_by_seed, seeds, variant='lean'):
    """Few labelled target rows: source + k % of target (all features, and stable features only),
    and a target-only baseline trained on the same k %."""
    keys = done_keys('e4')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            test = {f'{NAMES[tgt]} (target)': D.apply_scheme(data[tgt][1], 'shared4')}
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            kept, _ = A.stable_features(src_all, tgt_all, list(src_all.columns), A.DEFAULTS['ks_threshold'], seed=seed)
            unstable = [f for f in src_all.columns if f not in kept]
            for pct in C.FEW_SHOT_PCT:
                tgt_part = stratified_fraction(data[tgt][0], pct, seed)
                pool = pd.concat([data[src][0], tgt_part], ignore_index=True)
                Xtr, ytr = D.apply_scheme(pool, 'shared4')
                for v, ov, setting in ((variant, None, 'source+target'),
                                       ('lean_stable', {'drop_features': unstable}, 'source+target (stable features)')):
                    key = f"e4|{src}->{tgt}|shared4|{v}|source+{pct}%|s{seed}"
                    run('e4', key, v, Xtr, ytr, test, seed,
                        dict(train=f'{NAMES[src]} + {pct}% {NAMES[tgt]}', scheme='shared4',
                             direction=f'{src}->{tgt}', target_pct=pct, setting=setting), keys, ov)
                if 0 < pct < 100:
                    Xt, yt = D.apply_scheme(tgt_part, 'shared4')
                    key = f"e4|{src}->{tgt}|shared4|{variant}|target-only {pct}%|s{seed}"
                    run('e4', key, variant, Xt, yt, test, seed,
                        dict(train=f'{pct}% {NAMES[tgt]} only', scheme='shared4',
                             direction=f'{src}->{tgt}', target_pct=pct, setting='target-only'), keys)


def e5(data_by_seed, seeds):
    keys = done_keys('e5')
    for seed in seeds:
      data = data_by_seed(seed)
      for scheme in ('unified', 'family'):
        pool = pd.concat([data['A'][0], data['B'][0]], ignore_index=True)
        Xtr, ytr = D.apply_scheme(pool, scheme)
        tests = {NAMES['A']: D.apply_scheme(data['A'][1], scheme),
                 NAMES['B']: D.apply_scheme(data['B'][1], scheme)}
        for v in ('full', 'lean'):
            key = f"e5|A+B|{scheme}|{v}|s{seed}"
            run('e5', key, v, Xtr, ytr, tests, seed,
                dict(train='CICIoT2023 + CICIoMT2024', scheme=scheme, direction='A+B'), keys)


def e6(data_by_seed, seeds):
    """Label-free harmonisation (stable features + per-dataset normalisation)."""
    keys = done_keys('e6')
    feats = None
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            src_all = data[src][0].drop(columns=[D.LABEL])        # unlabelled source training rows
            tgt_all = data[tgt][0].drop(columns=[D.LABEL])        # unlabelled target training rows
            feats = list(src_all.columns)
            kept, ks = A.stable_features(src_all, tgt_all, feats, A.DEFAULTS['ks_threshold'], seed=seed)
            dropped = [f for f in feats if f not in kept]
            if seed == seeds[0]:
                log(f"  {src}->{tgt}: {len(kept)} stable features kept (KS < {A.DEFAULTS['ks_threshold']}), "
                    f"dropped {len(dropped)}: {sorted(dropped, key=lambda f: -ks[f])}")
                pd.DataFrame({'feature': feats, 'ks': [ks[f] for f in feats],
                              'kept': [f in kept for f in feats]}).sort_values('ks', ascending=False).to_csv(
                    os.path.join(C.RESULTS_DIR, f'e6_stable_features_{src}to{tgt}.csv'), index=False)
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                Xs, ys = D.apply_scheme(data[src][1], scheme)
                Xt, yt = D.apply_scheme(data[tgt][1], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': (Xs, ys, src_all),
                         f'{NAMES[tgt]} (cross)':      (Xt, yt, tgt_all)}
                for v in ('lean_stable', 'lean_domnorm', 'lean_stable_domnorm', 'full_stable_domnorm'):
                    ov = {'drop_features': dropped} if A.VARIANTS[v].get('stable_features') else {}
                    key = f"e6|{src}->{tgt}|{scheme}|{v}|s{seed}"
                    run('e6', key, v, Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}'), keys, ov)


def e7(data_by_seed, seeds, rounds=2, threshold=0.9, max_per_class=50000):
    """Self-training and cluster-based self-training on unlabelled target data (no target labels)."""
    keys = done_keys('e7')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            kept, _ = A.stable_features(src_all, tgt_all, list(src_all.columns), A.DEFAULTS['ks_threshold'], seed=seed)
            # E6 showed stable features alone transfer best, so training uses the raw stable features;
            # a target-only quantile scaling is used just for k-means distances.
            T_unl = tgt_all[kept].reset_index(drop=True)                # unlabelled target rows
            T_clu = A.DomainNorm().fit(T_unl).transform(T_unl)          # for clustering only
            for scheme in ('shared4', 'shared_fine'):
                Xs_tr, ys_tr = D.apply_scheme(data[src][0], scheme)
                Xs_te, ys_te = D.apply_scheme(data[src][1], scheme)
                Xt_te, yt_te = D.apply_scheme(data[tgt][1], scheme)
                S_tr, S_te, T_te = Xs_tr[kept], Xs_te[kept], Xt_te[kept]
                tests = {f'{NAMES[src]} (in-dataset)': (S_te, ys_te), f'{NAMES[tgt]} (cross)': (T_te, yt_te)}
                meta = dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}')
                final_keys = [f"e7|{src}->{tgt}|{scheme}|{m}_r{rounds}|s{seed}" for m in ('self_train', 'cluster_self_train')]
                if all(k in keys for k in final_keys):
                    log(f"  skip (already done): e7|{src}->{tgt}|{scheme}|s{seed}"); continue
                k0 = f"e7|{src}->{tgt}|{scheme}|harmonised_r0|s{seed}"
                ex0 = run('e7', k0, 'harmonised_r0', S_tr, ys_tr, tests, seed, dict(meta, rounds=0), keys,
                          base='lean', force=True)
                if ex0 is None:
                    continue
                for method, tag in (('confidence', 'self_train'), ('cluster', 'cluster_self_train')):
                    ex = ex0
                    for rd in range(1, rounds + 1):
                        proba = A.predict_proba_df(ex['model'], T_unl)
                        idx, plab = A.pseudo_labels(proba, ex['classes'], T_clu, method=method,
                                                    threshold=threshold, max_per_class=max_per_class, seed=seed)
                        dist = pd.Series(plab).value_counts().to_dict()
                        log(f"    {tag} round {rd}: {len(idx):,} pseudo-labelled target rows {dist}")
                        pool = pd.concat([S_tr, T_unl.iloc[idx]], ignore_index=True)
                        labs = np.concatenate([ys_tr, plab])
                        key = f"e7|{src}->{tgt}|{scheme}|{tag}_r{rd}|s{seed}"
                        ex_new = run('e7', key, f'{tag}_r{rd}', pool, labs, tests, seed,
                                     dict(meta, rounds=rd, pseudo_rows=len(idx)), keys, base='lean', force=True)
                        if ex_new is None:
                            break
                        ex = ex_new


def e8(data_by_seed, seeds):
    """Ten learners (5 AegisGuard trees + Decision Tree, Logistic Regression, k-NN, Naive Bayes, MLP),
    each trained with all features and with stable features only, tested in-dataset and cross-dataset."""
    keys = done_keys('e8')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            kept, _ = A.stable_features(src_all, tgt_all, list(src_all.columns), A.DEFAULTS['ks_threshold'], seed=seed)
            dropped = [f for f in src_all.columns if f not in kept]
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for v, ov in (('zoo', None), ('zoo_stable', {'drop_features': dropped})):
                    key = f"e8|{src}->{tgt}|{scheme}|{v}|s{seed}"
                    run('e8', key, v, Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}',
                             feature_set='stable' if ov else 'all'), keys, ov)


def e9(data_by_seed, seeds):
    """Stable features vs. established label-free domain adaptation: CORAL and importance weighting
    (and stable features + importance weighting). All use unlabelled target training rows only."""
    keys = done_keys('e9')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            kept, _ = A.stable_features(src_all, tgt_all, list(src_all.columns), A.DEFAULTS['ks_threshold'], seed=seed)
            dropped = [f for f in src_all.columns if f not in kept]
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for v in ('lean_coral', 'lean_iw', 'lean_stable_iw'):
                    ov = {'drop_features': dropped} if A.VARIANTS[v].get('stable_features') else None
                    key = f"e9|{src}->{tgt}|{scheme}|{v}|s{seed}"
                    run('e9', key, v, Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}'), keys, ov,
                        target_ref=tgt_all)


KS_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

def e10(data_by_seed, seeds):
    """(a) Domain classifier: can a model tell CIC-IoT 2023 rows from CIC-IoMT 2024 rows (all features vs.
    stable features)? (b) Sensitivity of the stable-feature method to the KS threshold."""
    keys = done_keys('e10')
    dc_path = os.path.join(C.RESULTS_DIR, 'e10_domain_classifier.csv')
    dc_done = set(pd.read_csv(dc_path)['seed']) if os.path.exists(dc_path) else set()
    for seed in seeds:
        data = data_by_seed(seed)
        a_all = data['A'][0].drop(columns=[D.LABEL]); b_all = data['B'][0].drop(columns=[D.LABEL])
        feats = list(a_all.columns)
        _, ks = A.stable_features(a_all, b_all, feats, 1.0, seed=seed)
        if seed not in dc_done:
            rows = []
            for name, fs in [('all features', feats)] + [(f'KS < {t:.2f}', [f for f in feats if ks[f] < t])
                                                          for t in KS_THRESHOLDS]:
                if len(fs) < 2:
                    continue
                pre = A.Preprocessor().fit(a_all[fs])
                auc, acc, _, imp = A.domain_classifier(pre.transform(a_all[fs]), pre.transform(b_all[fs]), seed)
                top = [fs[i] for i in np.argsort(-imp)[:5]]
                rows.append(dict(seed=seed, feature_set=name, n_features=len(fs), domain_auc=auc,
                                 domain_acc=acc, top_features=';'.join(top)))
                log(f"  domain classifier, {name} ({len(fs)} features): AUC {auc:.4f}, acc {acc:.4f}, top {top}")
            _append_csv(dc_path, pd.DataFrame(rows))
        for src, tgt in (('A', 'B'), ('B', 'A')):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            _, ks_dir = A.stable_features(src_all, tgt_all, feats, 1.0, seed=seed)
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for t in KS_THRESHOLDS:
                    dropped = [f for f in feats if ks_dir[f] >= t]
                    if len(feats) - len(dropped) < 2:
                        log(f"  KS {t}: fewer than 2 features left, skipped"); continue
                    key = f"e10|{src}->{tgt}|{scheme}|ks{t:.2f}|s{seed}"
                    run('e10', key, 'lean_ks', Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}', ks_threshold=t),
                        keys, {'drop_features': dropped, 'ks_threshold': t})


def _present(*dfs):
    """Features that are not completely missing in any of the given datasets."""
    feats = [c for c in dfs[0].columns if c != D.LABEL]
    return [f for f in feats if all(d[f].notna().any() for d in dfs)]


def e11(data_by_seed, seeds):
    """Third dataset (CIC IoT-DIAD 2024, different feature extractor): every transfer direction with DIAD,
    and leave-one-dataset-out training on two datasets, tested on the third."""
    keys = done_keys('e11')
    dc_path = os.path.join(C.RESULTS_DIR, 'e11_domain_classifier.csv')
    dc_done = set(zip(*[pd.read_csv(dc_path)[c] for c in ('seed', 'pair')])) if os.path.exists(dc_path) else set()
    for seed in seeds:
        data = data_by_seed(seed)
        if 'C' not in data:
            log("  E11 needs the DIAD dataset (config.DIAD_DIR) - skipped"); return
        # (a) how separable are the datasets? (domain classifier on unlabelled training rows)
        rows = []
        for x, y in (('A', 'B'), ('A', 'C'), ('B', 'C')):
            pair = f'{x}-{y}'
            if (seed, pair) in dc_done:
                continue
            X0, Y0 = data[x][0].drop(columns=[D.LABEL]), data[y][0].drop(columns=[D.LABEL])
            common = _present(X0, Y0)
            kept, _ = A.stable_features(X0, Y0, common, A.DEFAULTS['ks_threshold'], seed=seed)
            for name, fs in (('common features', common), ('stable features', kept)):
                if len(fs) < 2:
                    continue
                pre = A.Preprocessor().fit(X0[fs])
                auc, acc, _, imp = A.domain_classifier(pre.transform(X0[fs]), pre.transform(Y0[fs]), seed)
                rows.append(dict(seed=seed, pair=pair, feature_set=name, n_features=len(fs), domain_auc=auc,
                                 domain_acc=acc, features=';'.join(fs),
                                 top_features=';'.join(fs[i] for i in np.argsort(-imp)[:5])))
                log(f"  domain classifier {pair}, {name} ({len(fs)}): AUC {auc:.4f}")
        if rows:
            _append_csv(dc_path, pd.DataFrame(rows))
        # (b) single-source transfer to and from DIAD; (c) leave-one-dataset-out (two sources -> third)
        settings = [(('A',), 'C'), (('C',), 'A'), (('B',), 'C'), (('C',), 'B'),
                    (('A', 'B'), 'C'), (('A', 'C'), 'B'), (('B', 'C'), 'A')]
        for srcs, tgt in settings:
            src_tr = pd.concat([data[s_][0] for s_ in srcs], ignore_index=True)
            src_all = src_tr.drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            common = _present(*[data[s_][0] for s_ in srcs], data[tgt][0])
            missing = [f for f in src_all.columns if f not in common]
            kept, ks = A.stable_features(src_all, tgt_all, common, A.DEFAULTS['ks_threshold'], seed=seed)
            unstable = [f for f in src_all.columns if f not in kept]
            src_name = '+'.join(srcs); direction = f'{src_name}->{tgt}'
            sf_path = os.path.join(C.RESULTS_DIR, 'e11_stable_features.csv')
            done_sf = set(zip(*[pd.read_csv(sf_path)[c] for c in ('seed', 'direction')])) if os.path.exists(sf_path) else set()
            if (seed, direction) not in done_sf:
                _append_csv(sf_path, pd.DataFrame([dict(seed=seed, direction=direction, common=len(common),
                                                        stable=len(kept), kept=';'.join(kept),
                                                        ks=';'.join(f'{f}={ks[f]:.2f}' for f in common))]))
            log(f"  {direction}: {len(common)} common features, {len(kept)} stable (KS < {A.DEFAULTS['ks_threshold']})")
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(src_tr, scheme)
                tests = {f'{NAMES[s_]} (in-dataset)': D.apply_scheme(data[s_][1], scheme) for s_ in srcs}
                tests[f'{NAMES[tgt]} (cross)'] = D.apply_scheme(data[tgt][1], scheme)
                variants = (('full', {'drop_features': missing}, None), ('lean', {'drop_features': missing}, None),
                            ('lean_stable', {'drop_features': unstable}, None),
                            ('lean_coral', {'drop_features': missing}, tgt_all)) if len(srcs) == 1 else \
                           (('lean', {'drop_features': missing}, None), ('lean_stable', {'drop_features': unstable}, None))
                for v, ov, ref in variants:
                    if v == 'lean_stable' and len(kept) < 3:
                        log(f"  {direction}: only {len(kept)} stable features - stable-feature model skipped"); continue
                    key = f"e11|{direction}|{scheme}|{v}|s{seed}"
                    run('e11', key, v, Xtr, ytr, tests, seed,
                        dict(train=' + '.join(NAMES[s_] for s_ in srcs), scheme=scheme, direction=direction,
                             sources=len(srcs)), keys, ov, target_ref=ref)


TRAIN_PCT = [5, 10, 25, 50, 100]

def e12(data_by_seed, seeds):
    """Learning curve: does the amount of training data change the conclusions? The source training set is
    sub-sampled (stratified) to 5-100 %; all features and stable features; in-dataset and cross-dataset test."""
    keys = done_keys('e12')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            kept, _ = A.stable_features(src_all, tgt_all, list(src_all.columns), A.DEFAULTS['ks_threshold'], seed=seed)
            dropped = [f for f in src_all.columns if f not in kept]
            for scheme in ('shared4', 'shared_fine'):
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for pct in TRAIN_PCT:
                    part = stratified_fraction(data[src][0], pct, seed)
                    Xtr, ytr = D.apply_scheme(part, scheme)
                    for v, ov in (('lean', None), ('lean_stable', {'drop_features': dropped})):
                        key = f"e12|{src}->{tgt}|{scheme}|{v}|{pct}%|s{seed}"
                        run('e12', key, v, Xtr, ytr, tests, seed,
                            dict(train=f'{pct}% {NAMES[src]}', scheme=scheme, direction=f'{src}->{tgt}',
                                 train_pct=pct), keys, ov)


def _single_directions(data):
    dirs = [('A', 'B'), ('B', 'A')]
    if 'C' in data:
        dirs += [('A', 'C'), ('C', 'A'), ('B', 'C'), ('C', 'B')]
    return dirs


def e13(data_by_seed, seeds):
    """DANN (domain-adversarial network) vs. the same network without adaptation, with all common features
    and with stable features. Uses unlabelled target training rows only."""
    keys = done_keys('e13')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in _single_directions(data):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            common = _present(data[src][0], data[tgt][0])
            missing = [f for f in src_all.columns if f not in common]
            kept, _ = A.stable_features(src_all, tgt_all, common, A.DEFAULTS['ks_threshold'], seed=seed)
            unstable = [f for f in src_all.columns if f not in kept]
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for v, drop in (('dann', missing), ('dann_stable', unstable)):
                    key = f"e13|{src}->{tgt}|{scheme}|{v}|s{seed}"
                    run('e13', key, v, Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}'), keys,
                        {'drop_features': drop}, target_ref=tgt_all)


ADV_AUC = [0.9, 0.8, 0.7]

def e14(data_by_seed, seeds):
    """Stable features refined by adversarial feature removal: drop, one by one, the feature a domain classifier
    relies on most until its AUC <= 0.9 / 0.8 / 0.7 (label-free). Also from all features (no KS step)."""
    keys = done_keys('e14')
    path_file = os.path.join(C.RESULTS_DIR, 'e14_feature_path.csv')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in _single_directions(data):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            common = _present(data[src][0], data[tgt][0])
            kept, _ = A.stable_features(src_all, tgt_all, common, A.DEFAULTS['ks_threshold'], seed=seed)
            sets = {}
            for start_name, start in (('stable', kept), ('all', common)):
                target = min(ADV_AUC) if start_name == 'stable' else 0.8
                log(f"  {src}->{tgt}, start: {start_name} ({len(start)} features)")
                final, path = A.adversarial_feature_removal(src_all, tgt_all, start, target_auc=target, seed=seed, log=log)
                rows, cur = [], list(start)
                for nf, auc, dropped in path:
                    rows.append(dict(seed=seed, direction=f'{src}->{tgt}', start=start_name, n_features=nf,
                                     domain_auc=auc, dropped=dropped, features=';'.join(cur)))
                    if dropped:
                        cur.remove(dropped)
                _append_csv(path_file, pd.DataFrame(rows))
                if start_name == 'stable':
                    for t in ADV_AUC:
                        hit = next((r for r in rows if r['domain_auc'] <= t), rows[-1])
                        sets[f'stable_adv{t:.1f}'] = (hit['features'].split(';'), hit['domain_auc'])
                else:
                    sets['all_adv0.8'] = (rows[-1]['features'].split(';'), rows[-1]['domain_auc'])
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for name, (fs, auc) in sets.items():
                    key = f"e14|{src}->{tgt}|{scheme}|{name}|s{seed}"
                    run('e14', key, name, Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}', domain_auc_final=auc,
                             n_kept=len(fs)), keys,
                        {'drop_features': [f for f in src_all.columns if f not in fs]}, base='lean_adv')


def e15(data_by_seed, seeds):
    """Fourth dataset from another lab (TON_IoT, UNSW; Zeek features): transfer to and from TON_IoT on the
    4 families, single sources and the CIC datasets combined; domain classifier for every pair with TON_IoT."""
    keys = done_keys('e15')
    dc_path = os.path.join(C.RESULTS_DIR, 'e15_domain_classifier.csv')
    sf_path = os.path.join(C.RESULTS_DIR, 'e15_stable_features.csv')
    dc_done = set(zip(*[pd.read_csv(dc_path)[c] for c in ('seed', 'pair')])) if os.path.exists(dc_path) else set()
    for seed in seeds:
        data = data_by_seed(seed)
        if 'D' not in data:
            log("  E15 needs TON_IoT (config.TON_PATH) - skipped"); return
        others = [k for k in ('A', 'B', 'C') if k in data]
        rows = []
        for x in others:
            pair = f'{x}-D'
            if (seed, pair) in dc_done:
                continue
            X0, Y0 = data[x][0].drop(columns=[D.LABEL]), data['D'][0].drop(columns=[D.LABEL])
            common = _present(X0, Y0)
            kept, _ = A.stable_features(X0, Y0, common, A.DEFAULTS['ks_threshold'], seed=seed)
            for name, fs in (('common features', common), ('stable features', kept)):
                if len(fs) < 2:
                    continue
                pre = A.Preprocessor().fit(X0[fs])
                auc, acc, _, _ = A.domain_classifier(pre.transform(X0[fs]), pre.transform(Y0[fs]), seed)
                rows.append(dict(seed=seed, pair=pair, feature_set=name, n_features=len(fs), domain_auc=auc))
                log(f"  domain classifier {pair}, {name} ({len(fs)}): AUC {auc:.4f}")
        if rows:
            _append_csv(dc_path, pd.DataFrame(rows))
        settings = [((x,), 'D') for x in others] + [(('D',), x) for x in others] + [(('A', 'B'), 'D')]
        if 'C' in data:
            settings.append((('A', 'B', 'C'), 'D'))
        for srcs, tgt in settings:
            src_tr = pd.concat([data[s_][0] for s_ in srcs], ignore_index=True)
            src_all = src_tr.drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            common = _present(*[data[s_][0] for s_ in srcs], data[tgt][0])
            missing = [f for f in src_all.columns if f not in common]
            kept, ks = A.stable_features(src_all, tgt_all, common, A.DEFAULTS['ks_threshold'], seed=seed)
            unstable = [f for f in src_all.columns if f not in kept]
            direction = f"{'+'.join(srcs)}->{tgt}"
            _append_csv(sf_path, pd.DataFrame([dict(seed=seed, direction=direction, common=len(common),
                                                    stable=len(kept), kept=';'.join(kept))]))
            log(f"  {direction}: {len(common)} common features, {len(kept)} stable")
            Xtr, ytr = D.apply_scheme(src_tr, 'shared4')
            tests = {f'{NAMES[s_]} (in-dataset)': D.apply_scheme(data[s_][1], 'shared4') for s_ in srcs}
            tests[f'{NAMES[tgt]} (cross)'] = D.apply_scheme(data[tgt][1], 'shared4')
            variants = [('full', {'drop_features': missing}, None), ('lean', {'drop_features': missing}, None),
                        ('lean_coral', {'drop_features': missing}, tgt_all)]
            if len(kept) >= 3:
                variants.append(('lean_stable', {'drop_features': unstable}, None))
            if len(srcs) > 1:
                variants = [v for v in variants if v[0] in ('lean', 'lean_stable')]
            for v, ov, ref in variants:
                key = f"e15|{direction}|shared4|{v}|s{seed}"
                run('e15', key, v, Xtr, ytr, tests, seed,
                    dict(train=' + '.join(NAMES[s_] for s_ in srcs), scheme='shared4', direction=direction,
                         sources=len(srcs)), keys, ov, target_ref=ref)


def e16(data_by_seed, seeds, n_rows=5000):
    """SHAP attribution (LightGBM pred_contrib): how much of the model's decision rests on the 12 shifted
    features, with all features vs. stable features, on source and target test rows (4 families)."""
    path = os.path.join(C.RESULTS_DIR, 'e16_shap.csv')
    done = set(zip(*[pd.read_csv(path)[c] for c in ('seed', 'direction')])) if os.path.exists(path) else set()
    keys = done_keys('e16')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            if (seed, f'{src}->{tgt}') in done:
                log(f"  skip (already done): e16 {src}->{tgt} s{seed}"); continue
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            feats = list(src_all.columns)
            kept, ks = A.stable_features(src_all, tgt_all, feats, A.DEFAULTS['ks_threshold'], seed=seed)
            Xtr, ytr = D.apply_scheme(data[src][0], 'shared4')
            Xs, ys = D.apply_scheme(data[src][1], 'shared4'); Xt, yt = D.apply_scheme(data[tgt][1], 'shared4')
            tests = {f'{NAMES[src]} (in-dataset)': (Xs, ys), f'{NAMES[tgt]} (cross)': (Xt, yt)}
            rows = []
            for fset, drop in (('all', []), ('stable', [f for f in feats if f not in kept])):
                key = f"e16|{src}->{tgt}|shared4|{fset}|s{seed}"
                ex = run('e16', key, 'lean', Xtr, ytr, tests, seed,
                         dict(train=NAMES[src], scheme='shared4', direction=f'{src}->{tgt}', feature_set=fset),
                         keys, {'drop_features': drop}, force=True)
                if ex is None:
                    continue
                m = ex['model']; booster = m['models']['LightGBM'].booster_
                used = [m['features'][i] for i in m['sel']]
                for where, X in (('source', Xs), ('target', Xt)):
                    Xp = m['pre'].transform(X.sample(min(n_rows, len(X)), random_state=seed))[:, m['sel']]
                    contrib = booster.predict(Xp, pred_contrib=True)
                    K = m['n_classes']; F = len(used)
                    c = np.abs(np.asarray(contrib).reshape(len(Xp), K, F + 1)[:, :, :F]).sum(1).mean(0)
                    share = c / c.sum()
                    for f, v in zip(used, share):
                        rows.append(dict(seed=seed, direction=f'{src}->{tgt}', feature_set=fset, rows=where,
                                         feature=f, shap_share=float(v), shifted=bool(ks[f] >= A.DEFAULTS['ks_threshold'])))
            if rows:
                _append_csv(path, pd.DataFrame(rows))
                df = pd.DataFrame(rows); s_ = df[(df.feature_set == 'all') & (df.rows == 'source')]
                log(f"  {src}->{tgt}: shifted features carry {100*s_[s_.shifted].shap_share.sum():.1f}% of SHAP "
                    f"attribution (all-feature model); top: {s_.sort_values('shap_share').feature.tail(3).tolist()[::-1]}")


def e17(data_by_seed, seeds, n=20000):
    """Class-conditional shift (diagnosis only; uses labels of both datasets): KS statistic per feature computed
    within each shared attack family. A feature that differs within the same class has changed its meaning; a
    feature that differs only overall reflects a different class mix."""
    path = os.path.join(C.RESULTS_DIR, 'e17_class_shift.csv')
    if os.path.exists(path):
        log("  e17 already done (delete e17_class_shift.csv to rerun)"); return
    from scipy.stats import ks_2samp
    seed = seeds[0]; data = data_by_seed(seed); rng = np.random.default_rng(seed)
    keys_ = [k for k in ('A', 'B', 'C', 'D') if k in data]
    rows = []
    for i, x in enumerate(keys_):
        for y in keys_[i + 1:]:
            X0, Y0 = data[x][0], data[y][0]
            common = _present(X0, Y0)
            _, ks_all = A.stable_features(X0.drop(columns=[D.LABEL]), Y0.drop(columns=[D.LABEL]), common, 1.0, seed=seed)
            lx = X0[D.LABEL].map(D.shared4); ly = Y0[D.LABEL].map(D.shared4)
            for cls in sorted(set(lx.dropna()) & set(ly.dropna())):
                a = X0[lx == cls]; b = Y0[ly == cls]
                a = a.iloc[rng.choice(len(a), min(n, len(a)), replace=False)]
                b = b.iloc[rng.choice(len(b), min(n, len(b)), replace=False)]
                for f in common:
                    va, vb = a[f].dropna().to_numpy(), b[f].dropna().to_numpy()
                    ksc = float(ks_2samp(va, vb).statistic) if len(va) and len(vb) else np.nan
                    rows.append(dict(pair=f'{x}-{y}', cls=cls, feature=f, ks_class=ksc, ks_overall=ks_all[f]))
            log(f"  class-conditional KS done for {x}-{y} ({len(common)} features)")
    _append_csv(path, pd.DataFrame(rows))


DANN_GRID = [('ep15_lam0.3', 15, 0.3), ('ep15_lam3', 15, 3.0), ('ep30_lam1', 30, 1.0)]

def e18(data_by_seed, seeds):
    """DANN sensitivity: domain-loss weight (x0.3, x3) and longer training (30 epochs), stable features, A<->B.
    (The default, 15 epochs and weight 1, is E13.) No target labels are used to choose a setting."""
    keys = done_keys('e18')
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in (('A', 'B'), ('B', 'A')):
            src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
            kept, _ = A.stable_features(src_all, tgt_all, list(src_all.columns), A.DEFAULTS['ks_threshold'], seed=seed)
            unstable = [f for f in src_all.columns if f not in kept]
            for scheme in ('shared4', 'shared_fine'):
                Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                for name, ep, lam in DANN_GRID:
                    key = f"e18|{src}->{tgt}|{scheme}|{name}|s{seed}"
                    run('e18', key, name, Xtr, ytr, tests, seed,
                        dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}', epochs=ep, lam_scale=lam), keys,
                        {'drop_features': unstable, 'dann_epochs': ep, 'dann_lam_scale': lam}, base='dann_only',
                        target_ref=tgt_all)


def e19(data_by_seed, seeds, n_target=100000, conf=0.9):
    """Class-conditional stable features (label-free refinement). The stable-feature model pseudo-labels unlabelled
    target rows (confidence >= 0.9); KS is then computed within each pseudo-class and features that differ within at
    least half of the classes are also dropped; the model is retrained. Oracle = same with TRUE target labels
    (upper bound, diagnosis only)."""
    keys = done_keys('e19')
    fpath = os.path.join(C.RESULTS_DIR, 'e19_feature_sets.csv')
    thr = A.DEFAULTS['ks_threshold']
    for seed in seeds:
        data = data_by_seed(seed)
        for src, tgt in _single_directions(data):
            src_tr, tgt_tr = data[src][0], data[tgt][0]
            src_all = src_tr.drop(columns=[D.LABEL]); tgt_all = tgt_tr.drop(columns=[D.LABEL])
            common = _present(src_tr, tgt_tr)
            kept, _ = A.stable_features(src_all, tgt_all, common, thr, seed=seed)
            rng = np.random.default_rng(seed)
            it = rng.choice(len(tgt_all), min(n_target, len(tgt_all)), replace=False)
            tgt_s = tgt_all.iloc[it].reset_index(drop=True)
            tgt_true = tgt_tr[D.LABEL].iloc[it].reset_index(drop=True)      # used ONLY for the oracle and to report pseudo-label accuracy
            for scheme in ('shared4', 'shared_fine'):
                meta = dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}')
                kk = {m: f"e19|{src}->{tgt}|{scheme}|{m}|s{seed}" for m in ('stable', 'stable_cc', 'stable_cc_oracle')}
                if all(k in keys for k in kk.values()):
                    log(f"  skip (already done): e19 {src}->{tgt} {scheme} s{seed}"); continue
                Xtr, ytr = D.apply_scheme(src_tr, scheme)
                tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                         f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                drop_of = lambda fs: [f for f in src_all.columns if f not in fs]
                ex = run('e19', kk['stable'], 'stable', Xtr, ytr, tests, seed, meta, keys,
                         {'drop_features': drop_of(kept)}, base='lean', force=True)
                if ex is None:
                    continue
                # label-free: pseudo-labels of unlabelled target rows from the stable-feature model
                proba = A.predict_proba_df(ex['model'], tgt_s)
                idx, plab = A.pseudo_labels(proba, ex['classes'], None, 'confidence', conf, seed=seed)
                truth = tgt_true.iloc[idx].map(D.SCHEMES[scheme]).to_numpy(dtype=object)
                known = np.array([t is not None and t == t for t in truth])
                pacc = float(np.mean(truth[known] == plab[known])) if known.any() else float('nan')
                kept_cc, _, cls_cc = A.class_conditional_stable(Xtr, ytr, tgt_s.iloc[idx], plab, kept, thr, seed=seed)
                # oracle: true target labels (NOT label-free; shows how much better pseudo-labels could get)
                tl = tgt_true.map(D.SCHEMES[scheme]); m = tl.notna().to_numpy()
                kept_or, _, cls_or = A.class_conditional_stable(Xtr, ytr, tgt_s[m], tl[m].to_numpy(dtype=object), kept, thr, seed=seed)
                log(f"    pseudo-labels: {len(idx):,} of {len(tgt_s):,} target rows (accuracy {100*pacc:.1f}% where known); "
                    f"stable {len(kept)} -> class-conditional {len(kept_cc)} (oracle {len(kept_or)}) features")
                _append_csv(fpath, pd.DataFrame([
                    dict(seed=seed, direction=f'{src}->{tgt}', scheme=scheme, method=mth, n_features=len(fs),
                         features=';'.join(fs), removed=';'.join(f for f in kept if f not in fs),
                         classes=';'.join(map(str, cl)), pseudo_rows=len(idx), pseudo_acc=pacc)
                    for mth, fs, cl in (('stable', kept, []), ('stable_cc', kept_cc, cls_cc), ('stable_cc_oracle', kept_or, cls_or))]))
                for mth, fs in (('stable_cc', kept_cc), ('stable_cc_oracle', kept_or)):
                    run('e19', kk[mth], mth, Xtr, ytr, tests, seed, dict(meta, n_kept=len(fs)), keys,
                        {'drop_features': drop_of(fs)}, base='lean')


def e20(data_by_seed, seeds):
    """Sampling check: the main A<->B comparison (all vs. stable features) with rows drawn at random from the
    WHOLE of every file instead of the first 20,000 rows. One full pass over both datasets (then cached)."""
    keys = done_keys('e20')
    fpath = os.path.join(C.RESULTS_DIR, 'e20_feature_sets.csv')
    cols = list(data_by_seed(seeds[0])['A'][0].columns)
    dfA_r, _ = D.load_ciciot2023(C.CICIOT_ZIP, C.CACHE_DIR, 'fast', C.CICIOT_ROWS_PER_FILE, C.CICIOT_NATURAL_FRACTION,
                                 C.CICIOT_EXTRA_PER_CLASS, 42, C.MIN_ROWS_PER_CLASS, log, sample='random', sample_seed=0)
    trB_r, teB_r = D.load_ciciomt2024(C.CICIOMT_DIR, C.CACHE_DIR, C.CICIOMT_ROWS_PER_FILE, C.MIN_ROWS_PER_CLASS, log,
                                      sample='random', sample_seed=0)
    def _valid(d, name):
        # rows with an empty / broken label (e.g. a truncated last line of a CSV) and classes too small to split
        lab = d[D.LABEL]
        bad = lab.isna() | lab.astype(object).map(lambda v: str(v).strip().upper() in ('', 'NAN', 'NONE', 'LABEL'))
        d = d[~bad.to_numpy()]
        vc = d[D.LABEL].value_counts(); small = vc[vc < C.MIN_ROWS_PER_CLASS].index
        d = d[~d[D.LABEL].isin(small)].reset_index(drop=True)
        if bad.sum() or len(small):
            log(f"  {name}: removed {int(bad.sum()):,} rows with a missing label" +
                (f" and small classes {list(small)}" if len(small) else ""))
        return d
    dfA_r, trB_r, teB_r = (_valid(dfA_r[cols], 'A random'), _valid(trB_r[cols], 'B random train'),
                           _valid(teB_r[cols], 'B random test'))
    log(f"  random-row samples: A {len(dfA_r):,} rows, B train {len(trB_r):,} / test {len(teB_r):,} rows")
    for seed in seeds:
        versions = (('first', lambda: data_by_seed(seed)),
                    ('random', lambda: datasets_for_seed(dfA_r, dfA_r.iloc[0:0], trB_r, teB_r, seed)))
        for sampling, get in versions:
            data = get()
            for src, tgt in (('A', 'B'), ('B', 'A')):
                src_all = data[src][0].drop(columns=[D.LABEL]); tgt_all = data[tgt][0].drop(columns=[D.LABEL])
                kept, _ = A.stable_features(src_all, tgt_all, list(src_all.columns), A.DEFAULTS['ks_threshold'], seed=seed)
                unstable = [f for f in src_all.columns if f not in kept]
                if not any(k.startswith(f"e20|{sampling}|{src}->{tgt}|") and k.endswith(f"s{seed}") for k in keys):
                    _append_csv(fpath, pd.DataFrame([dict(seed=seed, sampling=sampling, direction=f'{src}->{tgt}',
                                                          n_features=len(kept), features=';'.join(kept))]))
                for scheme in ('shared4', 'shared_fine'):
                    Xtr, ytr = D.apply_scheme(data[src][0], scheme)
                    tests = {f'{NAMES[src]} (in-dataset)': D.apply_scheme(data[src][1], scheme),
                             f'{NAMES[tgt]} (cross)':      D.apply_scheme(data[tgt][1], scheme)}
                    for v, drop in (('all', []), ('stable', unstable)):
                        key = f"e20|{sampling}|{src}->{tgt}|{scheme}|{v}|s{seed}"
                        run('e20', key, v, Xtr, ytr, tests, seed,
                            dict(train=NAMES[src], scheme=scheme, direction=f'{src}->{tgt}', sampling=sampling), keys,
                            {'drop_features': drop}, base='lean')


EXPERIMENTS = {'e1': e1, 'e2': e2, 'e3': e3, 'e4': e4, 'e5': e5, 'e6': e6, 'e7': e7, 'e8': e8,
               'e9': e9, 'e10': e10, 'e11': e11, 'e12': e12,
               'e13': e13, 'e14': e14, 'e15': e15, 'e16': e16, 'e17': e17, 'e18': e18,
               'e19': e19, 'e20': e20}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', nargs='+', default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument('--seeds', nargs='+', type=int, default=C.SEEDS)
    ap.add_argument('--quick', action='store_true', help='tiny subsample, only to test that everything runs')
    a = ap.parse_args()
    if a.quick:
        C.RESULTS_DIR = os.path.join(C.RESULTS_DIR, 'quick_test'); os.makedirs(C.RESULTS_DIR, exist_ok=True)
        global LOG_FILE; LOG_FILE = os.path.join(C.RESULTS_DIR, 'run_log.txt')

    log("=" * 70); log(f"Phase 2 run: experiments {a.exp}, seeds {a.seeds}")
    xgb_dev, cat_task = A.devices(C.USE_GPU)
    log(f"XGBoost device {xgb_dev}, CatBoost task {cat_task}")
    dfA, extraA, trB, teB, dfC, dfD = load_all(a.quick)

    cache = {}
    def data_by_seed(seed):
        if seed not in cache:
            cache.clear(); cache[seed] = datasets_for_seed(dfA, extraA, trB, teB, seed, dfC, dfD)
        return cache[seed]

    for e in a.exp:
        log("-" * 70); log(f"{e.upper()}: {EXPERIMENTS[e].__doc__ or ''}".strip())
        t0 = time.time(); EXPERIMENTS[e](data_by_seed, a.seeds)
        log(f"{e.upper()} finished in {(time.time()-t0)/60:.1f} min")
    log("All done. Results in " + C.RESULTS_DIR)

if __name__ == '__main__':
    main()
