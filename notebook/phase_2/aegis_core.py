"""
AegisGuard core: the Phase 1 pipeline as reusable functions.

The logic and default parameters are identical to AegisGuard_Laptop_v6.ipynb (Phase 1):
preprocessing (median impute, log1p on skewed features, Min-Max), four-stage balancing
(cap -> SMOTE -> ENN -> ADASYN -> cap), trust-weighted Q-score feature selection, five tree models,
soft voting, and model selection by the composite score Accuracy - 2 x macro FPR on VALIDATION data.

`run_pipeline` trains one configuration (a "variant") and evaluates it on any number of test sets,
so the same code serves in-dataset, cross-dataset, few-shot and joint experiments.
"""
import json, time, warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, matthews_corrcoef)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

ALL_MODELS = ['Random Forest', 'Extra Trees', 'LightGBM', 'XGBoost', 'CatBoost']
ENS = 'Ensemble (soft vote)'
# E8: five further model families (linear, distance-based, probabilistic, single tree, neural network),
# so that cross-dataset findings can be checked across ten different learners.
EXTRA_MODELS = ['Decision Tree', 'Logistic Regression', 'k-NN', 'Naive Bayes', 'MLP']
ZOO_MODELS = ALL_MODELS + EXTRA_MODELS
# slow learners are trained on a stratified subsample (rows per learner)
SUBSAMPLE_MODELS = {'Logistic Regression': 'small_model_max_rows', 'MLP': 'small_model_max_rows',
                    'k-NN': 'knn_max_rows'}

# ---------------------------------------------------------------- variants
# Every experiment names one of these configurations. 'full' is Phase 1 AegisGuard.
VARIANTS = {
    'full':          dict(balance='paper4', feature_select=True,  models=ALL_MODELS),
    'lean':          dict(balance='none',   feature_select=False, models=['LightGBM']),
    'no_balancing':  dict(balance='none',   feature_select=True,  models=ALL_MODELS),
    'all_features':  dict(balance='paper4', feature_select=False, models=ALL_MODELS),
    'single_lgbm':   dict(balance='paper4', feature_select=True,  models=['LightGBM']),
    'lean_no_iat':   dict(balance='none',   feature_select=False, models=['LightGBM'], drop_features=['IAT']),
    # E6: label-free harmonisation for transfer to a new network
    #   stable_features : keep only features whose distribution is similar in both datasets
    #                     (KS test on UNLABELLED training data of both datasets; computed in the runner)
    #   domain_norm     : each dataset is scaled with its own quantile transform (fitted on its own
    #                     unlabelled training data), so remaining scale differences are removed
    'lean_stable':          dict(balance='none',   feature_select=False, models=['LightGBM'], stable_features=True),
    'lean_domnorm':         dict(balance='none',   feature_select=False, models=['LightGBM'], domain_norm=True),
    'lean_stable_domnorm':  dict(balance='none',   feature_select=False, models=['LightGBM'],
                                 stable_features=True, domain_norm=True),
    'full_stable_domnorm':  dict(balance='paper4', feature_select=True,  models=ALL_MODELS,
                                 stable_features=True, domain_norm=True),
    # E9: established label-free domain adaptation baselines (use unlabelled target rows)
    #   coral             : CORAL - source features re-coloured to the target covariance (Sun et al., 2016)
    #   importance_weight : source rows weighted by p(target|x)/p(source|x) from a domain classifier
    'lean_coral':           dict(balance='none',   feature_select=False, models=['LightGBM'], coral=True),
    'lean_iw':              dict(balance='none',   feature_select=False, models=['LightGBM'], importance_weight=True),
    'lean_stable_iw':       dict(balance='none',   feature_select=False, models=['LightGBM'],
                                 stable_features=True, importance_weight=True),
    # E13: DANN vs. the same network without the domain head (needs unlabelled target rows)
    'dann':                 dict(balance='none',   feature_select=False, models=['NN', 'DANN']),
    'dann_stable':          dict(balance='none',   feature_select=False, models=['NN', 'DANN'], stable_features=True),
    'dann_only':            dict(balance='none',   feature_select=False, models=['DANN']),
    # E14: stable features refined by adversarial feature removal (features passed as override)
    'lean_adv':             dict(balance='none',   feature_select=False, models=['LightGBM']),
    # E10: KS-threshold sweep (threshold passed as override)
    'lean_ks':              dict(balance='none',   feature_select=False, models=['LightGBM'], stable_features=True),
    # E8: ten learners, all features / stable features, no balancing or feature selection
    'zoo':                  dict(balance='none',   feature_select=False, models=ZOO_MODELS),
    'zoo_stable':           dict(balance='none',   feature_select=False, models=ZOO_MODELS, stable_features=True),
}

DEFAULTS = dict(
    balance='paper4', max_per_class=40000, min_per_class=4000, max_smote_ratio=5,
    feature_select=True, fs_keep_fraction=0.46, force_keep=['IAT'], fs_sample=100000,
    skew_log_threshold=3.0, models=ALL_MODELS, drop_features=[],
    tree_max_samples=150000, early_stop=30, ensemble_tolerance=0.03,
    stable_features=False, domain_norm=False, ks_threshold=0.25,
    small_model_max_rows=150000, knn_max_rows=50000,
    coral=False, coral_eps=1.0, importance_weight=False, iw_clip=(0.1, 10.0), adapt_max_rows=200000,
    dann_epochs=15, dann_lam_scale=1.0,
)


def variant_config(name, **overrides):
    cfg = dict(DEFAULTS); cfg.update(VARIANTS[name]); cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------- GPU check (same as Phase 1)
_DEVICE = None
def devices(use_gpu='auto'):
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    import xgboost, catboost
    def xgb_ok():
        try:
            m = xgboost.XGBClassifier(n_estimators=2, tree_method='hist', device='cuda', verbosity=0)
            m.fit(np.random.rand(64, 4), np.random.randint(0, 2, 64))
            return json.loads(m.get_booster().save_config())['learner']['generic_param']['device'].startswith('cuda')
        except Exception:
            return False
    def cat_ok():
        try:
            m = catboost.CatBoostClassifier(iterations=2, task_type='GPU', verbose=0, allow_writing_files=False)
            m.fit(np.random.rand(64, 4), np.random.randint(0, 2, 64)); return True
        except Exception:
            return False
    if use_gpu is False:
        _DEVICE = ('cpu', 'CPU')
    else:
        _DEVICE = ('cuda' if xgb_ok() else 'cpu', 'GPU' if cat_ok() else 'CPU')
    return _DEVICE


# ---------------------------------------------------------------- preprocessing
class Preprocessor:
    """Median imputation, log1p on non-negative features with skew > threshold, Min-Max.
    Fitted on training rows only."""
    def __init__(self, skew_log_threshold=3.0):
        self.t = skew_log_threshold

    def fit(self, Xdf):
        self.features = list(Xdf.columns)
        self.median = Xdf.median()
        tmp = Xdf.fillna(self.median)
        self.log_cols = [c for c in self.features if tmp[c].min() >= 0 and tmp[c].skew() > self.t]
        tmp[self.log_cols] = np.log1p(tmp[self.log_cols])
        self.lo, self.hi = tmp.min(), tmp.max()
        self.missing = Xdf.isna().any().to_numpy()
        return self

    def transform(self, Xdf):
        X = Xdf[self.features].fillna(self.median)
        X[self.log_cols] = np.log1p(X[self.log_cols].clip(lower=0))
        span = (self.hi - self.lo).replace(0, 1)
        return ((X - self.lo) / span).to_numpy(dtype='float32')


class DomainNorm:
    """Per-dataset quantile normalisation: median imputation, then a quantile transform to [0, 1]
    fitted on ONE dataset's (unlabelled) rows. Fit one instance per dataset."""
    def fit(self, Xdf):
        from sklearn.preprocessing import QuantileTransformer
        self.features = list(Xdf.columns)
        self.median = Xdf.median()
        self.missing = Xdf.isna().any().to_numpy()
        X = Xdf.fillna(self.median).to_numpy(dtype='float64')
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution='uniform',
                                      subsample=200000, random_state=0).fit(X)
        return self

    def transform(self, Xdf):
        X = Xdf[self.features].fillna(self.median).to_numpy(dtype='float64')
        return self.qt.transform(X).astype('float32')


def stable_features(src_df, tgt_df, features, threshold=0.25, n=20000, seed=0):
    """Features whose marginal distribution is similar in source and target (two-sample KS statistic
    < threshold). Uses unlabelled rows only, so no target labels are needed. Returns (kept, ks)."""
    from scipy.stats import ks_2samp
    rng = np.random.default_rng(seed)
    a = src_df.iloc[rng.choice(len(src_df), min(n, len(src_df)), replace=False)]
    b = tgt_df.iloc[rng.choice(len(tgt_df), min(n, len(tgt_df)), replace=False)]
    ks = {}
    for f in features:
        va, vb = a[f].dropna().to_numpy(), b[f].dropna().to_numpy()
        ks[f] = float(ks_2samp(va, vb).statistic) if len(va) and len(vb) else 1.0
    kept = [f for f in features if ks[f] < threshold]
    return kept, ks


def class_conditional_stable(src_X, src_y, tgt_X, tgt_y, features, threshold=0.25, frac=0.5, min_rows=200,
                             min_features=5, n=20000, seed=0):
    """Class-conditional refinement of the stable features (E19). src_y are the source labels, tgt_y are
    PSEUDO-labels of unlabelled target rows (label-free), or true target labels for the oracle check only.
    For every class with at least min_rows rows on both sides, the KS statistic of each feature is computed
    within that class; a feature is dropped if KS >= threshold in at least frac of these classes, i.e. it
    differs even for the same kind of traffic (changed meaning, not a different class mix).
    Returns (kept, table rows, classes used)."""
    from scipy.stats import ks_2samp
    rng = np.random.default_rng(seed)
    src_y = np.asarray(src_y, dtype=object); tgt_y = np.asarray(tgt_y, dtype=object)
    cs, ct = Counter(src_y), Counter(tgt_y)
    classes = sorted(c for c in set(cs) & set(ct) if cs[c] >= min_rows and ct[c] >= min_rows)
    if not classes:
        return list(features), [], []
    ks = {f: [] for f in features}
    for c in classes:
        ia = np.flatnonzero(src_y == c); ib = np.flatnonzero(tgt_y == c)
        a = src_X.iloc[rng.choice(ia, min(n, len(ia)), replace=False)]
        b = tgt_X.iloc[rng.choice(ib, min(n, len(ib)), replace=False)]
        for f in features:
            va, vb = a[f].dropna().to_numpy(), b[f].dropna().to_numpy()
            ks[f].append(float(ks_2samp(va, vb).statistic) if len(va) and len(vb) else 1.0)
    n_shift = {f: int(sum(v >= threshold for v in ks[f])) for f in features}
    kept = [f for f in features if n_shift[f] < frac * len(classes)]
    if len(kept) < min_features:                      # never strip the model bare: keep the least shifted ones
        kept = sorted(features, key=lambda f: float(np.mean(ks[f])))[:min_features]
    rows = [dict(feature=f, cls=c, ks_class=ks[f][i]) for f in features for i, c in enumerate(classes)]
    return kept, rows, classes


# ---------------------------------------------------------------- label-free domain adaptation (E9, E10)
def _sample_rows(X, n, seed):
    if len(X) <= n:
        return X
    return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


class Coral:
    """CORAL (Sun, Feng & Saenko, AAAI 2016): x_s -> (x_s - mu_s) C_s^(-1/2) C_t^(1/2) + mu_t, so that the
    source features get the mean and covariance of the (unlabelled) target features. eps is added to the
    diagonals (the 'add 1' regulariser of the paper) because features are scaled to [0, 1]."""
    def fit(self, Xs, Xt, eps=1.0):
        def mpow(C, p):
            w, V = np.linalg.eigh(C)
            w = np.clip(w, 1e-12, None)
            return (V * w ** p) @ V.T
        d = Xs.shape[1]
        Cs = np.cov(Xs, rowvar=False) + eps * np.eye(d)
        Ct = np.cov(Xt, rowvar=False) + eps * np.eye(d)
        self.mu_s, self.mu_t = Xs.mean(0), Xt.mean(0)
        self.A = mpow(Cs, -0.5) @ mpow(Ct, 0.5)
        return self

    def transform(self, X):
        return ((X - self.mu_s) @ self.A + self.mu_t).astype('float32')


def domain_classifier(Xs, Xt, seed, n=100000, folds=3):
    """Trains a LightGBM to tell source rows from target rows (no attack labels used).
    Returns (cross-validated AUC, accuracy, fitted model on all rows, feature importances).
    AUC 0.5 = the two datasets look the same; AUC 1.0 = every row reveals its dataset."""
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    a, b = _sample_rows(Xs, n, seed), _sample_rows(Xt, n, seed + 1)
    X = np.vstack([a, b]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    make = lambda: LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=-1)
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    model = make().fit(X, y)
    return float(roc_auc_score(y, p)), float(((p > 0.5) == y).mean()), model, model.feature_importances_


def importance_weights(Xs_train, Xt, seed, clip=(0.1, 10.0), n=100000):
    """Covariate-shift importance weights w(x) = p(target|x) / p(source|x) * n_s / n_t, with a logistic-
    regression domain classifier as in Bickel et al. (JMLR 2009); clipped and normalised to mean 1.
    The LightGBM domain AUC (separability of the two datasets) is reported as a diagnostic.
    Returns (weights, info)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    auc, _, _, _ = domain_classifier(Xs_train, Xt, seed, n=n)
    a, b = _sample_rows(Xs_train, n, seed), _sample_rows(Xt, n, seed + 1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    lr.fit(np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))])
    p = np.clip(lr.predict_proba(Xs_train)[:, 1], 1e-6, 1 - 1e-6)
    w = np.clip(p / (1 - p) * len(a) / len(b), *clip)
    w = w / w.mean()
    ess = float(w.sum() ** 2 / (w ** 2).sum() / len(w))        # effective sample size, fraction of rows
    return w.astype('float32'), {'domain_auc': auc, 'iw_ess': ess, 'iw_max': float(w.max())}


def adversarial_feature_removal(src_df, tgt_df, start_features, target_auc=0.8, min_features=8, seed=0,
                                n=50000, log=print):
    """Label-free multivariate refinement (E14): starting from `start_features`, repeatedly train a domain
    classifier (source vs. target rows, no attack labels) and drop the feature it relies on most (gain), until
    its cross-validated AUC is <= target_auc or only min_features remain. Returns (features, path) where path
    lists (n_features, auc, dropped feature) for every step."""
    from lightgbm import LGBMClassifier
    feats = list(start_features); path = []
    while True:
        pre = Preprocessor().fit(src_df[feats])
        Xs, Xt = pre.transform(src_df[feats]), pre.transform(tgt_df[feats])
        auc, _, _, _ = domain_classifier(Xs, Xt, seed, n=n)
        a, b = _sample_rows(Xs, n, seed), _sample_rows(Xt, n, seed + 1)
        m = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=seed, verbose=-1,
                           n_jobs=-1).fit(np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))])
        gain = m.booster_.feature_importance('gain')
        top = feats[int(np.argmax(gain))]
        stop = auc <= target_auc or len(feats) <= min_features
        path.append((len(feats), auc, '' if stop else top))
        log(f"    adversarial removal: {len(feats)} features, domain AUC {auc:.3f}" + ('' if stop else f", drop {top}"))
        if stop:
            return feats, path
        feats.remove(top)


# ---------------------------------------------------------------- balancing (Phase 1 Cell 4)
def balance(X, y, cfg, seed):
    """mode: 'paper4' (cap->SMOTE->ENN->ADASYN->cap), 'simple' (cap->SMOTE->cap), 'cap', 'none'."""
    from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
    from imblearn.under_sampling import EditedNearestNeighbours
    mode = cfg['balance']
    if mode == 'none':
        return X, y, {'adasyn_fallback': False}
    rng = np.random.default_rng(seed)
    MAX, MIN, RATIO = cfg['max_per_class'], cfg['min_per_class'], cfg['max_smote_ratio']

    def cap(X, y, limit):
        keep = np.concatenate([ids if len(ids) <= limit else rng.choice(ids, limit, replace=False)
                               for ids in (np.flatnonzero(y == c) for c in np.unique(y))])
        keep.sort(); return X[keep], y[keep]

    def smote_to(X, y, tgt):
        tgt = {c: t for c, t in tgt.items() if t > (y == c).sum()}
        if not tgt:
            return X, y
        smallest = min((y == c).sum() for c in tgt)
        if smallest < 2:
            return RandomOverSampler(sampling_strategy=tgt, random_state=seed).fit_resample(X, y)
        return SMOTE(sampling_strategy=tgt, random_state=seed,
                     k_neighbors=int(min(5, smallest - 1))).fit_resample(X, y)

    info = {'adasyn_fallback': False}
    Xb, yb = cap(X, y, MAX)
    if mode == 'cap':
        return Xb, yb, info
    n_real = Counter(yb)
    target = {c: int(min(MIN, n * RATIO)) for c, n in n_real.items() if n < MIN}
    target = {c: t for c, t in target.items() if t > n_real[c]}
    grown = sorted(target)
    if grown and mode == 'paper4':
        half = {c: n_real[c] + (target[c] - n_real[c]) // 2 for c in grown}
        Xb, yb = smote_to(Xb, yb, half)
        try:
            enn = EditedNearestNeighbours(sampling_strategy=grown, n_neighbors=3, kind_sel='mode', n_jobs=-1)
            enn.fit_resample(Xb, yb)
            keep = np.zeros(len(yb), dtype=bool); keep[enn.sample_indices_] = True
            for c in grown:
                m = yb == c
                if keep[m].sum() < 0.5 * m.sum():
                    keep[m] = True
            Xb, yb = Xb[keep], yb[keep]
        except Exception:
            pass
        try:
            tgt = {c: t for c, t in target.items() if t > (yb == c).sum()}
            if tgt:
                Xb, yb = ADASYN(sampling_strategy=tgt, random_state=seed, n_neighbors=5).fit_resample(Xb, yb)
        except Exception:
            info['adasyn_fallback'] = True
        Xb, yb = smote_to(Xb, yb, target)
    elif grown:
        Xb, yb = smote_to(Xb, yb, target)
    Xb, yb = cap(Xb, yb, MAX)
    perm = rng.permutation(len(yb))
    return Xb[perm].astype('float32'), yb[perm], info


# ---------------------------------------------------------------- feature selection (Phase 1 Cell 5)
def strat_sub(X, y, n, seed):
    if len(y) <= n:
        return X, y
    try:
        i, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    except ValueError:
        i = np.random.default_rng(seed).choice(len(y), n, replace=False)
    return X[i], y[i]


def qscore_select(X, y, features, missing_mask, cfg, seed):
    Xs, ys = strat_sub(X, y, cfg['fs_sample'], seed)
    norm = lambda a: (a - a.min()) / (a.max() - a.min() + 1e-9)
    f = np.nan_to_num(f_classif(Xs, ys)[0], nan=0.0, posinf=0.0, neginf=0.0)
    mi = mutual_info_classif(Xs, ys, random_state=seed, n_jobs=-1)
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1,
                                random_state=seed).fit(Xs, ys).feature_importances_
    Q = np.sqrt((norm(f) ** 2 + norm(mi) ** 2 + norm(rf) ** 2) / 3)
    trust = np.where(Xs.var(axis=0) > 1e-5, 1.0, 0.1) * np.where(missing_mask, 0.8, 1.0)
    score = Q * trust
    ranking = np.argsort(score)[::-1]
    sel = list(ranking[:int(len(features) * cfg['fs_keep_fraction'])])
    for name in cfg['force_keep']:
        if name in features and features.index(name) not in sel:
            sel.append(features.index(name))
    table = pd.DataFrame({'feature': features, 'score': score, 'selected': [i in sel for i in range(len(features))]})
    return np.array(sel), table.sort_values('score', ascending=False)


# ---------------------------------------------------------------- models (Phase 1 Cell 6)
def make_model(name, n_classes, cfg, seed, n_train):
    xgb_dev, cat_task = devices()
    rows = int(min(cfg['tree_max_samples'], n_train))
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier
    p = {
        'Random Forest': lambda: RandomForestClassifier(n_estimators=200, max_features='sqrt', bootstrap=True,
                                                        max_samples=rows, n_jobs=-1, random_state=seed),
        'Extra Trees':   lambda: ExtraTreesClassifier(n_estimators=200, max_features='sqrt', bootstrap=True,
                                                      max_samples=rows, n_jobs=-1, random_state=seed),
        'LightGBM':      lambda: LGBMClassifier(n_estimators=600, learning_rate=0.06, num_leaves=63,
                                                min_child_samples=20, subsample=0.8, subsample_freq=1,
                                                colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1,
                                                random_state=seed, verbose=-1),
        'XGBoost':       lambda: XGBClassifier(n_estimators=600, learning_rate=0.08, max_depth=8, min_child_weight=2,
                                               subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                               tree_method='hist', device=xgb_dev,
                                               early_stopping_rounds=cfg['early_stop'],
                                               eval_metric='mlogloss' if n_classes > 2 else 'logloss',
                                               random_state=seed, verbosity=0),
        'CatBoost':      lambda: CatBoostClassifier(iterations=400, learning_rate=0.12, depth=7, l2_leaf_reg=3.0,
                                                    bootstrap_type='Bernoulli', subsample=0.8, task_type=cat_task,
                                                    early_stopping_rounds=cfg['early_stop'], random_seed=seed,
                                                    verbose=0, allow_writing_files=False),
        'Decision Tree': lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=seed),
        'Logistic Regression': lambda: LogisticRegression(C=1.0, max_iter=500, random_state=seed),
        'k-NN':          lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        'Naive Bayes':   lambda: GaussianNB(),
        'NN':            lambda: DANNClassifier(n_classes, seed, epochs=cfg['dann_epochs'], adversarial=False),
        'DANN':          lambda: DANNClassifier(n_classes, seed, epochs=cfg['dann_epochs'], adversarial=True,
                                                lam_scale=cfg['dann_lam_scale']),
        'MLP':           lambda: MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=512, learning_rate_init=1e-3,
                                               max_iter=60, early_stopping=True, n_iter_no_change=5,
                                               random_state=seed),
    }
    return p[name]()


def _stratified_cap(y, n_max, seed):
    """Indices of a stratified subsample of at most n_max rows (every class keeps at least 1 row)."""
    if len(y) <= n_max:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ids = np.flatnonzero(y == c)
        k = max(1, int(round(len(ids) * n_max / len(y))))
        idx.append(rng.choice(ids, min(k, len(ids)), replace=False))
    return np.sort(np.concatenate(idx))


class DANNClassifier:
    """Domain-adversarial neural network (Ganin et al., JMLR 2016) for tabular features.
    Feature extractor (in -> 128 -> 64), label head (64 -> K) and domain head (64 -> 64 -> 1) with a gradient
    reversal layer; lambda follows the schedule 2/(1+exp(-10 p)) - 1 of the paper. With adversarial=False the
    same network is trained without the domain head ('NN', the no-adaptation reference).
    Unlabelled target rows are passed to fit(); no target labels are used."""
    def __init__(self, n_classes, seed=0, epochs=15, batch=512, lr=1e-3, adversarial=True, max_rows=200000,
                 lam_scale=1.0):
        self.K, self.seed, self.epochs, self.batch, self.lr = n_classes, seed, epochs, batch, lr
        self.lam_scale = lam_scale
        self.adversarial, self.max_rows = adversarial, max_rows
        self.classes_ = np.arange(n_classes)

    def _clip(self, X):
        return np.clip(np.nan_to_num(np.asarray(X, dtype='float32')), -10, 10)

    def fit(self, X, y, X_target=None):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        X, y = self._clip(X), np.asarray(y, dtype='int64')
        if len(y) > self.max_rows:
            keep = _stratified_cap(y, self.max_rows, self.seed); X, y = X[keep], y[keep]
        Xt = self._clip(X_target) if (self.adversarial and X_target is not None) else None
        d = X.shape[1]

        class GradReverse(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, lam):
                ctx.lam = lam; return x.view_as(x)
            @staticmethod
            def backward(ctx, g):
                return -ctx.lam * g, None

        feat = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU()).to(dev)
        head = nn.Linear(64, self.K).to(dev)
        dom = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
        params = list(feat.parameters()) + list(head.parameters()) + (list(dom.parameters()) if Xt is not None else [])
        opt = torch.optim.Adam(params, lr=self.lr)
        ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
        Xs_t = torch.tensor(X, device=dev); ys_t = torch.tensor(y, device=dev)
        Xt_t = torch.tensor(Xt, device=dev) if Xt is not None else None
        n = len(y); steps = max(1, n // self.batch); total = self.epochs * steps; it = 0
        for ep in range(self.epochs):
            order = torch.tensor(rng.permutation(n), device=dev)
            for b in range(steps):
                idx = order[b * self.batch:(b + 1) * self.batch]
                f = feat(Xs_t[idx]); loss = ce(head(f), ys_t[idx])
                if Xt_t is not None:
                    p = it / total; lam = self.lam_scale * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
                    ti = torch.randint(0, len(Xt_t), (len(idx),), device=dev)
                    ft = feat(Xt_t[ti])
                    z = torch.cat([GradReverse.apply(f, lam), GradReverse.apply(ft, lam)])
                    dl = torch.cat([torch.zeros(len(idx), 1, device=dev), torch.ones(len(idx), 1, device=dev)])
                    loss = loss + bce(dom(z), dl)
                opt.zero_grad(); loss.backward(); opt.step(); it += 1
        self.feat, self.head, self.dev = feat.eval(), head.eval(), dev
        return self

    def predict_proba(self, X):
        import torch
        out = []
        with torch.no_grad():
            Xc = self._clip(X)
            for i in range(0, len(Xc), 65536):
                xb = torch.tensor(Xc[i:i + 65536], device=self.dev)
                out.append(torch.softmax(self.head(self.feat(xb)), 1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, self.K))


def fit_model(name, Xtr, ytr, Xv, yv, n_classes, cfg, seed, sample_weight=None, X_target=None):
    import lightgbm as lgb
    if name in SUBSAMPLE_MODELS:
        keep = _stratified_cap(ytr, int(cfg[SUBSAMPLE_MODELS[name]]), seed)
        Xtr, ytr = Xtr[keep], ytr[keep]
        sample_weight = None if sample_weight is None else sample_weight[keep]
    def _fit(model):
        if name == 'LightGBM':
            model.fit(Xtr, ytr, sample_weight=sample_weight, eval_set=[(Xv, yv)],
                      callbacks=[lgb.early_stopping(cfg['early_stop'], verbose=False)])
        elif name == 'XGBoost':
            model.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
        elif name == 'CatBoost':
            model.fit(Xtr, ytr, eval_set=(Xv, yv))
        elif name == 'DANN':
            model.fit(Xtr, ytr, X_target)
        else:
            model.fit(Xtr, ytr)
        return model
    try:
        return _fit(make_model(name, n_classes, cfg, seed, len(ytr)))
    except Exception:
        if name not in ('XGBoost', 'CatBoost'):
            raise
        m = make_model(name, n_classes, cfg, seed, len(ytr))      # GPU failed -> CPU
        m.set_params(**({'device': 'cpu'} if name == 'XGBoost' else {'task_type': 'CPU'}))
        return _fit(m)


def full_proba(model, X, n_classes):
    """predict_proba with columns for every class, even if a class was missing in training."""
    p = np.asarray(model.predict_proba(X))
    if p.shape[1] == n_classes:
        return p
    out = np.zeros((len(X), n_classes), dtype=float)
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


# ---------------------------------------------------------------- metrics (Phase 1)
def evaluate(y_true, y_pred, n_classes, benign_idx):
    y_pred = np.asarray(y_pred).ravel().astype(int)
    labels = np.arange(n_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    present = cm.sum(axis=1) > 0                        # classes that occur in this test set
    FP = cm.sum(axis=0) - np.diag(cm)
    TN = cm.sum() - (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm))
    fpr = float((FP / (FP + TN + 1e-9))[present].mean())
    far = det = float('nan')
    if benign_idx is not None and cm[benign_idx].sum() > 0:
        far = float(1 - cm[benign_idx, benign_idx] / cm[benign_idx].sum())
        attacks = cm.sum() - cm[benign_idx].sum()
        det = float(1 - (cm[:, benign_idx].sum() - cm[benign_idx, benign_idx]) / max(attacks, 1))
    acc = accuracy_score(y_true, y_pred)
    lp = labels[present]
    return {'accuracy': acc,
            'precision': precision_score(y_true, y_pred, labels=lp, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, labels=lp, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, labels=lp, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, labels=lp, average='macro', zero_division=0),
            'mcc': float(matthews_corrcoef(y_true, y_pred)),
            'fpr': fpr, 'benign_far': far, 'attack_detection': det, 'composite': acc - 2 * fpr}


def per_class_f1(y_true, y_pred, class_names):
    f = f1_score(y_true, y_pred, labels=np.arange(len(class_names)), average=None, zero_division=0)
    support = np.bincount(np.asarray(y_true, dtype=int), minlength=len(class_names))
    return pd.DataFrame({'class': class_names, 'f1': f, 'support': support})


# ---------------------------------------------------------------- one full run
def run_pipeline(train_df, train_labels, test_sets, cfg, seed, val_fraction=0.2, log=print,
                 keep_predictions=False, keep_models=False, target_ref=None):
    """
    train_df     : DataFrame of raw features (training pool; may combine several datasets)
    train_labels : array of string labels (already mapped to the chosen label scheme)
    test_sets    : {name: (DataFrame, string labels)}  never used for any decision
    target_ref   : unlabelled training rows of the target dataset (only for CORAL / importance weighting)
    Returns (rows, extras): rows = list of metric dicts (one per model and test set),
    extras = selected features, class names, per-class F1, timing, confusion matrices.
    """
    t_start = time.time()
    features = [c for c in train_df.columns if c not in cfg['drop_features']]
    if len(features) < 2:
        raise ValueError(f'only {len(features)} features left after dropping {len(cfg["drop_features"])}')
    labels = np.asarray(train_labels, dtype=object)

    # stratified validation split from the training pool (target test data is never used)
    idx = np.arange(len(labels))
    counts = Counter(labels)
    strat = labels if min(counts.values()) >= 2 else None
    i_tr, i_va = train_test_split(idx, test_size=val_fraction, stratify=strat, random_state=seed)

    le = LabelEncoder().fit(labels)
    classes = list(le.classes_); K = len(classes)
    benign = classes.index('BENIGN') if 'BENIGN' in classes else None

    if cfg.get('domain_norm'):
        pre = DomainNorm().fit(train_df.iloc[i_tr][features])           # source dataset's own scaler
    else:
        pre = Preprocessor(cfg['skew_log_threshold']).fit(train_df.iloc[i_tr][features])
    X_tr = pre.transform(train_df.iloc[i_tr]); y_tr = le.transform(labels[i_tr])
    X_va = pre.transform(train_df.iloc[i_va]); y_va = le.transform(labels[i_va])

    adapt_info, coral, w_bal = {}, None, None
    if cfg.get('coral') or cfg.get('importance_weight'):
        if target_ref is None:
            raise ValueError('CORAL / importance weighting need target_ref (unlabelled target rows)')
        if cfg['balance'] != 'none':
            raise ValueError('CORAL / importance weighting are implemented for balance="none" only')
        X_t = _sample_rows(pre.transform(target_ref), cfg['adapt_max_rows'], seed)
        if cfg.get('coral'):
            coral = Coral().fit(_sample_rows(X_tr, cfg['adapt_max_rows'], seed), X_t, cfg['coral_eps'])
            X_tr, X_va = coral.transform(X_tr), coral.transform(X_va)
        if cfg.get('importance_weight'):
            w_bal, adapt_info = importance_weights(X_tr, X_t, seed, tuple(cfg['iw_clip']))
            log(f"    importance weights: domain AUC {adapt_info['domain_auc']:.3f}, "
                f"effective sample size {100*adapt_info['iw_ess']:.1f} %, max weight {adapt_info['iw_max']:.1f}")

    X_bal, y_bal, binfo = balance(X_tr, y_tr, cfg, seed)
    X_dann = None
    if 'DANN' in cfg['models']:
        if target_ref is None:
            raise ValueError('DANN needs target_ref (unlabelled target rows)')
        X_dann = _sample_rows(pre.transform(target_ref), cfg['adapt_max_rows'], seed)

    if cfg['feature_select']:
        sel, fs_table = qscore_select(X_bal, y_bal, features, pre.missing, cfg, seed)
    else:
        sel, fs_table = np.arange(len(features)), None
    sel_names = [features[i] for i in sel]

    models, val_res, pv = {}, {}, {}
    for name in cfg['models']:
        t0 = time.time()
        m = fit_model(name, X_bal[:, sel], y_bal, X_va[:, sel], y_va, K, cfg, seed, sample_weight=w_bal,
                      X_target=None if X_dann is None else X_dann[:, sel])
        models[name] = m
        pv[name] = full_proba(m, X_va[:, sel], K)
        val_res[name] = evaluate(y_va, pv[name].argmax(1), K, benign)
        val_res[name]['train_time'] = time.time() - t0

    if len(models) > 1:
        best = max(r['accuracy'] for r in val_res.values())
        members = [n for n in models if val_res[n]['accuracy'] >= best - cfg['ensemble_tolerance']]
        val_res[ENS] = evaluate(y_va, np.mean([pv[n] for n in members], 0).argmax(1), K, benign)
    else:
        members = list(models)
    selected = max(val_res, key=lambda n: val_res[n]['composite'])

    rows, extras = [], {'classes': classes, 'selected_features': sel_names, 'fs_table': fs_table,
                        'members': members, 'selected_model': selected, 'per_class': {}, 'cm': {},
                        'adasyn_fallback': binfo['adasyn_fallback'], 'train_rows': len(y_bal),
                        'adapt_info': adapt_info}
    for tname, tset in test_sets.items():
        tdf, tlab = tset[0], tset[1]
        ref = tset[2] if len(tset) > 2 else None     # unlabelled training rows of the test dataset
        if cfg.get('domain_norm') and ref is not None:
            tpre = DomainNorm().fit(ref[features])                     # target dataset's own scaler
        else:
            tpre = pre
        tlab = np.asarray(tlab, dtype=object)
        known = np.isin(tlab, classes)                     # rows whose class the model knows
        if not known.all():
            log(f"    [{tname}] {(~known).sum():,} test rows have classes unseen in training -> excluded")
        tdf, tlab = tdf[known], tlab[known]
        X_te = tpre.transform(tdf)
        if coral is not None and '(in-dataset)' in tname:
            X_te = coral.transform(X_te)      # source test rows get the same mapping as the source training rows
        X_te = X_te[:, sel]; y_te = le.transform(tlab)
        t0 = time.time()
        pt = {n: full_proba(m, X_te, K) for n, m in models.items()}
        pred_time = time.time() - t0
        preds = {n: p.argmax(1) for n, p in pt.items()}
        if len(models) > 1:
            preds[ENS] = np.mean([pt[n] for n in members], 0).argmax(1)
        for n, yp in preds.items():
            r = evaluate(y_te, yp, K, benign)
            r.update(model=n, test=tname, selected=(n == selected), n_test=len(y_te),
                     n_features=len(sel), train_rows=len(y_bal))
            rows.append(r)
        ysel = preds[selected]
        extras['per_class'][tname] = per_class_f1(y_te, ysel, classes)
        extras['cm'][tname] = confusion_matrix(y_te, ysel, labels=np.arange(K))
        extras.setdefault('pred_time_per_10k', {})[tname] = pred_time / max(len(y_te), 1) * 1e4
        if keep_predictions:
            extras.setdefault('pred', {})[tname] = (y_te, ysel)
    extras['total_time'] = time.time() - t_start
    if keep_models:
        extras['model'] = dict(models=models, members=members, selected=selected, pre=pre, sel=sel, coral=coral,
                               le=le, n_classes=K, features=features)
    return rows, extras


def predict_proba_df(model_info, df):
    """Class probabilities of a trained run (selected model, or the soft-voting ensemble)."""
    m = model_info
    X = m['pre'].transform(df[m['features']])[:, m['sel']]
    names = m['members'] if m['selected'] == ENS else [m['selected']]
    return np.mean([full_proba(m['models'][n], X, m['n_classes']) for n in names], axis=0)


def pseudo_labels(proba, classes, X_target, method='confidence', threshold=0.9, n_clusters=100,
                  min_purity=0.6, max_per_class=None, seed=0):
    """Label-free pseudo-labelling of unlabelled target rows.
    'confidence': keep rows whose top predicted probability >= threshold.
    'cluster'   : k-means on the target rows; every cluster whose predicted labels agree for at least
                  min_purity of its rows gets that majority label for all its rows (cluster smoothing),
                  then the confidence filter is applied with a lower threshold (threshold - 0.2).
    Returns (row indices, string labels)."""
    pred = proba.argmax(1); conf = proba.max(1)
    rng = np.random.default_rng(seed)
    if method == 'cluster':
        from sklearn.cluster import MiniBatchKMeans
        k = int(min(n_clusters, max(2, len(X_target) // 50)))
        fit_idx = rng.choice(len(X_target), min(len(X_target), 200000), replace=False)
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3).fit(X_target[fit_idx])
        cl = km.predict(X_target)
        new_pred = pred.copy(); keep = np.zeros(len(pred), dtype=bool)
        for c in np.unique(cl):
            m = cl == c
            vals, cnt = np.unique(pred[m], return_counts=True)
            if cnt.max() / m.sum() >= min_purity:
                new_pred[m] = vals[cnt.argmax()]
                keep[m] = conf[m] >= max(0.5, threshold - 0.2)
        pred, idx = new_pred, np.flatnonzero(keep)
    else:
        idx = np.flatnonzero(conf >= threshold)
    if max_per_class:                                    # avoid one class flooding the training pool
        out = []
        for c in np.unique(pred[idx]):
            ic = idx[pred[idx] == c]
            out.append(ic if len(ic) <= max_per_class else rng.choice(ic, max_per_class, replace=False))
        idx = np.sort(np.concatenate(out)) if out else idx[:0]
    return idx, np.asarray(classes, dtype=object)[pred[idx]]
