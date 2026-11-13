r"""
Measure inference time of the saved AegisGuard models (run AFTER the notebook).

Usage:
    python inference_timing.py --base_dir "D:\ML_Research_Implementation" [--n 10000]

It loads models/aegisguard_bundle.pkl and the individual model files, rebuilds the
same preprocessing (median impute -> log1p on skewed cols -> Min-Max -> selected
features), and times prediction on a batch of real rows from the dataset ZIP.
Prints per-model and ensemble throughput (samples/s) and latency (ms/sample),
comparable to the paper's 0.42 s/sample and ~487 samples/s claims.
"""
import argparse, glob, io, os, time, zipfile
import joblib
import numpy as np
import pandas as pd


def preprocess(frame, bundle):
    p = bundle["preprocess"]
    feats = bundle["feature_names"]
    med, lo, hi = pd.Series(p["median"]), pd.Series(p["lo"]), pd.Series(p["hi"])
    X = frame[feats].replace([np.inf, -np.inf], np.nan).astype("float32").fillna(med)
    X[p["log_cols"]] = np.log1p(X[p["log_cols"]].clip(lower=0))
    X = (X - lo[feats]) / (hi[feats] - lo[feats]).replace(0, 1)
    return X[bundle["selected_features"]].to_numpy(dtype="float32")


def load_rows(zip_path, n):
    with zipfile.ZipFile(zip_path) as z:
        name = sorted(f for f in z.namelist() if f.lower().endswith(".csv"))[0]
        with z.open(name) as fh:
            df = pd.read_csv(io.TextIOWrapper(fh), nrows=n)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_model(model_dir, name, X_check):
    """Use <name>_tuned.pkl only if it was written in the same run (newer than the
    base model) and accepts the current feature set; otherwise use <name>.pkl.
    This skips stale *_tuned.pkl files left over from older notebook versions."""
    stem = name.replace(" ", "_")
    base = os.path.join(model_dir, f"{stem}.pkl")
    tuned = os.path.join(model_dir, f"{stem}_tuned.pkl")
    if os.path.exists(tuned) and (not os.path.exists(base)
                                  or os.path.getmtime(tuned) >= os.path.getmtime(base)):
        try:
            m = joblib.load(tuned)
            m.predict_proba(X_check)
            print(f"  {name}: using tuned model")
            return m
        except Exception as e:
            print(f"  {name}: tuned file unusable ({type(e).__name__}), using base model")
    m = joblib.load(base)
    print(f"  {name}: using base model")
    return m


def time_it(fn, X, repeats=3):
    fn(X[:100])                                   # warm-up
    best = min(_once(fn, X) for _ in range(repeats))
    return len(X) / best, best / len(X) * 1000


def _once(fn, X):
    t = time.perf_counter(); fn(X); return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--n", type=int, default=10000)
    a = ap.parse_args()

    model_dir = os.path.join(a.base_dir, "models")
    bundle = joblib.load(os.path.join(model_dir, "aegisguard_bundle.pkl"))
    zip_path = glob.glob(os.path.join(a.base_dir, "data", "*.zip"))[0]
    X = preprocess(load_rows(zip_path, a.n), bundle)
    members = bundle["ensemble_members"]
    print("Loading models:")
    models = {m: load_model(model_dir, m, X[:5]) for m in members}

    print(f"Batch of {len(X):,} rows, {X.shape[1]} features\n")
    print(f"{'Model':22s} {'samples/s':>12} {'ms/sample':>10}")
    for m, mdl in models.items():
        sps, ms = time_it(mdl.predict_proba, X)
        print(f"{m:22s} {sps:12,.0f} {ms:10.4f}")

    ens = lambda Z: np.mean([mdl.predict_proba(Z) for mdl in models.values()], axis=0).argmax(1)
    sps, ms = time_it(ens, X)
    print(f"{'Ensemble (soft vote)':22s} {sps:12,.0f} {ms:10.4f}")

    # single-flow latency (one row at a time, as a real-time NIDS would see it)
    t = time.perf_counter()
    for i in range(200):
        ens(X[i:i + 1])
    print(f"\nSingle-flow ensemble latency: {(time.perf_counter() - t) / 200 * 1000:.2f} ms/flow")


if __name__ == "__main__":
    main()
