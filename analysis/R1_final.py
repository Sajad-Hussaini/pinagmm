"""Final model: ensemble of five MMER fits (seeds 1, 10, 100, 1000, 10000) on the training set,
records grouped by EQID and station (Setup.gvars). Same settings as the original Model_Training.py.
Writes R1_results/final/: seed_<s>.joblib, ensemble.joblib, preprocessor_x.joblib, scaler_y.joblib.

Usage:  python R1_final.py 1 10        (fit the given seeds)
        python R1_final.py ensemble    (average the five fitted seeds)"""
import sys
import time
import joblib
from mmer import MixedEffectEstimator, EnsembleMixedModel
import R1_common as C

SEEDS = [1, 10, 100, 1000, 10000]
OUT = C.RES / "final"
OUT.mkdir(parents=True, exist_ok=True)

df = C.load_full_data()
yv = C.output_set("full")
D = C.prepare(df, C.original_split(df), yv)

if sys.argv[1:] == ["ensemble"]:
    models = [joblib.load(OUT / f"seed_{s}.joblib") for s in SEEDS]
    joblib.dump(EnsembleMixedModel(models), OUT / "ensemble.joblib")
    joblib.dump(D["pre"], OUT / "preprocessor_x.joblib")
    joblib.dump(D["sy"], OUT / "scaler_y.joblib")
    print("ensemble saved")
else:
    configs, gdefs = C.load_configs(), C.group_defs_for(yv)
    for s in map(int, sys.argv[1:]):
        C.set_seeds(s)
        fe = C.VariantEnsembleGMM(D["Xtr"].shape[1], len(yv), configs, gdefs, arch="pinam")
        t0 = time.time()
        m = MixedEffectEstimator(fe, max_iter=40, tol=1e-4, n_jobs=2).fit(D["Xtr"], D["ytr"], D["gtr"])
        joblib.dump(m, OUT / f"seed_{s}.joblib")
        print(f"seed {s}: {len(m.log_likelihood)} EM iterations, {(time.time() - t0) / 60:.1f} min, ll {m.log_likelihood[-1]:.1f}")
