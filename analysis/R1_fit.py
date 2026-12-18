"""Fit one MMER model variant.  Usage:
python R1_fit.py --arch pinam|free|mlp --outputs full|params|params_rep --split orig|cv0..cv4 [--vs30int] [--seed 1]
"""
import argparse, copy, json, time
import joblib
import numpy as np
from mmer import MixedEffectEstimator
import R1_common as C

p = argparse.ArgumentParser()
p.add_argument("--arch", default="pinam")
p.add_argument("--outputs", default="full")
p.add_argument("--split", default="orig")
p.add_argument("--vs30int", action="store_true")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--max_iter", type=int, default=10)
p.add_argument("--suffix", default="")
a = p.parse_args()

tag = f"{a.arch}_{a.outputs}_{a.split}" + ("_vs30int" if a.vs30int else "") + f"_s{a.seed}" + a.suffix
df = C.load_full_data()
mask = C.original_split(df) if a.split == "orig" else C.cv_splits(df)[int(a.split[2:])]
yv = C.output_set(a.outputs)
D = C.prepare(df, mask, yv)
gdefs = C.group_defs_for(yv)
configs = C.load_configs()
if a.arch in ("mlp", "free") and (C.RES / f"{a.arch}_weight_decay.json").exists():
    # baselines use their own tuned L2 penalty (same Optuna/GroupKFold procedure as the NAM)
    wd = json.load(open(C.RES / f"{a.arch}_weight_decay.json"))
    for k in configs:
        configs[k] = {**configs[k], "weight_decay": wd[k], **({"mlp_hidden": [32, 32]} if a.arch == "mlp" else {})}
if a.vs30int:
    for k in configs:
        configs[k] = copy.deepcopy(configs[k])
        configs[k]["interactions"] = configs[k]["interactions"] + [
            {"features": [3, 0], "monotonic": False}, {"features": [3, 2], "monotonic": False}]
C.set_seeds(a.seed)
import torch; torch.set_num_threads(2)
fe = C.VariantEnsembleGMM(D["Xtr"].shape[1], len(yv), configs, gdefs, arch=a.arch)
t0 = time.time()
est = MixedEffectEstimator(fe, max_iter=a.max_iter, tol=1e-4, patience=3, n_probes=30, slq_steps=20, n_jobs=2)
m = est.fit(D["Xtr"], D["ytr"], D["gtr"])
el = time.time() - t0
inv = lambda z: D["sy"].inverse_transform(z)
ptr, pte = m.predict(D["Xtr"]), m.predict(D["Xte"])
out = dict(tag=tag, yvars=yv, test_index=np.where(~mask)[0], train_index=np.where(mask)[0],
           ytr=inv(D["ytr"]), yte=inv(D["yte"]), ptr=inv(ptr), pte=inv(pte),
           G=[g.copy() for g in m.G], R=m.R.copy(), scale=D["sy"].scale_.copy(), mean=D["sy"].mean_.copy(),
           ll=list(m.log_likelihood), elapsed=el)
joblib.dump(out, C.RES / f"fit_{tag}.joblib")
joblib.dump(dict(model=m, pre=D["pre"], sy=D["sy"], yvars=yv), C.RES / f"model_{tag}.joblib")
mt = C.metrics_table(out["yte"], out["pte"], yv)
print(tag, f"{el/60:.1f} min", "test mean R2", mt.R2.mean().round(3), "RMSE", np.sqrt((mt.RMSE**2).mean()).round(3))
