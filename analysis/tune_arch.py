"""Tune the L2 weight decay of a baseline variant (free = unconstrained NAM, mlp = fully connected MLP) exactly as Optuna_Tuning.py does for the NAM
(5-fold GroupKFold by event on the training set, fixed-effects only)."""
import json, sys
ARCH = sys.argv[1]
import numpy as np, optuna
from sklearn.model_selection import GroupKFold
import R1_common as C
import torch; torch.set_num_threads(2)
optuna.logging.set_verbosity(optuna.logging.WARNING)
df = C.load_full_data(); mask = C.original_split(df)
D = C.prepare(df, mask, C.output_set("full"))
X, y, g = D["Xtr"], D["ytr"], D["gtr"][:, 0]
base = C.load_configs(); best = {}
for gd in C.group_defs_for(C.output_set("full")):
    def obj(trial):
        cfg = {**base[gd["name"]], "weight_decay": trial.suggest_float("wd", 1e-5, 5e-2, log=True), **({"mlp_hidden": [32, 32]} if ARCH == "mlp" else {})}
        errs = []
        for tr, va in GroupKFold(5).split(X, groups=g):
            C.set_seeds(42)
            m = C.VariantGroupGMM(X.shape[1], gd["out_idx"], gd["mono_in"], gd["signs"], cfg, arch=ARCH)
            m.fit(X[tr], y[tr][:, gd["out_idx"]])
            errs.append(np.mean((m.predict(X[va]) - y[va][:, gd["out_idx"]]) ** 2, axis=0))
        return float(np.mean(errs))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(obj, n_trials=20)
    best[gd["name"]] = st.best_params["wd"]
    print(gd["name"], st.best_params, st.best_value, flush=True)
json.dump(best, open(C.RES / f"{ARCH}_weight_decay.json", "w"))
