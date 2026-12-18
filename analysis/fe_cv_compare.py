"""Fixed-effects-only 5-fold GroupKFold MSE (standardized units) on the training set, same protocol as the L2 tuning
(folds by earthquake), for the constrained NAM, the unconstrained NAM and the MLP, each with its tuned L2 penalty.
Writes R1_results/fe_cv.json."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
import R1_common as C
import torch; torch.set_num_threads(1)

df = C.load_full_data(); mask = C.original_split(df)
D = C.prepare(df, mask, C.output_set("full"))
X, y, g = D["Xtr"], D["ytr"], D["gtr"][:, 0]
out = {}
for arch in ["pinam", "free", "mlp"]:
    cfg = C.load_configs()
    if arch != "pinam":
        wd = json.load(open(C.RES / f"{arch}_weight_decay.json"))
        cfg = {k: {**v, "weight_decay": wd[k], **({"mlp_hidden": [32, 32]} if arch == "mlp" else {})} for k, v in cfg.items()}
    for gd in C.group_defs_for(C.output_set("full")):
        errs = []
        for tr, va in GroupKFold(5).split(X, groups=g):
            C.set_seeds(42)
            m = C.VariantGroupGMM(X.shape[1], gd["out_idx"], gd["mono_in"], gd["signs"], cfg[gd["name"]], arch=arch)
            m.fit(X[tr], y[tr][:, gd["out_idx"]])
            errs.append(np.mean((m.predict(X[va]) - y[va][:, gd["out_idx"]]) ** 2, axis=0))
        out[f"{arch}_{gd['name']}"] = float(np.mean(errs))
        print(arch, gd["name"], round(out[f"{arch}_{gd['name']}"], 3), flush=True)
json.dump(out, open(C.RES / "fe_cv.json", "w"), indent=1)
