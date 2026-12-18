"""Do unconstrained models learn the imposed monotonic directions? (R3-C3, R4-C8)
Finite-difference partial derivatives of the median prediction w.r.t. M_w and ln R_rup, evaluated at every record."""
import sys, json, joblib
import numpy as np, pandas as pd
import R1_common as C
import R1_sim as S
tags = sys.argv[1:] or ["free_full_orig_s1_untunedL2"]
df = C.load_full_data().reset_index(drop=True)
GROUPS = {"IM_E": (lambda v: ("Sa" in v or "PGV" in v or "energy" in v), +1, -1),
          "DCS": (lambda v: any(s in v for s in ["duration", "centroid", "spread"]), +1, +1),
          "fL": (lambda v: "wl_" in v, -1, -1), "fU": (lambda v: "wu_" in v, -1, -1)}
out = {}
for tag in tags:
    m = joblib.load(C.RES / f"model_{tag}.joblib"); mdl, pre, sy, yv = m["model"], m["pre"], m["sy"], m["yvars"]
    pred = lambda d: sy.inverse_transform(mdl.predict(pre.transform(d[S.stp.xvars])))
    base = pred(df)
    d1 = df.copy(); d1["Earthquake Magnitude"] += 0.05
    d2 = df.copy(); d2["ClstD (km)"] *= 1.05
    dM = (pred(d1) - base) / 0.05; dR = (pred(d2) - base) / np.log(1.05)
    R = df["ClstD (km)"].to_numpy(float); Mw = df["Earthquake Magnitude"].to_numpy(float)
    res = {}
    for g, (sel, sM, sR) in GROUPS.items():
        j = [i for i, v in enumerate(yv) if sel(v)]
        vM = (np.sign(dM[:, j]) == -sM); vR = (np.sign(dR[:, j]) == -sR)
        res[g] = dict(viol_Mw=float(vM.mean()), viol_R=float(vR.mean()),
                      viol_R_near=float(vR[R < 10].mean()) if (R < 10).any() else None,
                      viol_R_far=float(vR[R >= 10].mean()), viol_Mw_large=float(vM[Mw >= 7].mean()), viol_Mw_small=float(vM[Mw < 7].mean()))
    out[tag] = res
    print(tag); print(pd.DataFrame(res).round(3))
json.dump(out, open(C.RES / ("sign_analysis_" + "_".join(tags) + ".json"), "w"), indent=1)
