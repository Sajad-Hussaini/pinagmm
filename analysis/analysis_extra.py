"""(1) spectral-discretization sensitivity: log-log interpolation error of recorded spectra (R2-C2)
   (2) nonlinear-site-response test on residuals (R3-C4)
   (3) Mw-dependent distance slope of the fitted NAM (R1-C2)"""
import json, numpy as np, pandas as pd
import statsmodels.api as sm
import R1_sim as S
import R1_common as C
df = C.load_full_data().reset_index(drop=True)
out = {}
# ---------------- (1)
allp = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26,
                 0.28, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.1, 1.2,
                 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0])
sets = {"15 (this study)": [0.03, 0.05, 0.08, 0.1, 0.16, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],
        "8": [0.03, 0.08, 0.16, 0.3, 0.5, 1.0, 2.0, 4.0], "5": [0.03, 0.1, 0.3, 1.0, 4.0],
        "25": [0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.2, 0.24, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5 if False else 2.4, 3.0, 4.0]}
ev = (allp >= 0.03)
for c in S.COMPS:
    Y = np.log(df[[f"{c}_Sa_{p:g}" for p in allp]].to_numpy(float))
    for name, ps in sets.items():
        ii = [list(allp).index(p) for p in ps]
        rec = np.array([np.interp(np.log(allp[ev]), np.log(allp[ii]), y[ii]) for y in Y])
        err = rec - Y[:, ev]
        out[f"interp_{c}_{name}"] = dict(rms=float(np.sqrt((err ** 2).mean())), p95=float(np.percentile(np.abs(err), 95)),
                                         max_period_rms=float(np.sqrt((err ** 2).mean(0)).max()))
        print(c, name, out[f"interp_{c}_{name}"])
# ---------------- (2) nonlinear site test: (site + within) residual vs ln(Vs30/760) x ln(PGA_rock)
d = np.load(C.RES / "residuals.npz", allow_pickle=True); sc = d["scale"]
W = d["within"]; ST = d["st_eff"][..., 0] * sc; stl = d["st_levels"].astype(str)
sidx = {s: i for i, s in enumerate(stl)}
site_term = np.stack([ST[sidx[s]] for s in df["Station Name"]])
M = S.Model()
rock = df[S.stp.xvars].copy(); rock["Vs30 (m/s) selected for analysis"] = 760.0
pga_r = np.exp(M.mu_ln(rock)[:, S.YV.index("M_Sa_0")])
v = df["Vs30 (m/s) selected for analysis"].to_numpy(float)
xint = np.log(np.minimum(v, 760) / 760.0) * (np.log(pga_r) - np.log(pga_r).mean())
X = sm.add_constant(np.column_stack([np.log(v / 760.0), xint]))
for var in ["M_Sa_0", "M_Sa_0.2", "M_Sa_1", "M_PGV"]:
    j = S.YV.index(var); y = W[:, j] + site_term[:, j]
    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["Station Name"])[0]})
    out[f"nlsite_{var}"] = dict(coef=float(fit.params[2]), se=float(fit.bse[2]), p=float(fit.pvalues[2]))
    print(var, out[f"nlsite_{var}"])
out["n_soft_strong"] = int(((v < 300) & (pga_r > 0.1)).sum()); out["n_soft"] = int((v < 300).sum())
out["pga_r_p95"] = float(np.percentile(pga_r, 95)); out["n_pga_r_gt_0.2"] = int((pga_r > 0.2).sum())
print("records Vs30<300 & PGA_rock>0.1 g:", out["n_soft_strong"], "of", out["n_soft"], "; PGA_rock 95th pct", out["pga_r_p95"])
# ---------------- (3) magnitude-dependent distance slopes
for var in ["M_Sa_0", "M_Sa_1", "M_q_energy", "M_q_spread"]:
    j = S.YV.index(var)
    for mw in [5.5, 7.5]:
        R = np.array([10.0, 11.0, 50.0, 55.0, 150.0, 165.0])
        y = M.mu_ln(M.scen_df(np.full(6, mw), np.full(6, 1.0), R, np.full(6, 760.0), np.repeat("0", 6)))[:, j]
        sl = [(y[1] - y[0]) / np.log(1.1), (y[3] - y[2]) / np.log(1.1), (y[5] - y[4]) / np.log(1.1)]
        out[f"slope_{var}_{mw}"] = [float(s) for s in sl]
        print(var, mw, "dlnY/dlnR at 10, 50, 150 km:", np.round(sl, 2))
json.dump(out, open(C.RES / "analysis_extra.json", "w"), indent=1)
