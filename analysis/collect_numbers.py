"""Collects every number quoted in the revised manuscript and response letter into R1_results/numbers.json."""
import glob
import json
import joblib
import numpy as np
import pandas as pd
import R1_sim as S
import R1_common as C

R = C.RES
N = {}
df = C.load_full_data(); trm = C.original_split(df)
mw, rr = df["Earthquake Magnitude"].astype(float), df["ClstD (km)"].astype(float)
vs, zt = df["Vs30 (m/s) selected for analysis"].astype(float), df["Depth to Top Of Fault Rupture Model"].astype(float)
cc = df["Earthquake Name"].str.contains("Chi-Chi")
neq = lambda m: int(df.loc[m, "EQID"].nunique())

# ---------------- data
N.update(n_rec=len(df), n_st=int(df["Station Name"].nunique()), n_tr=int(trm.sum()), n_te=int((~trm).sum()),
         n_eq=int(df["EQID"].nunique()), eq_tr=neq(trm), eq_te=neq(~trm), n_names=int(df["Earthquake Name"].nunique()),
         chichi_eq=neq(cc), chichi_rec=int(cc.sum()), chichi_pct_all=100 * cc.mean(), chichi_pct_tr=100 * cc[trm].mean(),
         mw7_rec=int((mw >= 7).sum()), mw7_eq=neq(mw >= 7), mw7_eq_tr=neq((mw >= 7) & trm),
         r10_rec=int((rr < 10).sum()), r10_eq=neq(rr < 10), r10_chichi=int(((rr < 10) & cc & (mw >= 7)).sum()),
         vs180_rec=int((vs < 180).sum()), vs180_st=int(df.loc[vs < 180, "Station Name"].nunique()),
         vs760_rec=int((vs >= 760).sum()), vs760_st=int(df.loc[vs >= 760, "Station Name"].nunique()),
         z1_rec=int((zt < 1).sum()), z1_eq=neq(zt < 1),
         mw_max=float(mw.max()), te_rmax=float(rr[~trm].max()), tr_rmax=float(rr[trm].max()))
N["dup_names"] = int(df.groupby("EQID")["Earthquake Name"].nunique().gt(1).sum())

# ---------------- performance of the final model
pv = pd.read_csv(R / "per_variable_metrics.csv").set_index("var")
N["pv"] = pv.drop(columns="label").round(4).to_dict(orient="index")
N["tab3"] = {s: {m: float(pv[f"{s}_{m}"].mean()) for m in ["R2", "r", "MAE"]} | {"RMSE": float(np.sqrt((pv[f"{s}_RMSE"] ** 2).mean()))}
             for s in ["train", "test"]}   # RMSE over all responses = sqrt(mean MSE), as in the original Table 2
at = np.load(R / "analysis_tables.npz")
N["var_ratio_mean"], N["mse_ratio_mean"] = float(at["var_ratio"].mean()), float(at["mse_ratio"].mean())
for T in [4, 10]:
    N[f"luf_pct_{T}"] = float(100 * np.mean(at["luf"] <= 1.0 / T))
for k in ["between-event", "between-site", "within-event", "total"]:
    e = at[f"eig_{k}"]
    N[f"cond_{k}"], N[f"mineig_{k}"] = float(e[0] / e[-1]), float(e[-1])
    N[f"npc90_{k}"] = int(np.searchsorted(np.cumsum(e) / e.sum(), 0.90) + 1)
N["sa15_cond"], N["sa15_max_adj_rho"] = float(at["sa15_cond"]), float(at["sa15_max_adj_rho"])
N["sa15_mineig"] = float(at["sa15_mineig"])
N["tau_seed_cv"] = float((at["tau_seeds"].std(0) / at["tau_seeds"].mean(0)).mean())
M = S.Model()
cor = M.S_ln / np.sqrt(np.outer(np.diag(M.S_ln), np.diag(M.S_ln)))
N["rho_E_SA1"] = float(cor[S.YV.index("M_q_energy"), S.YV.index("M_Sa_1")])
ims = [i for i, v in enumerate(S.YV) if v.startswith("M_Sa") or v == "M_PGV"]
N["tau_IM_final"] = float((np.sqrt(np.diag(M.G[0])) * M.sy.scale_)[ims].mean())
te = df[~trm]; mu_te = M.mu_ln(te[S.stp.xvars])   # calibration slopes of D, C, S on the test set (Figure S1)
N["calib_slope"] = {v: float(np.polyfit(mu_te[:, S.YV.index(v)], np.log(te[v].to_numpy(float)), 1)[0])
                    for v in ["M_q_duration", "M_q_centroid", "M_q_spread"]}
sc = np.load(R / "scenario.npz")                  # unconditional samples of the sample scenario
N["frac_EI_gt_EM"] = float(np.mean(sc["unc_samples"][:, S.YV.index("I_q_energy")] > sc["unc_samples"][:, S.YV.index("M_q_energy")]))
fl_ge_fu = lambda a: float(max(np.mean(a[:, S.YV.index(f"{c}_wl_value")] >= a[:, S.YV.index(f"{c}_wu_value")]) for c in S.COMPS))
# f_L >= f_U in sampled vectors: scenario samples and the 50 samples per test record of sim_heldout.py
N["fL_ge_fU_scen"] = fl_ge_fu(np.concatenate([sc["unc_samples"], sc["cms_samples"], sc["uhs_samples"]]))
N["fL_ge_fU_test"] = fl_ge_fu(np.concatenate([M.sample_ln(m, 50, np.random.default_rng(1000 + i)) for i, m in enumerate(mu_te)]))   # same samples as sim_heldout.py

# ---------------- other analyses
N["extra"] = json.load(open(R / "analysis_extra.json"))
N["scen"] = json.load(open(R / "scenario_stats.json"))
rt = pd.read_csv(R / "residual_tests_all69.csv")
N["resid_bh"] = {t: {c: int((g[c + "_BH"] < 0.05).sum()) for c in ["p_lin", "p_nl", "p_BP"]} for t, g in rt.groupby("test")}
N["resid6"] = pd.read_csv(R / "residual_tests.csv").to_dict(orient="records")
fs = sorted(glob.glob(str(R / "fidelity/chunk_*.npz")))
sa = np.concatenate([np.load(f)["sa"] for f in fs]); rec = np.concatenate([np.load(f)["rec"] for f in fs])
ids = np.concatenate([np.load(f)["ids"] for f in fs]); Rf = rr.to_numpy()[ids]
r = np.log(rec) - np.log(np.median(sa, 2)); wn = np.log(sa).std(2)
N["fid_bias"] = {c: r[:, k].mean(0).tolist() for k, c in enumerate(S.COMPS)}
N["fid_std"] = {c: r[:, k].std(0).tolist() for k, c in enumerate(S.COMPS)}
N["fid_wn"] = {c: wn[:, k].mean(0).tolist() for k, c in enumerate(S.COMPS)}
N["fid_near_SA4"], N["fid_far_SA1"], N["fid_far_SA4"] = (float(r[Rf < 20, 0, 15].mean()), float(r[Rf > 50, 0, 11].mean()),
                                                          float(r[Rf > 50, 0, 15].mean()))
gb = pd.read_csv(R / "gmm_benchmark.csv")
N["bench"] = {m: g.set_index("T")[["bias_test", "rmse_test"]].round(3).to_dict(orient="index") for m, g in gb.groupby("model")}
N["fe_cv"] = json.load(open(R / "fe_cv.json"))
N["sign"] = {}
for f in glob.glob(str(R / "sign_analysis_*.json")):
    N["sign"].update(json.load(open(f)))
if (R / "pending.json").exists():
    N.update(json.load(open(R / "pending.json")))


# ---------------- model variants (single fits, same settings) and cross-validation
def summ(tag):
    f = joblib.load(R / f"fit_{tag}.joblib")
    tr = C.metrics_table(f["ytr"], f["ptr"], f["yvars"]); te = C.metrics_table(f["yte"], f["pte"], f["yvars"])
    tau = np.sqrt(np.diag(f["G"][0])) * f["scale"]
    ims = [i for i, v in enumerate(f["yvars"]) if v.startswith("M_Sa") or v == "M_PGV"]
    par = [v for v in f["yvars"] if v[2:] in C.PARAM_KEYS]
    return dict(train_R2=float(tr.R2.mean()), test_R2=float(te.R2.mean()), train_RMSE=float(np.sqrt((tr.RMSE ** 2).mean())),
                test_RMSE=float(np.sqrt((te.RMSE ** 2).mean())), tau_IM=float(tau[ims].mean()), ll=float(f["ll"][-1]),
                test_R2_params=float(te.R2[par].mean()), test_R2_var=te.R2.to_dict())


N["variants"] = {t: summ(t) for t in ["pinam_full_orig_s1", "free_full_orig_s1", "free_nopen_full_orig_s1", "mlp_full_orig_s1",
                                       "pinam_full_orig_vs30int_s1", "pinam_params_orig_s1", "pinam_params_rep_orig_s1"]}
N["cv"] = {}
for arch, sfx in [("pinam", ""), ("free", ""), ("pinam_vs30int", "_vs30int")]:
    rows = []
    for k in range(5):
        f = joblib.load(R / f"fit_{arch.split('_')[0]}_full_cv{k}{sfx}_s1.joblib"); te = C.metrics_table(f["yte"], f["pte"], f["yvars"])
        tedf = df.iloc[f["test_index"]]
        rows.append(dict(fold=k, R2=float(te.R2.mean()), RMSE=float(np.sqrt((te.RMSE ** 2).mean())), n_te=int(len(f["yte"])),
                         n_eq=int(tedf["EQID"].nunique()), chichi=bool(tedf["Earthquake Name"].str.contains("Chi-Chi").all())))
    a, b = np.array([x["R2"] for x in rows]), np.array([x["RMSE"] for x in rows])
    N["cv"][arch] = dict(folds=rows, R2=a.mean(), R2sd=a.std(ddof=1), R2min=a.min(), R2max=a.max(),
                         RMSE=b.mean(), RMSEsd=b.std(ddof=1), RMSEmin=b.min(), RMSEmax=b.max())
fp, ff = N["cv"]["pinam"]["folds"], N["cv"]["free"]["folds"]
N["cv"]["pinam_better_all_folds"] = all(p["RMSE"] < q["RMSE"] and p["R2"] > q["R2"] for p, q in zip(fp, ff))

# test metrics of the five members of the final ensemble (variability due to the random initialization)
ens = joblib.load(R / "final" / "ensemble.joblib")
dte = df[~trm]; Xte, yte = M.pre.transform(dte[S.stp.xvars]), np.log(dte[S.YV].to_numpy(float))
N["seed_test"] = {"R2": [], "RMSE": []}
for mm in ens.models:
    p = mm.predict(Xte); p = p.value if hasattr(p, "value") else p
    t = C.metrics_table(yte, M.sy.inverse_transform(p), S.YV)
    N["seed_test"]["R2"].append(float(t.R2.mean())); N["seed_test"]["RMSE"].append(float(np.sqrt((t.RMSE ** 2).mean())))

json.dump(N, open(R / "numbers.json", "w"), indent=1, default=float)
print({k: v for k, v in N.items() if not isinstance(v, (dict, list))})
