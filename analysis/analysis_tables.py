"""Tables and diagnostics for Revision 1 (final 5-seed ensemble model)."""
import numpy as np, pandas as pd, joblib
from scipy import stats
import R1_sim as S
import R1_common as C
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

df = C.load_full_data().reset_index(drop=True)
trm = C.original_split(df)
M = S.Model()
YV = S.YV
ylab = S.stp.ylabels
y = np.log(df[YV].to_numpy(float))
mu = M.mu_ln(df[S.stp.xvars])
ev = df["EQID"].to_numpy()
out = {}

# ------------------------------------------------------------------ 1) per-variable metrics with event bootstrap CIs
def metr(a, b):
    e = a - b
    r2 = 1 - (e ** 2).sum(0) / ((a - a.mean(0)) ** 2).sum(0)
    r = np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(a.shape[1])])
    return np.stack([r2, r, np.abs(e).mean(0), np.sqrt((e ** 2).mean(0)), e.mean(0)])   # (5, q)

rng = np.random.default_rng(0)
res = {}
for split, m in [("train", trm), ("test", ~trm)]:
    a, b, g = y[m], mu[m], ev[m]
    point = metr(a, b)
    evs = np.unique(g); idx = {e: np.where(g == e)[0] for e in evs}
    boot = []
    for _ in range(1000):
        pick = rng.choice(evs, len(evs), replace=True)
        ii = np.concatenate([idx[e] for e in pick])
        boot.append(metr(a[ii], b[ii]))
    boot = np.array(boot)
    res[split] = (point, np.percentile(boot, 5, 0), np.percentile(boot, 95, 0))
names = ["R2", "r", "MAE", "RMSE", "bias"]
rows = []
for i, v in enumerate(YV):
    row = {"var": v, "label": ylab[i]}
    for split in ["train", "test"]:
        p, lo, hi = res[split]
        for k, n in enumerate(names):
            row[f"{split}_{n}"] = p[k, i]; row[f"{split}_{n}_lo"] = lo[k, i]; row[f"{split}_{n}_hi"] = hi[k, i]
    rows.append(row)
pv = pd.DataFrame(rows)
pv.to_csv(C.RES / "per_variable_metrics.csv", index=False)
sel = ["M_q_energy", "M_wu_value", "M_wl_value", "M_q_duration", "M_q_centroid", "M_q_spread", "M_PGV", "M_Sa_0",
       "M_Sa_0.1", "M_Sa_0.3", "M_Sa_1", "M_Sa_3"]
print(pv.set_index("var").loc[sel, ["test_R2", "test_R2_lo", "test_R2_hi", "test_RMSE", "test_RMSE_lo", "test_RMSE_hi", "test_bias", "train_R2", "train_RMSE"]].round(2))
print("average over 69: test R2 %.3f train R2 %.3f" % (pv.test_R2.mean(), pv.train_R2.mean()))

# variance ratio explanation of train/test R2
vr = y[~trm].var(0) / y[trm].var(0)
mse_r = ((y - mu) ** 2)[~trm].mean(0) / ((y - mu) ** 2)[trm].mean(0)
print("test/train total variance ratio: mean %.2f median %.2f; test/train MSE ratio: mean %.2f" % (vr.mean(), np.median(vr), mse_r.mean()))
out["var_ratio"] = vr; out["mse_ratio"] = mse_r

# ------------------------------------------------------------------ 2) event table
evt = df.groupby("EQID").agg(Name=("Earthquake Name", lambda s: s.value_counts().index[0]),
                             Year=("YEAR", "first"), Mw=("Earthquake Magnitude", "first"),
                                        Mech=("Mechanism Based on Rake Angle", "first"),
                                        Ztor=("Depth to Top Of Fault Rupture Model", "first"), N=("EQID", "size"),
                                        Rmin=("ClstD (km)", "min"), Rmax=("ClstD (km)", "max"),
                                        Vs30min=("Vs30 (m/s) selected for analysis", "min"),
                                        Vs30max=("Vs30 (m/s) selected for analysis", "max"))
evt["Set"] = np.where(evt.index.isin(df.loc[trm, "EQID"]), "Train", "Test")
mech = {"0": "SS", "1": "N", "2": "R", "3": "RO", "4": "NO"}
evt["Mech"] = evt["Mech"].map(mech)
evt = evt.sort_values(["Mw", "Year"])
evt.to_csv(C.RES / "event_table.csv")
chichi = evt.Name.str.contains("Chi-Chi").to_numpy()
print("Chi-Chi sequence events:", chichi.sum(), "records:", evt.N[chichi].sum(), "of", len(df),
      "(train recs from Chi-Chi: %d of %d)" % (df.loc[trm, "Earthquake Name"].str.contains("Chi-Chi").sum(), trm.sum()))

# ------------------------------------------------------------------ 3) data support
mw, R, z, vs = (df[c].to_numpy(float) for c in ["Earthquake Magnitude", "ClstD (km)", "Depth to Top Of Fault Rupture Model", "Vs30 (m/s) selected for analysis"])
mb = [4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.7]; rb = [0, 10, 20, 50, 100, 200, 300]
tab = pd.DataFrame(index=[f"{a}-{b}" for a, b in zip(mb[:-1], mb[1:])], columns=[f"{a}-{b}" for a, b in zip(rb[:-1], rb[1:])])
tabe = tab.copy()
for i in range(len(mb) - 1):
    for j in range(len(rb) - 1):
        m = (mw >= mb[i]) & (mw < mb[i + 1]) & (R >= rb[j]) & (R < rb[j + 1])
        tab.iloc[i, j] = m.sum(); tabe.iloc[i, j] = len(np.unique(ev[m]))
support = tab.astype(str) + " (" + tabe.astype(str) + ")"
print("records (events) per Mw x Rrup bin\n", support)
support.to_csv(C.RES / "data_support_Mw_R.csv")
for name, v, bins in [("Ztor", z, [0, 1, 5, 10, 15.1]), ("Vs30", vs, [100, 180, 360, 760, 850])]:
    for a, b in zip(bins[:-1], bins[1:]):
        m = (v >= a) & (v < b)
        print(name, a, b, m.sum(), "records", len(np.unique(ev[m])), "events", len(np.unique(df["Station Name"][m])), "stations")
print("Rrup<10 km & Mw>=7:", ((R < 10) & (mw >= 7)).sum(), "records from", np.unique(ev[(R < 10) & (mw >= 7)]))
print("Rrup<10 km:", (R < 10).sum(), "records;", "events:", len(np.unique(ev[R < 10])))

# lowest usable frequency
luf = df["Lowest Usable Freq - Ave. Component (Hz)"].to_numpy(float)
luf = luf[luf > 0]
for T in [3.0, 4.0, 5.0, 8.0, 10.0]:
    print("records with LUF <= 1/T (T=%.0f s): %.1f%%" % (T, 100 * np.mean(luf <= 1.0 / T)))
print("LUF median %.3f Hz, 90th pct %.3f Hz" % (np.median(luf), np.percentile(luf, 90)))
out["luf"] = luf

# ------------------------------------------------------------------ 4) covariance diagnostics
sc = M.sy.scale_
def to_ln(Sg):
    return Sg * np.outer(sc, sc)
mats = {"between-event": to_ln(M.G[0]), "between-site": to_ln(M.G[1]), "within-event": to_ln(M.R), "total": M.S_ln}
for k, Sg in mats.items():
    ev_ = np.linalg.eigvalsh(Sg)[::-1]
    cr = Sg / np.sqrt(np.outer(np.diag(Sg), np.diag(Sg)))
    evc = np.linalg.eigvalsh(cr)[::-1]
    k90 = np.searchsorted(np.cumsum(evc) / evc.sum(), 0.90) + 1
    print(f"{k:14s} cond(cov) {ev_[0]/ev_[-1]:9.2e} cond(corr) {evc[0]/evc[-1]:9.2e} min eig corr {evc[-1]:.2e}  #PC for 90%: {k90}")
    out[f"eig_{k}"] = evc
iSA = [YV.index(f"M_Sa_{p:g}") for p in S.PERIODS]
SS = M.S_ln[np.ix_(iSA, iSA)]
cr = SS / np.sqrt(np.outer(np.diag(SS), np.diag(SS)))
e = np.linalg.eigvalsh(cr)
print("Sigma_IM,IM (15 SA_M) cond(corr) %.2e, smallest eig %.2e, max adjacent rho %.3f" % (e[-1] / e[0], e[0], max(cr[i, i + 1] for i in range(14))))
out["sa15_cond"], out["sa15_mineig"], out["sa15_max_adj_rho"] = e[-1] / e[0], e[0], max(cr[i, i + 1] for i in range(14))
# seed (epistemic) variability of std devs and correlations
ens = M.model
Gs = np.stack([m.G[0] for m in ens.models]); Ss = np.stack([m.G[1] for m in ens.models]); Rs = np.stack([m.R for m in ens.models])
tau_s = np.sqrt(np.einsum("kii->ki", Gs)) * sc
print("between-event sd across 5 seeds: mean CV %.3f" % (tau_s.std(0) / tau_s.mean(0)).mean())
out["tau_seeds"] = tau_s
np.savez(C.RES / "analysis_tables.npz", **out)
