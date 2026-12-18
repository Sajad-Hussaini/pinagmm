"""Benchmark against established GMMs on the reserved test set (R1-C5, R4-C10).
Horizontal: recorded RotD50 vs (a) PINAGMM-implied RotD50 and (b) BSSA14.
PINAGMM predicts principal-axis components; RotD50 is obtained as sqrt(SA_M*SA_I)*exp(c(T)), with c(T) the mean
ln-ratio RotD50/sqrt(SA_M*SA_I) of the TRAINING records (a purely empirical, orientation-independent conversion).
Vertical: recorded V vs PINAGMM V and BC16."""
import numpy as np, pandas as pd
import R1_sim as S
import R1_common as C
from openquake.hazardlib import imt
from openquake.hazardlib.gsim import get_available_gsims
from openquake.hazardlib.contexts import RuptureContext

df = C.load_full_data().reset_index(drop=True)
trm = C.original_split(df)
P = S.PERIODS
rot_cols = ["PGA (g)"] + [f"T{p:.3f}S" for p in P]
rot = np.log(df[rot_cols].to_numpy(float))
sam = np.log(df[["M_Sa_0"] + [f"M_Sa_{p:g}" for p in P]].to_numpy(float))
sai = np.log(df[["I_Sa_0"] + [f"I_Sa_{p:g}" for p in P]].to_numpy(float))
sav = np.log(df[["V_Sa_0"] + [f"V_Sa_{p:g}" for p in P]].to_numpy(float))
gm = 0.5 * (sam + sai)
cT = (rot - gm)[trm].mean(0); sT = (rot - gm)[trm].std(0)
M = S.Model()
mu = M.mu_ln(df[S.stp.xvars])
pm = np.stack([mu[:, S.YV.index(k)] for k in ["M_Sa_0"] + [f"M_Sa_{p:g}" for p in P]], 1)
pi = np.stack([mu[:, S.YV.index(k)] for k in ["I_Sa_0"] + [f"I_Sa_{p:g}" for p in P]], 1)
pv = np.stack([mu[:, S.YV.index(k)] for k in ["V_Sa_0"] + [f"V_Sa_{p:g}" for p in P]], 1)
p_rot = 0.5 * (pm + pi) + cT


def oq(name):
    g = get_available_gsims()[name]()
    ctx = RuptureContext()
    f = lambda c, d: np.where(df[c].to_numpy(float) > -900, df[c].to_numpy(float), d)
    ctx.mag = df["Earthquake Magnitude"].to_numpy(float)
    ctx.rake = f("Rake Angle (deg)", 0.0)
    ctx.rjb = df["Joyner-Boore Dist. (km)"].to_numpy(float)
    ctx.rrup = df["ClstD (km)"].to_numpy(float)
    ctx.vs30 = df["Vs30 (m/s) selected for analysis"].to_numpy(float)
    ctx.vs30measured = np.ones(len(df), bool)
    ctx.ztor = df["Depth to Top Of Fault Rupture Model"].to_numpy(float)
    ctx.dip = f("Dip (deg)", 90.0)
    ctx.width = f("Fault Rupture Width (km)", 10.0)
    ctx.hypo_depth = f("Hypocenter Depth (km)", 10.0)
    ctx.rx = f("Rx", 0.0)
    ctx.ry0 = np.zeros(len(df))
    ctx.z1pt0 = np.full(len(df), np.nan)
    ctx.z2pt5 = np.full(len(df), np.nan)
    ctx.sids = np.arange(len(df))
    imts = [imt.PGA()] + [imt.SA(period=p) for p in P]
    mean, sig, tau, phi = [np.zeros((len(imts), len(df))) for _ in range(4)]
    g.compute(ctx, imts, mean, sig, tau, phi)
    return mean.T, sig.T


b14, s14 = oq("BooreEtAl2014")
bc16, s16 = oq("BozorgniaCampbell2016")
rows = []
labels = ["PGA"] + [f"{p:g}" for p in P]
te = ~trm
ev = df["EQID"].to_numpy()
for name, obs, pred in [("RotD50: PINAGMM", rot, p_rot), ("RotD50: BSSA14", rot, b14),
                        ("V: PINAGMM", sav, pv), ("V: BC16", sav, bc16)]:
    e = obs - pred
    for k, lab in enumerate(labels):
        rows.append(dict(model=name, T=lab, bias_test=e[te, k].mean(), rmse_test=np.sqrt((e[te, k] ** 2).mean()),
                         bias_train=e[trm, k].mean(), rmse_train=np.sqrt((e[trm, k] ** 2).mean())))
out = pd.DataFrame(rows)
out.to_csv(C.RES / "gmm_benchmark.csv", index=False)
np.savez(C.RES / "gmm_benchmark.npz", cT=cT, sT=sT, rot=rot, p_rot=p_rot, b14=b14, s14=s14, sav=sav, pv=pv, bc16=bc16,
         s16=s16, test=te, ev=ev)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("ratio c(T)", np.round(cT, 3)); print("ratio sd", np.round(sT, 3))
print(out.pivot(index="model", columns="T", values="rmse_test")[labels].round(2))
print(out.pivot(index="model", columns="T", values="bias_test")[labels].round(2))
# event-clustered test summary
for name, obs, pred in [("PINAGMM", rot, p_rot), ("BSSA14", rot, b14)]:
    e = pd.DataFrame(obs - pred)[te]; e["ev"] = ev[te]
    print(name, "between-event spread of mean test residual (avg over T):", e.groupby("ev").mean().std().mean().round(3))
