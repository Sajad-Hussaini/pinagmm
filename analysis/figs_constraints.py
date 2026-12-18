"""New Figure 11 (median scaling of constrained NAM, unconstrained NAM and MLP, all refitted in MMER),
Figure S8 (partial derivatives of constrained vs unconstrained NAM at all records) and
Figure S9 (nonlinear-site check). Usage: python figs_constraints.py"""
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import R1_sim as S
import R1_common as C
from Style import rc_config, cm, FW, save, panel

RES = C.RES; OUTF = RES / "figs"
df = C.load_full_data().reset_index(drop=True)
M0 = S.Model()
VAR = {"pinam_full_orig_s1": ("Constrained NAM", "tab:blue", "-"),
       "free_full_orig_s1": ("Unconstrained NAM", "tab:orange", "-"),
       "free_nopen_full_orig_s1": ("Unconstrained NAM, no L2 on $M_w$, $R_{rup}$ subnetworks", "tab:orange", ":"),
       "mlp_full_orig_s1": ("Fully connected MLP", "tab:green", "--")}
MODELS = {}
for tag in VAR:
    p = RES / f"model_{tag}.joblib"
    if p.exists():
        MODELS[tag] = joblib.load(p)


def pred_ln(tag, d):
    m = MODELS[tag]; out = m["model"].predict(m["pre"].transform(d[S.stp.xvars])); out = getattr(out, "value", out)
    return pd.DataFrame(m["sy"].inverse_transform(np.atleast_2d(out)), columns=m["yvars"])


def scen(mw, rrup, ztor=1.0, vs30=760.0):
    n = max(np.size(mw), np.size(rrup)); b = lambda v: np.broadcast_to(np.asarray(v, float), (n,))
    return M0.scen_df(b(mw), b(ztor), b(rrup), b(vs30), np.repeat("0", n))


mw_r = np.linspace(4.5, 8.0, 100); rr_r = np.logspace(0, np.log10(300), 100)
VARS = ["M_q_spread", "M_q_energy", "M_wu_value", "M_Sa_1"]
UN = {"M_q_spread": "(s)", "M_q_energy": r"($g^2\cdot s$)", "M_wu_value": "(Hz)", "M_Sa_1": "(g)"}
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 8.8 * cm)}):
    fig, axes = plt.subplots(2, 4)
    for c, v in enumerate(VARS):
        lab = S.stp.ylabels[S.YV.index(v)]
        for r, (x, d, xl, xc) in enumerate([(mw_r, scen(mw_r, 20.0), r"$M_w$", "Earthquake Magnitude"),
                                           (rr_r, scen(6.5, rr_r), r"$R_{rup}$ (km)", "ClstD (km)")]):
            ax = axes[r, c]
            ax.scatter(df[xc], df[v], s=2, color="0.8", zorder=0, rasterized=True)
            for tag, (nm, col, ls) in VAR.items():
                if tag in MODELS:
                    ax.plot(x, np.exp(pred_ln(tag, d)[v]), color=col, ls=ls, lw=1.3, label=nm)
            ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel(f"{lab} {UN[v]}")
            if r == 1: ax.set_xscale("log"); ax.set_xlim(1, 320)
            else: ax.axvspan(df[xc].max(), 8.05, color="0.9", lw=0, zorder=0); ax.set_xlim(4.4, 8.05)
            ax.grid()
            panel(ax, "abcdefgh"[r * 4 + c], x=0.03, y=0.97)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", color="0.8", ms=3)); l.append("Recorded data (all records)")
    fig.legend(h, l, loc="outside upper center", ncol=3)
    save(fig, "Figure_11")

# ---------------------------------------------------------------- Figure S8: partial derivatives at all records
base = {t: pred_ln(t, df) for t in ["pinam_full_orig_s1", "free_nopen_full_orig_s1"] if t in MODELS}
d1 = df.copy(); d1["Earthquake Magnitude"] += 0.05
d2 = df.copy(); d2["ClstD (km)"] *= 1.05
dM = {t: (pred_ln(t, d1) - base[t]) / 0.05 for t in base}
dR = {t: (pred_ln(t, d2) - base[t]) / np.log(1.05) for t in base}
PAN = [("M_q_energy", "M", r"$\partial \ln E_M/\partial M_w$"), ("M_q_spread", "M", r"$\partial \ln S_M/\partial M_w$"),
       ("M_wl_value", "M", r"$\partial \ln f_{L,M}/\partial M_w$"), ("M_wu_value", "R", r"$\partial \ln f_{U,M}/\partial \ln R_{rup}$")]
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 4.8 * cm)}):
    fig, axes = plt.subplots(1, 4)
    for k, (v, w, yl) in enumerate(PAN):
        ax = axes[k]
        xs = df["Earthquake Magnitude"] if w == "M" else df["ClstD (km)"]
        for t, col in [("free_nopen_full_orig_s1", "tab:orange"), ("pinam_full_orig_s1", "tab:blue")]:
            if t in base:
                ax.scatter(xs, (dM if w == "M" else dR)[t][v], s=2, color=col, alpha=0.6, rasterized=True, label={"pinam_full_orig_s1": "Constrained NAM", "free_nopen_full_orig_s1": "Unconstrained NAM (no L2 on $M_w$, $R_{rup}$ subnetworks)"}[t])
        ax.axhline(0, color="k", lw=0.6)
        if w == "R": ax.set_xscale("log"); ax.set_xlabel(r"$R_{rup}$ (km)")
        else: ax.set_xlabel(r"$M_w$")
        ax.set_ylabel(yl); ax.spines[["top", "right"]].set_visible(False); ax.grid(lw=0.2)
        ax.text(0.03, 0.97, f"({'abcd'[k]})", transform=ax.transAxes, va="top", fontweight="bold", fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, markerscale=3)
    save(fig, "Figure_S08")

# ---------------------------------------------------------------- Figure S9: nonlinear site check
d = np.load(RES / "residuals.npz", allow_pickle=True); sc = d["scale"]
W = d["within"]; ST = d["st_eff"][..., 0] * sc; stl = d["st_levels"].astype(str)
sidx = {s: i for i, s in enumerate(stl)}
site_term = np.stack([ST[sidx[s]] for s in df["Station Name"]])
rock = df[S.stp.xvars].copy(); rock["Vs30 (m/s) selected for analysis"] = 760.0
pga_r = np.exp(M0.mu_ln(rock)[:, S.YV.index("M_Sa_0")])
v30 = df["Vs30 (m/s) selected for analysis"].to_numpy(float)
groups = [(v30 < 300, r"$V_{S30}$ < 300 m/s", "tab:red"), ((v30 >= 300) & (v30 < 500), r"300–500 m/s", "tab:orange"), (v30 >= 500, r"$V_{S30}$ ≥ 500 m/s", "tab:blue")]
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 4.8 * cm)}):
    fig, axes = plt.subplots(1, 4, sharey=True)
    for k, var in enumerate(["M_Sa_0", "M_Sa_0.2", "M_Sa_1", "M_PGV"]):
        j = S.YV.index(var); y = W[:, j] + site_term[:, j]; ax = axes[k]; slopes = []
        for msk, lab, col in groups:
            ax.scatter(pga_r[msk], y[msk], s=2, color=col, alpha=0.5, rasterized=True)
            fit = sm.OLS(y[msk], sm.add_constant(np.log(pga_r[msk]))).fit()
            xx = np.logspace(np.log10(pga_r[msk].min()), np.log10(pga_r[msk].max()), 20)
            ax.plot(xx, fit.params[0] + fit.params[1] * np.log(xx), color=col, lw=1.4, label=lab)
            slopes.append(f"{fit.params[1]:+.2f}".replace("-", "\u2212"))
        ax.set_xscale("log"); ax.set_xlabel(r"PGA$_r$ (g)"); ax.set_ylim(-2.6, 2.6)
        ax.set_title(S.stp.ylabels[j]); ax.axhline(0, color="k", lw=0.5); ax.grid()
        ax.text(0.97, 0.03, "slopes: " + ", ".join(slopes), transform=ax.transAxes, ha="right", fontsize=6)
        panel(ax, "abcd"[k], x=0.03, y=0.97)
    axes[0].set_ylabel("Residual (ln units)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    save(fig, "Figure_S09")
print("done", list(MODELS))
