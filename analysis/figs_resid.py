"""Revised residual analysis (R3-C10, R4-C14): binned statistics, LOWESS smoother with bootstrap band, tests for
linear AND nonlinear (spline) trends, Breusch-Pagan heteroscedasticity tests, residual distributions (QQ),
event-specific terms. Uses R1_results/residuals.npz (posterior decomposition with the final ensemble)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from patsy import dmatrix
import R1_sim as S
import R1_common as C
from Style import rc_config, cm, FW, save, panel
OUTF = C.RES / "figs"
d = np.load(C.RES / "residuals.npz", allow_pickle=True)
sc = d["scale"]
df = C.load_full_data().reset_index(drop=True)
trm = C.original_split(df)
W = d["within"]                                   # (n, q) ln units
EV = d["ev_eff"][..., 0] * sc; ST = d["st_eff"][..., 0] * sc
evl, stl = d["ev_levels"].astype(str), d["st_levels"].astype(str)
evinfo = df.groupby("EQID").agg(Mw=("Earthquake Magnitude", "first"), Ztor=("Depth to Top Of Fault Rupture Model", "first"),
                                N=("EQID", "size")).loc[evl]
evtest = ~evinfo.index.isin(df.loc[trm, "EQID"])
stinfo = df.groupby("Station Name").agg(Vs30=("Vs30 (m/s) selected for analysis", "first"), N=("Station Name", "size")).loc[stl]
VARS = ["M_q_spread", "M_q_energy", "M_wl_value", "M_wu_value", "M_Sa_0", "M_Sa_4"]
rows = []


def tests(x, e, df_spline=4):
    X1 = sm.add_constant(x); lin = sm.OLS(e, X1).fit()
    B = np.asarray(dmatrix(f"cr(x, df={df_spline})", {"x": x}, return_type="matrix"))
    spl = sm.OLS(e, B).fit(); null = sm.OLS(e, np.ones((len(e), 1))).fit()
    F = ((null.ssr - spl.ssr) / (B.shape[1] - 1)) / (spl.ssr / (len(e) - B.shape[1]))
    p_spl = stats.f.sf(F, B.shape[1] - 1, len(e) - B.shape[1])
    p_bp = het_breuschpagan(e - e.mean(), B)[1]
    return lin.pvalues[1], p_spl, p_bp


def resid_panel(ax, x, e, xlab, logx, name, color, mark_test=None, nb=8):
    xs = np.log(x) if logx else x
    if mark_test is None:
        ax.scatter(x, e, s=3, color=color, alpha=0.35, lw=0)
    else:
        ax.scatter(x[~mark_test], e[~mark_test], s=10, color=color, alpha=0.8, lw=0.3, edgecolor="k", label="Training earthquakes")
        ax.scatter(x[mark_test], e[mark_test], s=12, marker="s", facecolor="white", edgecolor=color, lw=0.8, label="Test earthquakes")
    edges = np.quantile(xs, np.linspace(0, 1, nb + 1))
    cen, mn, sd_ = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (xs >= a) & (xs <= b)
        cen.append(np.mean(xs[m])); mn.append(e[m].mean()); sd_.append(e[m].std())
    cen = np.exp(cen) if logx else np.array(cen)
    ax.errorbar(cen, mn, yerr=sd_, fmt="o", color="k", ms=3, capsize=1.5, elinewidth=0.7, zorder=4)
    lo = lowess(e, xs, frac=0.5 if mark_test is not None else 0.3, return_sorted=True)
    rng = np.random.default_rng(1); B = []
    grid = np.linspace(xs.min(), xs.max(), 60)
    for _ in range(200):
        ii = rng.integers(0, len(e), len(e))
        l2 = lowess(e[ii], xs[ii], frac=0.5 if mark_test is not None else 0.3, return_sorted=True)
        B.append(np.interp(grid, l2[:, 0], l2[:, 1]))
    B = np.array(B)
    gx = np.exp(grid) if logx else grid
    ax.fill_between(gx, np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0), color="tab:red", alpha=0.2, lw=0, zorder=2)
    ax.plot(np.exp(lo[:, 0]) if logx else lo[:, 0], lo[:, 1], color="tab:red", lw=1.2, zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    pl, ps_, pb = tests(xs, e)
    rows.append(dict(residual=name, var=v, predictor=xlab, p_linear=pl, p_spline=ps_, p_BP=pb, n=len(e)))
    ax.text(0.98, 0.03, f"$p_{{lin}}$ = {pl:.2f}, $p_{{nl}}$ = {ps_:.2f}, $p_{{BP}}$ = {pb:.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlab); ax.spines[["top", "right"]].set_visible(False); ax.grid(lw=0.2)


figs = [("within-event residual", lambda j: W[:, j], df["ClstD (km)"].to_numpy(float), r"$R_{rup}$ (km)", True, "tab:blue", None, "Figure_13"),
        ("between-site residual", lambda j: ST[:, j], stinfo["Vs30"].to_numpy(float), r"$V_{S30}$ (m/s)", True, "tab:green", None, "Figure_14"),
        ("between-event residual", lambda j: EV[:, j], evinfo["Mw"].to_numpy(float), r"$M_w$", False, "tab:purple", evtest, "Figure_15"),
        ("between-event residual", lambda j: EV[:, j], evinfo["Ztor"].to_numpy(float), r"$Z_{tor}$ (km)", False, "tab:purple", evtest, "Figure_16")]
for name, getter, x, xlab, logx, col, mt, fn in figs:
    with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 8.5 * cm)}):
        fig, axes = plt.subplots(2, 3, sharex=True)
        for k, (ax, v) in enumerate(zip(axes.ravel(), VARS)):
            j = S.YV.index(v)
            resid_panel(ax, x, getter(j), xlab, logx, name, col, mt)
            ax.set_title(S.stp.ylabels[j])
            panel(ax, "abcdef"[k])
            ax.tick_params(labelbottom=True)
            if fn == "Figure_14":                   # plain V_S30 ticks (no overlapping minor labels)
                ax.set_xticks([200, 300, 500, 800], ["200", "300", "500", "800"])
                ax.xaxis.set_minor_formatter(plt.NullFormatter())
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        h = [Line2D([0], [0], marker="o", color="k", ls="none", ms=3, label="Binned mean ± 1 standard deviation"),
             Line2D([0], [0], color="tab:red", lw=1.2, label="LOWESS smoother"), Patch(color="tab:red", alpha=0.2, label="95% bootstrap band")]
        if mt is not None:
            h += [Line2D([0], [0], marker="o", color=col, ls="none", mec="k", label="Training earthquakes"),
                  Line2D([0], [0], marker="s", mfc="white", mec=col, ls="none", label="Test earthquakes")]
        fig.supylabel(name.capitalize() + " (ln units)", fontsize=8)
        fig.legend(handles=h, loc="outside upper center", ncol=3)
        save(fig, fn)
        print(fn)
pd.DataFrame(rows).to_csv(C.RES / "residual_tests.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())

# ---------- Supplementary: QQ plots + heteroscedasticity vs predicted median + all-variable test summary
M = S.Model(); mu = M.mu_ln(df[S.stp.xvars])
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 14 * cm)}):
    fig, axes = plt.subplots(4, 6)
    for k, v in enumerate(VARS):
        j = S.YV.index(v)
        for r, (e, nm) in enumerate([(W[:, j], "within-event"), (ST[:, j], "between-site"), (EV[:, j], "between-event")]):
            ax = axes[r, k]
            (osm, osr), (sl, ic, rr) = stats.probplot(e / e.std(), dist="norm")
            ax.plot(osm, osr, ".", ms=2, color="tab:blue"); ax.plot([-3.5, 3.5], [-3.5, 3.5], "k--", lw=0.7)
            sk, ku = stats.skew(e), stats.kurtosis(e)
            ax.text(0.03, 0.97, f"{nm}\nskew = {sk:.2f}\nkurt = {ku:.2f}".replace("-", "\u2212").replace("within\u2212", "within-").replace("between\u2212", "between-"), transform=ax.transAxes, va="top", fontsize=5.5)
            ax.set_xlim(-3.8, 3.8); ax.set_ylim(-4.5, 4.5); ax.set_xticks([-2, 0, 2])
            if r == 0: ax.set_title(S.stp.ylabels[j], fontsize=7)
            if k == 0: ax.set_ylabel("Sample quantile")
        ax = axes[3, k]
        ax.scatter(mu[:, j], W[:, j], s=2, alpha=0.3, lw=0)
        l = lowess(np.abs(W[:, j]), mu[:, j], frac=0.3)
        ax.plot(l[:, 0], l[:, 1] * np.sqrt(np.pi / 2), color="tab:red", lw=1, label="LOWESS of |res|·√(π/2)")
        ax.set_xlabel("Median (ln)", fontsize=6.5)
        if k == 0: ax.set_ylabel("Within-event residual")
        for a in axes[:, k]: a.tick_params(labelsize=6)
    for a in axes[2, :]: a.set_xlabel("Normal quantile", fontsize=6.5)
    save(fig, "Figure_S04")

# all 69 variables: fraction of significant tests (Benjamini-Hochberg)
from statsmodels.stats.multitest import multipletests
allrows = []
for name, getter, x, logx in [("within/Rrup", lambda j: W[:, j], df["ClstD (km)"].to_numpy(float), True),
                              ("within/Mw", lambda j: W[:, j], df["Earthquake Magnitude"].to_numpy(float), False),
                              ("site/Vs30", lambda j: ST[:, j], stinfo["Vs30"].to_numpy(float), True),
                              ("event/Mw", lambda j: EV[:, j], evinfo["Mw"].to_numpy(float), False),
                              ("event/Ztor", lambda j: EV[:, j], evinfo["Ztor"].to_numpy(float), False)]:
    for j, v in enumerate(S.YV):
        xs = np.log(x) if logx else x
        pl, pn, pb = tests(xs, getter(j))
        allrows.append(dict(test=name, var=v, p_lin=pl, p_nl=pn, p_BP=pb))
A = pd.DataFrame(allrows)
for c in ["p_lin", "p_nl", "p_BP"]:
    A[c + "_BH"] = A.groupby("test")[c].transform(lambda p: multipletests(p, method="fdr_bh")[1])
A.to_csv(C.RES / "residual_tests_all69.csv", index=False)
print(A.groupby("test")[["p_lin_BH", "p_nl_BH", "p_BP_BH"]].apply(lambda g: (g < 0.05).sum()))
