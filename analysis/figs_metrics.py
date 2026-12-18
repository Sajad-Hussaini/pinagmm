"""Revised Figure 4 (per-variable metrics, training vs reserved test set, event-bootstrap 90% CIs) and
Supplementary Figure S1 (predicted vs observed D, C, S on the reserved test set with calibration diagnostics)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import R1_sim as S
import R1_common as C
from Style import rc_config, cm, FW, save, panel
OUTF = C.RES / "figs"; OUTF.mkdir(exist_ok=True)
pv = pd.read_csv(C.RES / "per_variable_metrics.csv").set_index("var")
df = C.load_full_data().reset_index(drop=True); trm = C.original_split(df)
n_tr, n_te = df.loc[trm, "EQID"].nunique(), df.loc[~trm, "EQID"].nunique()
order = ["M_q_energy", "M_wu_value", "M_wl_value", "M_q_duration", "M_q_centroid", "M_q_spread", "M_PGV", "M_Sa_0"] + \
        [f"M_Sa_{p:g}" for p in S.PERIODS]
labs = [S.stp.ylabels[S.YV.index(v)] for v in order]
x = np.arange(len(order))
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 9.5 * cm)}):
    fig, axes = plt.subplots(2, 1, sharex=True)
    specs = [(axes[0], [("R2", "tab:blue", "o", r"$R^2$"), ("r", "tab:orange", "s", r"$r$")], r"$R^2$, $r$ (–)", (-0.4, 1.05)),
             (axes[1], [("MAE", "tab:green", "D", "MAE"), ("RMSE", "tab:red", "^", "RMSE")], "MAE, RMSE (ln units)", (0, 1.3))]
    for ax, mets, ylab, ylim in specs:
        for k, (m, col, mk, lb) in enumerate(mets):
            off = (k - 0.5) * 0.3
            p = pv.loc[order, f"test_{m}"].to_numpy(); lo = pv.loc[order, f"test_{m}_lo"].to_numpy(); hi = pv.loc[order, f"test_{m}_hi"].to_numpy()
            ax.errorbar(x + off, p, yerr=[p - np.maximum(lo, ylim[0]), hi - p], fmt=mk, color=col, mec="k", mew=0.4, ms=4.5, elinewidth=0.8, capsize=1.5, zorder=3)
            for xi, l in zip(x + off, lo):
                if l < ylim[0]:
                    ax.annotate("", xy=(xi, ylim[0]), xytext=(xi, ylim[0] + 0.12), arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
            ax.plot(x + off, pv.loc[order, f"train_{m}"], mk, mfc="white", mec=col, mew=0.9, ms=4.5, zorder=4)
        ax.axvline(5.5, color="k", lw=0.7, ls="--", alpha=0.6)
        ax.set_ylim(*ylim); ax.set_ylabel(ylab)
        ax.grid(axis="y", lw=0.2); ax.spines[["top", "right"]].set_visible(False)
        ax.text(2.5, ylim[1], "Simulation parameters", ha="center", va="bottom", fontsize=7)
        ax.text(14, ylim[1], "Intensity measures", ha="center", va="bottom", fontsize=7)
    axes[0].text(0.005, 0.03, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(0.005, 0.90, "(b)", transform=axes[1].transAxes, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labs, rotation=90)
    h = [Line2D([0], [0], marker="o", color="tab:blue", ls="none", mec="k", label=r"$R^2$"),
         Line2D([0], [0], marker="s", color="tab:orange", ls="none", mec="k", label=r"$r$"),
         Line2D([0], [0], marker="D", color="tab:green", ls="none", mec="k", label="MAE"),
         Line2D([0], [0], marker="^", color="tab:red", ls="none", mec="k", label="RMSE"),
         Line2D([0], [0], marker="o", color="0.3", ls="none", mec="k", label=f"Reserved test set ({n_te} earthquakes) with 90% confidence interval"),
         Line2D([0], [0], marker="o", mfc="white", mec="0.3", ls="none", label=f"Training set ({n_tr} earthquakes)")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=7)
    save(fig, "Figure_04")

# ---------------- Figure S1: D, C, S test-set predicted vs observed with calibration line
M = S.Model(); te = df[~trm]
mu = M.mu_ln(te[S.stp.xvars])
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.6 * cm)}):
    fig, axes = plt.subplots(1, 3)
    for ax, v in zip(axes, ["M_q_duration", "M_q_centroid", "M_q_spread"]):
        j = S.YV.index(v); o = np.log(te[v].to_numpy(float)); p = mu[:, j]
        evs = te["EQID"].to_numpy()
        for e in np.unique(evs):
            m = evs == e
            ax.scatter(np.exp(p[m]), np.exp(o[m]), s=7, alpha=0.75, lw=0.2, edgecolor="k")
        lim = np.exp([min(o.min(), p.min()) - 0.2, max(o.max(), p.max()) + 0.2])
        ax.plot(lim, lim, "k--", lw=1)
        b1, b0 = np.polyfit(p, o, 1)
        xx = np.linspace(p.min(), p.max(), 10); ax.plot(np.exp(xx), np.exp(b0 + b1 * xx), color="tab:red", lw=1.2)
        r2 = 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_xlabel(f"Predicted {S.stp.ylabels[j]} (s)"); ax.set_ylabel(f"Observed {S.stp.ylabels[j]} (s)")
        ax.text(0.97, 0.03, f"$R^2$ = {r2:.2f}\nmean ln residual = {np.mean(o - p):.2f}\ncalibration slope = {b1:.2f}".replace("-", "\u2212"),
                transform=ax.transAxes, va="bottom", ha="right", fontsize=6.5, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        ax.spines[["top", "right"]].set_visible(False); ax.grid(lw=0.2, which="both")
    for k, ax in enumerate(axes):
        panel(ax, "abc"[k])
    h = [Line2D([0], [0], color="k", ls="--", label="1:1"), Line2D([0], [0], color="tab:red", label="Least-squares fit of observed on predicted (ln)"),
         Line2D([0], [0], marker="o", ls="none", color="0.5", label="Test records (color = earthquake)")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=7)
    save(fig, "Figure_S01")
print("ok")
