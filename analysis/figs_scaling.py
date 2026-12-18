"""Revised Figures 5-10 (median scaling) with subplot labels, full tick labels, explicit legends and the
magnitude range of the data marked (Reviewer 4, Comment 21; Reviewer 3, Comment 5)."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import R1_sim as S
import R1_common as C
from Style import rc_config, cm, FW, save, panel

OUTF = C.RES / "figs"; OUTF.mkdir(exist_ok=True)
df = C.load_full_data()
M = S.Model()
MWMAX = df["Earthquake Magnitude"].max(); MWMIN = df["Earthquake Magnitude"].min()


def pred(mw, ztor, rrup, vs30, fm="0", model=M):
    n = max(np.size(mw), np.size(ztor), np.size(rrup), np.size(vs30))
    b = lambda v: np.broadcast_to(np.asarray(v, float), (n,))
    d = model.scen_df(b(mw), b(ztor), b(rrup), b(vs30), np.repeat(fm, n))
    return np.exp(model.mu_ln(d))


mw_r = np.linspace(4.5, 8.0, 120)
rr_r = np.logspace(0.0, np.log10(300), 120)
UNITS = {"q_spread": "(s)", "q_energy": r"($g^2\cdot s$)", "wu_value": "(Hz)", "wl_value": "(Hz)",
         "Sa_0": "(g)", "Sa_4": "(g)", "q_duration": "(s)", "q_centroid": "(s)", "Sa_1": "(g)"}


def figure(var, fname):
    j = S.YV.index(var); lab = S.stp.ylabels[j]
    unit = UNITS.get(var[2:], "")
    yobs = df[var].to_numpy(float)
    curves = {
        "a": (mw_r, [pred(mw_r, 1, 20, 760)[:, j], pred(mw_r, 1, 60, 760)[:, j]],
              [r"$R_{rup}$ = 20 km", r"$R_{rup}$ = 60 km"], "Earthquake Magnitude", "ClstD (km)", r"$R_{rup}$ (km)", "Blues_r"),
        "b": (rr_r, [pred(7.5, 1, rr_r, 760)[:, j], pred(5.5, 1, rr_r, 760)[:, j]],
              [r"$M_w$ = 7.5", r"$M_w$ = 5.5"], "ClstD (km)", "Earthquake Magnitude", r"$M_w$", "Blues"),
        "c": (mw_r, [pred(mw_r, 10, 20, 760)[:, j], pred(mw_r, 1, 20, 760)[:, j]],
              [r"$Z_{tor}$ = 10 km", r"$Z_{tor}$ = 1 km"], "Earthquake Magnitude", "Depth to Top Of Fault Rupture Model", r"$Z_{tor}$ (km)", "Blues_r"),
        "d": (rr_r, [pred(6.5, 1, rr_r, 360)[:, j], pred(6.5, 1, rr_r, 760)[:, j]],
              [r"$V_{S30}$ = 360 m/s", r"$V_{S30}$ = 760 m/s"], "ClstD (km)", "Vs30 (m/s) selected for analysis", r"$V_{S30}$ (m/s)", "Blues_r"),
    }
    with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 10.5 * cm)}):
        fig, axes = plt.subplots(2, 2, sharey=True)
        for ax, (k, (x, ys, labs, xcol, ccol, clab, cmap)) in zip(axes.ravel(), curves.items()):
            scat = ax.scatter(df[xcol], yobs, s=5, c=df[ccol], cmap=cmap, edgecolor="k", linewidths=0.25, zorder=1)
            cb = fig.colorbar(scat, ax=ax, pad=0.01, aspect=25)
            cb.set_label("Record " + clab)
            for yy, lb, col in zip(ys, labs, ["tab:red", "tab:orange"]):
                ax.plot(x, yy, color=col, lw=1.5, label=lb, zorder=3)
            if xcol == "Earthquake Magnitude":
                ax.axvspan(MWMAX, 8.05, color="0.85", zorder=0, lw=0)
                ax.text(0.985, 0.03, "outside\ndata range", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="0.35")
                ax.set_xlim(4.4, 8.05); ax.set_xlabel(r"$M_w$")
            else:
                ax.set_xscale("log"); ax.set_xlim(1, 320); ax.set_xlabel(r"$R_{rup}$ (km)")
            ax.set_yscale("log")
            ax.set_ylabel(f"{lab} {unit}")
            ax.tick_params(labelleft=True, labelbottom=True)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, handlelength=1.2, columnspacing=0.8, fontsize=7)
            ax.text(0.02, 0.97, f"({k})", transform=ax.transAxes, va="top", ha="left", fontweight="bold")
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.grid(True, which="major", lw=0.2); ax.grid(True, which="minor", lw=0.1)
        h = [Line2D([0], [0], marker="o", ls="none", mfc="lightsteelblue", mec="k", mew=0.3, ms=4,
                    label="Recorded data (all 1747 records; color = predictor indicated by the color bar)"),
             Line2D([0], [0], color="k", lw=1.5, label="Median NAM prediction for the scenario in the panel legend")]
        fig.legend(handles=h, loc="outside upper center", ncol=1, fontsize=7)
        save(fig, fname)
        plt.close(fig)


if __name__ == "__main__":
    for var, fn in [("M_q_spread", "Figure_05"), ("M_q_energy", "Figure_06"), ("M_wl_value", "Figure_07"),
                    ("M_wu_value", "Figure_08"), ("M_Sa_0", "Figure_09"), ("M_Sa_4", "Figure_10")]:
        figure(var, fn); print(fn)
