"""Figure 12: standard deviations of the aleatory components (major component).
Figure 18: total SA correlations versus Baker and Jayaram (2008) and Baker and Bradley (2017)."""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import R1_sim as S
from Style import rc_config, cm, FW, save, panel

M = S.Model()
sc = M.sy.scale_
sd = {"Between-event": np.sqrt(np.diag(M.G[0])) * sc, "Between-site": np.sqrt(np.diag(M.G[1])) * sc,
      "Within-event": np.sqrt(np.diag(M.R)) * sc, "Total": np.sqrt(np.diag(M.S_ln))}
lab = S.stp.ylabels

# ---------------- Figure 12
ids = S.stp.y_model_major + S.stp.y_ims_major
x = np.arange(len(ids))
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 6 * cm)}):
    fig, ax = plt.subplots()
    for (name, v), mk, col in zip(sd.items(), "osd^", ["tab:blue", "tab:green", "tab:orange", "tab:red"]):
        ax.plot(x, v[ids], mk, color=col, mec="k", mew=0.4, ms=4.5, label=name)
    split = len(S.stp.y_model_major) - 0.5
    ax.axvline(split, color="k", lw=0.7, ls="--")
    ax.text(split / 2, 1.02, "Simulation parameters", transform=ax.get_xaxis_transform(), ha="center")
    ax.text((split + x[-1]) / 2, 1.02, "Intensity measures", transform=ax.get_xaxis_transform(), ha="center")
    ax.set_xticks(x); ax.set_xticklabels([lab[i] for i in ids], rotation=90)
    ax.set_ylabel("Standard deviation (ln units)"); ax.set_ylim(0, None); ax.grid(axis="y")
    fig.legend(loc="outside upper center", ncol=4)
    save(fig, "Figure_12")

# ---------------- Figure 18
B = S.BASE / "Baker"
ids_bk = pd.read_csv(B / "README.csv", header=None, skiprows=9)[1].map(
    lambda s: float(m.group(1)) if (m := re.search(r"Sa\(([\d.]+)", str(s))) else np.nan)
bk = [int(np.where(ids_bk == p)[0][0]) for p in S.PERIODS]
bj08 = pd.read_csv(B / "rhoPredictedPD.csv", header=None).to_numpy()[np.ix_(bk, bk)]   # reference models (Baker and Jayaram 2008)
bb17 = pd.read_csv(B / "rhoDataPD.csv", header=None).to_numpy()[np.ix_(bk, bk)]        # NGA-West2 data (Baker and Bradley 2017)
corr = M.S_ln / np.sqrt(np.outer(np.diag(M.S_ln), np.diag(M.S_ln)))
sa = {c: [S.YV.index(f"{c}_Sa_{p:g}") for p in S.PERIODS] for c in S.COMPS}
P = S.PERIODS
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.5 * cm)}):
    fig, axes = plt.subplots(1, 3, sharey=True)
    for k, (ax, T) in enumerate(zip(axes, [0.1, 1.0, 4.0])):
        i = int(np.where(np.isclose(P, T))[0][0])
        for c, nm, col in zip(S.COMPS, ["Major", "Intermediate", "Vertical"], ["tab:blue", "tab:orange", "tab:green"]):
            ax.plot(P, corr[sa[c][i], sa[c]], color=col, lw=1.2, label=nm)
        ax.plot(P, bj08[i], "--", color="0.3", lw=1.0, label="Baker and Jayaram (2008)")
        ax.plot(P, bb17[i], ":", color="k", lw=1.2, label="Baker and Bradley (2017)")
        ax.axvline(T, color="0.6", lw=0.5)
        ax.set_xscale("log"); ax.set_xlabel("Period (s)"); ax.grid(which="both")
        ax.set_title(rf"$T^* = {T:g}$ s")
        panel(ax, "abc"[k], y=0.12)
    axes[0].set_ylabel("Correlation coefficient")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    save(fig, "Figure_18")
print("ok")
