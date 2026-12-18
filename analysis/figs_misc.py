"""Revised Figure 16 (simplified correlation matrix), supplementary full correlation matrix, reduced-model fidelity,
and data-support figures."""
import glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import R1_sim as S
import R1_common as C
from Style import rc_config, cm, FW, save, panel
OUTF = C.RES / "figs"
M = S.Model(); YV = S.YV; lab = S.stp.ylabels
Sg = M.S_ln; R = Sg / np.sqrt(np.outer(np.diag(Sg), np.diag(Sg)))

def heat(ax, vars_, title=None, annot=True, fs=5):
    ii = [YV.index(v) for v in vars_]
    A = R[np.ix_(ii, ii)]
    im = ax.imshow(A, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ii))); ax.set_yticks(range(len(ii)))
    ax.set_xticklabels([lab[i] for i in ii], rotation=90, fontsize=fs + 1); ax.set_yticklabels([lab[i] for i in ii], fontsize=fs + 1)
    if annot:
        for a in range(len(ii)):
            for b in range(len(ii)):
                ax.text(b, a, f"{A[a, b]:.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=fs, color="w" if abs(A[a, b]) > 0.6 else "k")
    return im

simM = ["M_q_energy", "M_wu_value", "M_wl_value", "M_q_duration", "M_q_centroid", "M_q_spread"]
imM = ["M_PGV", "M_Sa_0", "M_Sa_0.1", "M_Sa_0.3", "M_Sa_1", "M_Sa_3"]
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 8.3 * cm)}):
    fig, axes = plt.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.35, 1]))
    im = heat(axes[0], simM + imM, fs=4.6)
    axes[0].axhline(5.5, color="k", lw=0.8); axes[0].axvline(5.5, color="k", lw=0.8)
    panel(axes[0], "a", x=-0.28, y=1.06)
    # (b) cross-component correlation of each simulation parameter
    keys = ["q_energy", "wu_value", "wl_value", "q_duration", "q_centroid", "q_spread"]
    names = ["E", r"$f_U$", r"$f_L$", "D", "C", "S"]
    pairs = [("M", "I"), ("M", "V"), ("I", "V")]
    x = np.arange(len(keys))
    for k, (a, b) in enumerate(pairs):
        vals = [R[YV.index(f"{a}_{q}"), YV.index(f"{b}_{q}")] for q in keys]
        axes[1].bar(x + (k - 1) * 0.27, vals, width=0.27, label=f"{a}–{b}", color=["tab:blue", "tab:orange", "tab:green"][k], edgecolor="k", lw=0.3)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names); axes[1].set_ylim(0, 1.18); axes[1].set_yticks(np.arange(0, 1.01, 0.2))
    axes[1].legend(ncol=3, loc="upper center"); axes[1].grid(axis="y")
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].set_ylabel("Correlation between components"); panel(axes[1], "b", x=-0.25, y=1.06)
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02); cb.set_label("Total correlation")
    save(fig, "Figure_17")
# full matrix (supplement)
order = [v for c in S.COMPS for v in [f"{c}_{q}" for q in keys]] + [v for c in S.COMPS for v in YV if v.startswith(c + "_") and ("Sa" in v or "PGV" in v)]
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 14 * cm)}):
    fig, ax = plt.subplots()
    im = heat(ax, order, annot=False, fs=3.2)
    for b in [5.5, 11.5, 17.5, 34.5, 51.5]:
        ax.axhline(b, color="k", lw=0.6); ax.axvline(b, color="k", lw=0.6)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01).set_label("Total correlation")
    save(fig, "Figure_S07")

# ---------------- reduced-model fidelity
fs = sorted(glob.glob(str(C.RES / "fidelity/chunk_*.npz")))
ids = np.concatenate([np.load(f)["ids"] for f in fs]); sa = np.concatenate([np.load(f)["sa"] for f in fs]); rec = np.concatenate([np.load(f)["rec"] for f in fs])
r = np.log(rec) - np.log(np.median(sa, 2)); wn = np.log(sa).std(2)
df = C.load_full_data().iloc[ids].reset_index(drop=True)
Rr = df["ClstD (km)"].to_numpy(float); mw = df["Earthquake Magnitude"].to_numpy(float)
IMP = S.IM_PERIODS; CN = {"M": "Major", "I": "Intermediate", "V": "Vertical"}; CC = {"M": "tab:blue", "I": "tab:orange", "V": "tab:green"}
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.4 * cm)}):
    fig, axes = plt.subplots(1, 3)
    for k, c in enumerate(S.COMPS):
        axes[0].plot(IMP, r[:, k].mean(0), "o-", ms=2.5, color=CC[c], label=CN[c])
        axes[1].plot(IMP, r[:, k].std(0), "o-", ms=2.5, color=CC[c])
        axes[1].plot(IMP, wn[:, k].mean(0), ":", color=CC[c])
    axes[0].axhline(0, color="k", lw=0.6); axes[0].set_ylabel("Mean ln residual")
    axes[1].set_ylabel("Standard deviation (ln units)")
    h = [Line2D([0], [0], color=CC[c], marker="o", ms=2.5, label=CN[c]) for c in S.COMPS] + \
        [Line2D([0], [0], color="0.3", marker="o", ms=2.5, label="Record-to-record residual"),
         Line2D([0], [0], color="0.3", ls=":", label="White noise only")]
    fig.legend(handles=h, loc="outside upper center", ncol=5)
    for T, j, col in [(0.2, 6, "tab:purple"), (1.0, 11, "tab:red"), (4.0, 15, "k")]:
        e = r[:, 0, j]; edges = np.quantile(np.log(Rr), np.linspace(0, 1, 9))
        cen = [np.exp(np.log(Rr)[(np.log(Rr) >= a) & (np.log(Rr) <= b)].mean()) for a, b in zip(edges[:-1], edges[1:])]
        mn = [e[(np.log(Rr) >= a) & (np.log(Rr) <= b)].mean() for a, b in zip(edges[:-1], edges[1:])]
        axes[2].plot(cen, mn, "o-", ms=3, color=col, label=f"SA$_{{{T:g}s,M}}$")
    axes[2].axhline(0, color="k", lw=0.6); axes[2].set_xscale("log"); axes[2].set_xlabel(r"$R_{rup}$ (km)")
    axes[2].set_ylabel("Mean ln residual, major"); axes[2].legend(loc="lower left")
    from matplotlib.ticker import NullFormatter
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    for kk, a in enumerate(axes):
        if kk < 2: a.set_xscale("log"); a.set_xlabel("Period (s)")
        a.grid(which="both")
        panel(a, "abc"[kk], x=0.03, y=0.97)
    save(fig, "Figure_S03")

# ---------------- data support
dfa = C.load_full_data(); trm = C.original_split(dfa)
cc = dfa["Earthquake Name"].str.contains("Chi-Chi").to_numpy()
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 6 * cm)}):
    fig, axes = plt.subplots(1, 2)
    ax = axes[0]
    ax.scatter(dfa["ClstD (km)"][trm & ~cc], dfa["Earthquake Magnitude"][trm & ~cc], s=6, c="tab:blue", lw=0.2, ec="k", label="Training, other earthquakes")
    ax.scatter(dfa["ClstD (km)"][trm & cc], dfa["Earthquake Magnitude"][trm & cc], s=6, c="tab:cyan", lw=0.2, ec="k", label="Training, 1999 Chi-Chi sequence")
    ax.scatter(dfa["ClstD (km)"][~trm], dfa["Earthquake Magnitude"][~trm], s=10, marker="s", facecolor="none", ec="tab:red", lw=0.6, label="Reserved test set")
    ax.set_xscale("log"); ax.set_xlabel(r"$R_{rup}$ (km)"); ax.set_ylabel(r"$M_w$"); ax.set_ylim(4.4, 8.0)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3)
    ax = axes[1]
    mb = np.arange(4.5, 8.01, 0.25)
    ne = [len(np.unique(dfa["EQID"][(dfa["Earthquake Magnitude"] >= a) & (dfa["Earthquake Magnitude"] < b)])) for a, b in zip(mb[:-1], mb[1:])]   # unique earthquakes
    nr = [((dfa["Earthquake Magnitude"] >= a) & (dfa["Earthquake Magnitude"] < b)).sum() for a, b in zip(mb[:-1], mb[1:])]
    ax.bar(mb[:-1] + 0.125, nr, width=0.23, color="0.7", edgecolor="k", lw=0.3, label="records")
    ax2 = ax.twinx(); ax2.plot(mb[:-1] + 0.125, ne, "o-", color="tab:red", ms=3); ax2.set_ylabel("Number of earthquakes", color="tab:red")
    ax2.spines["right"].set_visible(True); ax2.set_ylim(0, 7)
    ax.set_xlabel(r"$M_w$"); ax.set_ylabel("Number of records"); ax.set_yscale("log")
    for kk, a in enumerate(axes):
        a.grid()
        panel(a, "ab"[kk])
    save(fig, "Figure_S02")
print("ok")
