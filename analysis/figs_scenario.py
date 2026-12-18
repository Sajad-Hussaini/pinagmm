"""Revised Figures 18-23, new held-out validation figure, new SDOF figure and supplementary scenario figures.
All simulated components/samples use independent white noise."""
import json
import numpy as np, pandas as pd, glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm
import R1_sim as S
import R1_common as C
from sdof_nl import bilinear_response, elastic_peak, G
from Style import rc_config, cm, FW, save, panel
OUTF = C.RES / "figs"; OUTF.mkdir(exist_ok=True)
STATS = {}
d = dict(np.load(C.RES / "scenario.npz"))
ab = dict(np.load(C.RES / "scenario_abc.npz"))
M = S.Model()
YV = S.YV; P = S.PERIODS; IMP = S.IM_PERIODS
mu, sd = d["mu"], d["sd"]
idx = {c: [YV.index(f"{c}_Sa_0")] + [YV.index(f"{c}_Sa_{p:g}") for p in P] for c in S.COMPS}
CN = {"M": "Major", "I": "Intermediate", "V": "Vertical"}
CC = {"M": "tab:blue", "I": "tab:orange", "V": "tab:green"}
k1 = 1 + list(P).index(1.0)
pct = lambda a, q: np.percentile(a, q, axis=0)


def style(ax):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.spines[["top", "right"]].set_visible(False)
    ax.grid(lw=0.2, which="both"); ax.set_xlabel("Period (s)")


# ---------------------------------------------------------------- Figure 18: time series
seeds = {"M": 101, "I": 202, "V": 303}
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 8 * cm)}):
    fig, axes = plt.subplots(3, 3, sharex="col", sharey="row")
    gms = {c: S.simulate(S.comp_params(np.exp(mu), c), seeds[c], n=6) for c in S.COMPS}
    nmax = max(np.atleast_2d(g.ac).shape[1] for g in gms.values())          # common length for the three components
    for col, c in enumerate(S.COMPS):
        gm = S.pad_to_length(gms[c], nmax)
        t = gm.t
        acc = np.atleast_2d(gm.ac); vel = np.atleast_2d(gm.vel) * G; dis = np.atleast_2d(gm.disp) * G
        for row, (arr, lab) in enumerate([(acc, "Acceleration\n(g)"), (vel, "Velocity\n(cm/s)"), (dis, "Displacement\n(cm)")]):
            ax = axes[row, col]
            ax.plot(t, arr[:5].T, color=CC[c], lw=0.4, alpha=0.3)
            ax.plot(t, arr[5], color="k", lw=0.5)
            if col == 0: ax.set_ylabel(lab)
            if row == 2: ax.set_xlabel("Time (s)")
            if row == 0: ax.set_title(f"{CN[c]} component")
            ax.spines[["top", "right"]].set_visible(False); ax.grid(lw=0.2)
            ax.text(0.02, 0.95, "(" + "abcdefghi"[row * 3 + col] + ")", transform=ax.transAxes, va="top", fontweight="bold", fontsize=7)
    save(fig, "Figure_19")

# ---------------------------------------------------------------- Figure 19: internal consistency at median parameters
wn = d["mu_sa"]   # (1000,3,16)
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.2 * cm)}):
    fig, axes = plt.subplots(1, 3, sharey=True)
    for k, c in enumerate(S.COMPS):
        ax = axes[k]
        ax.fill_between(IMP, pct(wn[:, k], 16), pct(wn[:, k], 84), color=CC[c], alpha=0.25, lw=0)
        ax.plot(IMP, np.median(wn[:, k], 0), color="k", lw=1)
        ax.plot(IMP, np.exp(mu[idx[c]]), "--", color="tab:red", lw=1.2)
        style(ax); ax.text(0.03, 0.03, f"({'abc'[k]}) {CN[c]}", transform=ax.transAxes)
        r = np.median(np.log(wn[:, k]), 0) - mu[idx[c]]
        STATS[f"fig19_lnratio_{c}"] = [float(x) for x in r]
    axes[0].set_ylabel("SA (g)")
    h = [Patch(color="0.6", alpha=0.4, label=r"16$^{th}$–84$^{th}$ percentile, SA$_{Sim}$ (1000 white-noise realizations)"),
         Line2D([0], [0], color="k", label=r"Median SA$_{Sim}$"), Line2D([0], [0], color="tab:red", ls="--", label=r"Median SA$_{NAM}$")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=7)
    save(fig, "Figure_20")

# ---------------------------------------------------------------- Figure 20: unconditional ensemble vs NAM and GMMs (consistent measures)
u = d["unc_sa"][:, 0]        # (400,3,16) one realization per parameter sample
smp = d["unc_samples"]
rot = d["unc_rotd50"]        # (200,15)
b14m, b14s = d["bssa14"]; bcm, bcs = d["bc16"]
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.0 * cm)}):
    fig, axes = plt.subplots(1, 4, sharey=True)
    for k, c in enumerate(["M", "I"]):
        ax = axes[k]; j = S.COMPS.index(c)
        ax.fill_between(IMP, pct(u[:, j], 16), pct(u[:, j], 84), color=CC[c], alpha=0.25, lw=0)
        ax.plot(IMP, np.median(u[:, j], 0), color="k", lw=1)
        nm = smp[:, idx[c]]
        ax.plot(IMP, np.exp(mu[idx[c]]), "--", color="tab:red", lw=1.1)
        ax.plot(IMP, np.exp(mu[idx[c]] + sd[idx[c]]), ":", color="tab:red", lw=0.9)
        ax.plot(IMP, np.exp(mu[idx[c]] - sd[idx[c]]), ":", color="tab:red", lw=0.9)
        style(ax); ax.text(0.03, 0.03, f"({'ab'[k]}) {CN[c]}", transform=ax.transAxes)
    ax = axes[2]
    ax.fill_between(P, pct(rot, 16), pct(rot, 84), color="tab:gray", alpha=0.35, lw=0)
    ax.plot(P, np.median(rot, 0), color="k", lw=1)
    ax.plot(IMP, np.exp(b14m), color="tab:purple", lw=1.1)
    ax.plot(IMP, np.exp(b14m + b14s), ":", color="tab:purple", lw=0.9); ax.plot(IMP, np.exp(b14m - b14s), ":", color="tab:purple", lw=0.9)
    style(ax); ax.text(0.03, 0.03, "(c) RotD50 (M–I pair)", transform=ax.transAxes)
    ax = axes[3]; j = 2
    ax.fill_between(IMP, pct(u[:, j], 16), pct(u[:, j], 84), color=CC["V"], alpha=0.25, lw=0)
    ax.plot(IMP, np.median(u[:, j], 0), color="k", lw=1)
    ax.plot(IMP, np.exp(mu[idx["V"]]), "--", color="tab:red", lw=1.1)
    ax.plot(IMP, np.exp(bcm), color="tab:brown", lw=1.1)
    ax.plot(IMP, np.exp(bcm + bcs), ":", color="tab:brown", lw=0.9); ax.plot(IMP, np.exp(bcm - bcs), ":", color="tab:brown", lw=0.9)
    style(ax); ax.text(0.03, 0.03, "(d) Vertical", transform=ax.transAxes)
    axes[0].set_ylabel("SA (g)")
    h = [Line2D([0], [0], color="k", label=r"Median SA$_{Sim}$"), Patch(color="0.6", alpha=0.4, label=r"SA$_{Sim}$, 16th–84th percentiles"),
         Line2D([0], [0], color="tab:red", ls="--", label=r"Median SA$_{NAM}$"),
         Line2D([0], [0], color="tab:purple", label="BSSA14 (RotD50)"), Line2D([0], [0], color="tab:brown", label="BC16 (vertical)"),
         Line2D([0], [0], color="0.4", ls=":", label=r"Model median $\pm$ one standard deviation")]
    fig.legend(handles=h, loc="outside upper center", ncol=3)
    save(fig, "Figure_21")
STATS["fig20_rotd50_over_bssa14"] = [float(x) for x in np.exp(np.median(np.log(rot), 0) - b14m[1:])]
STATS["fig20_V_over_bc16"] = [float(x) for x in np.exp(np.median(np.log(u[:, 2]), 0) - bcm)]
STATS["fig20_sig_rotd50"] = [float(x) for x in np.log(rot).std(0)]
STATS["bssa14_sig"] = [float(x) for x in b14s]

# ---------------------------------------------------------------- Figure 21: CMS at 2475-yr (single IM), raw vs ABC
tgt = float(d["cms_target"]); cmean = d["cms_mean"]; cs = d["cms_samples"]
raw = d["cms_sa_raw"]; scr = d["cms_sa_scr"]; abc = ab["sa"]
for nm, arr in [("raw", raw), ("screened", scr), ("abc", abc)]:
    x = np.log(arr[:, 0, k1])
    STATS[f"cms_{nm}"] = dict(median_g=float(np.exp(np.median(x))), ln_bias=float(x.mean() - tgt), sd=float(x.std()),
                              p_exceed=float((x > tgt).mean()))
STATS["cms_target_g"] = float(np.exp(tgt)); STATS["eps_rp"] = [float(e) for e in d["eps_rp"]]; STATS["nu"] = float(d["nu"])
STATS["abc_acceptance"] = float(len(ab["sa"]) / ab["n_prop"]); STATS["abc_nprop"] = int(ab["n_prop"])
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.4 * cm)}):
    fig, axes = plt.subplots(1, 3, sharey=True)
    for k, c in enumerate(S.COMPS):
        ax = axes[k]
        nmc = cs[:, idx[c]]
        ax.fill_between(IMP, np.exp(pct(nmc, 16)), np.exp(pct(nmc, 84)), color="tab:red", alpha=0.15, lw=0)
        ax.plot(IMP, np.exp(cmean[idx[c]]), "--", color="tab:red", lw=1.1)
        ax.plot(IMP, np.exp(mu[idx[c]]), "-.", color="k", lw=0.9)
        ax.plot(IMP, np.median(raw[:, k], 0), color="tab:blue", lw=1.0)
        ax.fill_between(IMP, pct(abc[:, k], 16), pct(abc[:, k], 84), color="tab:green", alpha=0.25, lw=0)
        ax.plot(IMP, np.median(abc[:, k], 0), color="tab:green", lw=1.2)
        if c == "M":
            ax.plot([1.0], [np.exp(tgt)], "*", color="k", ms=8, zorder=5)
        style(ax); ax.text(0.03, 0.03, f"({'abc'[k]}) {CN[c]}", transform=ax.transAxes)
    axes[0].set_ylabel("SA (g)")
    h = [Line2D([0], [0], color="k", ls="-.", label=r"Unconditional median SA$_{NAM}$"),
         Line2D([0], [0], color="tab:red", ls="--", label=r"CMS (conditional mean SA$_{NAM}$), 16th–84th percentiles"),
         Line2D([0], [0], color="tab:blue", label=r"Median SA$_{Sim}$, conditional parameters"),
         Line2D([0], [0], color="tab:green", label=r"Median SA$_{Sim}$, simulation-consistent conditioning"),
         Line2D([0], [0], marker="*", color="k", ls="none", label=r"Target SA$_{1.0s,M}$ (2475-year)")]
    fig.legend(handles=h, loc="outside upper center", ncol=2)
    save(fig, "Figure_23")

# ---------------------------------------------------------------- Figure 22: same white noise, unconditional vs conditional mean parameters
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 7 * cm)}):
    fig, axes = plt.subplots(3, 1, sharex=True)
    pairs = [(S.simulate(S.comp_params(np.exp(mu), c), 999 + k), S.simulate(S.comp_params(np.exp(cmean), c), 999 + k))
             for k, c in enumerate(S.COMPS)]
    nmax = max(np.atleast_2d(g.ac).shape[1] for pr in pairs for g in pr)     # common length for all series
    for k, c in enumerate(S.COMPS):
        g0, g1 = (S.pad_to_length(g, nmax) for g in pairs[k])
        axes[k].plot(g1.t, np.atleast_2d(g1.ac)[0], color="tab:red", lw=0.45, label="Conditional (2475-year CMS)")
        axes[k].plot(g0.t, np.atleast_2d(g0.ac)[0], color="k", lw=0.45, label="Unconditional")
        axes[k].grid(); axes[k].text(0.01, 0.97, f"({'abc'[k]}) {CN[c]}", transform=axes[k].transAxes, va="top")
    axes[-1].set_xlabel("Time (s)"); fig.supylabel("Acceleration (g)", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save(fig, "Figure_24")

# ---------------------------------------------------------------- Figure 23: UHS (2475-yr) conditioning
tv = d["uhs_target"]; umean = d["uhs_mean"]; us = d["uhs_samples"]; ur = d["uhs_sa_raw"]; usc = d["uhs_sa_scr"]
for nm, arr in [("raw", ur), ("screened", usc)]:
    x = np.log(arr[:, 0, 1:])
    STATS[f"uhs_{nm}"] = dict(ln_bias=[float(v) for v in x.mean(0) - tv], sd=[float(v) for v in x.std(0)],
                              p_exceed=[float(v) for v in (x > tv).mean(0)])
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.4 * cm)}):
    fig, axes = plt.subplots(1, 3, sharey=True)
    for k, c in enumerate(S.COMPS):
        ax = axes[k]
        nmc = us[:, idx[c]]
        ax.fill_between(IMP, np.exp(pct(nmc, 16)), np.exp(pct(nmc, 84)), color="tab:red", alpha=0.15, lw=0)
        ax.plot(IMP, np.exp(umean[idx[c]]), "--", color="tab:red", lw=1.1)
        ax.plot(IMP, np.exp(mu[idx[c]]), "-.", color="k", lw=0.9)
        ax.fill_between(IMP, pct(ur[:, k], 16), pct(ur[:, k], 84), color="tab:blue", alpha=0.2, lw=0)
        ax.plot(IMP, np.median(ur[:, k], 0), color="tab:blue", lw=1.0)
        ax.plot(IMP, np.median(usc[:, k], 0), color="tab:green", lw=1.2)
        if c == "M":
            ax.plot(P, np.exp(tv), "*", color="k", ms=5, zorder=5)
        style(ax); ax.text(0.03, 0.03, f"({'abc'[k]}) {CN[c]}", transform=ax.transAxes)
    axes[0].set_ylabel("SA (g)")
    h = [Line2D([0], [0], color="k", ls="-.", label=r"Unconditional median SA$_{NAM}$"),
         Line2D([0], [0], marker="*", color="k", ls="none", label="Target UHS (2475-year), major component"),
         Line2D([0], [0], color="tab:red", ls="--", label=r"Conditional mean SA$_{NAM}$, 16th–84th percentiles"),
         Line2D([0], [0], color="tab:blue", label=r"Median SA$_{Sim}$, 16th–84th percentiles"),
         Line2D([0], [0], color="tab:green", label=r"Median SA$_{Sim}$ after phase screening")]
    fig.legend(handles=h, loc="outside upper center", ncol=2)
    save(fig, "Figure_25")

# ---------------------------------------------------------------- Held-out validation figure
fs = sorted(glob.glob(str(C.RES / "heldout/chunk_*.npz")))
hids = np.concatenate([np.load(f)["ids"] for f in fs]); hsa = np.concatenate([np.load(f)["sa"] for f in fs])
hmu = np.concatenate([np.load(f)["mu"] for f in fs]); hst = np.concatenate([np.load(f)["stats"] for f in fs])
df = C.load_full_data(); te = df[~C.original_split(df)].reset_index(drop=True)
rec = np.stack([te[[f"{c}_Sa_0"] + [f"{c}_Sa_{p:g}" for p in P]].to_numpy(float)[hids] for c in S.COMPS], 1)
lr, ls = np.log(rec), np.log(hsa)
evs = te["EQID"].to_numpy()[hids]
pit = (ls < lr[:, None]).mean(1)
mun = np.stack([hmu[:, idx[c]] for c in S.COMPS], 1); sdn = np.stack([sd[idx[c]] for c in S.COMPS], 0)
resid_sim = lr - np.median(ls, 1); resid_nam = lr - mun
rng = np.random.default_rng(3); ue = np.unique(evs); ii = {e: np.where(evs == e)[0] for e in ue}
boot = []
for _ in range(1000):
    pick = rng.choice(ue, len(ue)); sel = np.concatenate([ii[e] for e in pick]); boot.append(resid_sim[sel].mean(0))
boot = np.array(boot)
STATS["heldout"] = dict(n_records=int(len(hids)), n_events=int(len(ue)),
                        bias_sim={c: [float(v) for v in resid_sim[:, k].mean(0)] for k, c in enumerate(S.COMPS)},
                        bias_nam={c: [float(v) for v in resid_nam[:, k].mean(0)] for k, c in enumerate(S.COMPS)},
                        cov68={c: [float(v) for v in ((pit[:, k] > .16) & (pit[:, k] < .84)).mean(0)] for k, c in enumerate(S.COMPS)},
                        cov95={c: [float(v) for v in ((pit[:, k] > .025) & (pit[:, k] < .975)).mean(0)] for k, c in enumerate(S.COMPS)},
                        sig_sim={c: [float(v) for v in ls[:, :, k].std(1).mean(0)] for k, c in enumerate(S.COMPS)},
                        sig_nam={c: [float(v) for v in sdn[k]] for k, c in enumerate(S.COMPS)},
                        beta_adjusted_fraction=float(hst[:, 3].sum() / hst[:, 0].sum()),
                        bias_ci_lo={c: [float(v) for v in np.percentile(boot[:, k], 5, 0)] for k, c in enumerate(S.COMPS)},
                        bias_ci_hi={c: [float(v) for v in np.percentile(boot[:, k], 95, 0)] for k, c in enumerate(S.COMPS)})
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.2 * cm)}):
    fig, axes = plt.subplots(1, 3)
    for k, c in enumerate(S.COMPS):
        lo, hi = np.percentile(boot[:, k], 5, 0), np.percentile(boot[:, k], 95, 0)
        axes[0].fill_between(IMP, lo, hi, color=CC[c], alpha=0.15, lw=0)
        axes[0].plot(IMP, resid_sim[:, k].mean(0), color=CC[c], lw=1.2, label=f"{CN[c]}")
        axes[0].plot(IMP, resid_nam[:, k].mean(0), color=CC[c], lw=0.9, ls="--")
        axes[1].plot(IMP, ((pit[:, k] > .16) & (pit[:, k] < .84)).mean(0), "o-", color=CC[c], ms=2.5, lw=0.9)
        axes[1].plot(IMP, ((pit[:, k] > .025) & (pit[:, k] < .975)).mean(0), "s--", color=CC[c], ms=2.5, lw=0.9)
    axes[0].axhline(0, color="k", lw=0.6); axes[0].set_xscale("log"); axes[0].set_ylabel("Mean ln residual")
    axes[1].axhline(0.68, color="k", lw=0.6); axes[1].axhline(0.95, color="k", lw=0.6, ls="--"); axes[1].set_xscale("log")
    axes[1].set_ylabel("Empirical coverage"); axes[1].set_ylim(0.3, 1.02)
    allp = pit[:, 0, :].ravel()
    axes[2].hist(allp, bins=np.linspace(0, 1, 11), density=True, color=CC["M"], alpha=0.6, edgecolor="k", lw=0.4, label="Major")
    axes[2].hist(pit[:, 2, :].ravel(), bins=np.linspace(0, 1, 11), density=True, histtype="step", color=CC["V"], lw=1.2, label="Vertical")
    axes[2].axhline(1, color="k", lw=0.7); axes[2].set_xlabel("PIT value of recorded SA"); axes[2].set_ylabel("Density")
    for a in axes[:2]: a.set_xlabel("Period (s)")
    for kk, a in enumerate(axes):
        a.grid()
        panel(a, "abc"[kk], x=0.03, y=0.97)
    axes[0].legend(handles=[Line2D([0], [0], color="0.4", label=r"SA$_{Sim}$"), Line2D([0], [0], color="0.4", ls="--", label=r"SA$_{NAM}$")],
                   loc="lower left", fontsize=6.5)
    axes[1].legend(handles=[Line2D([0], [0], color="0.4", marker="o", ms=3, label="68%"), Line2D([0], [0], color="0.4", ls="--", marker="s", ms=3, label="95%")],
                   loc="lower right", fontsize=6.5)
    axes[2].legend(loc="upper center", fontsize=6.5)
    fig.legend(handles=[Line2D([0], [0], color=CC[c], label=CN[c]) for c in S.COMPS], loc="outside upper center", ncol=3)
    save(fig, "Figure_22")

# ---------------------------------------------------------------- Supplementary: hazard curve + variance decomposition
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.4 * cm)}):
    fig, axes = plt.subplots(1, 3)
    j = YV.index("M_Sa_1"); x = np.logspace(-3, 0.5, 200)
    lam = d["nu"] * norm.sf((np.log(x) - mu[j]) / sd[j])
    axes[0].loglog(x, lam, color="k")
    for rp, e in zip(d["RP"], d["eps_rp"]):
        xx = np.exp(mu[j] + e * sd[j]); axes[0].plot([xx], [1 / rp], "o", color="tab:red", ms=4)
        axes[0].annotate(f"{int(rp)} yr\n{xx:.2f} g, ε = {e:.2f}", (xx, 1 / rp), textcoords="offset points", xytext=(5, 2), ha="left", va="bottom", fontsize=5.5)
    axes[0].set_xlabel(r"SA$_{1.0s,M}$ (g)"); axes[0].set_ylabel("Annual rate of exceedance"); axes[0].set_ylim(1e-5, 2e-2)
    uu = np.log(d["unc_sa"])
    tot = uu.reshape(-1, 3, 16).std(0); par = uu.mean(1).std(0); wnn = np.sqrt(uu.var(1).mean(0))
    for k, c in enumerate(["M", "V"]):
        kk = S.COMPS.index(c); ax = axes[k + 1]
        ax.plot(IMP, sd[idx[c]], "k--", label=r"$\sigma_{total}$ of SA$_{NAM}$ (model covariance)")
        ax.plot(IMP, tot[kk], color=CC[c], lw=1.4, label=r"SA$_{Sim}$ total")
        ax.plot(IMP, par[kk], color=CC[c], lw=0.9, ls="-.", label="parameter-induced")
        ax.plot(IMP, wnn[kk], color=CC[c], lw=0.9, ls=":", label="white-noise (given parameters)")
        ax.set_xscale("log"); ax.set_xlabel("Period (s)"); ax.set_ylabel(r"Standard deviation of ln SA"); ax.set_ylim(0, 1.6)
        ax.text(0.97, 0.03, f"{CN[c]}", transform=ax.transAxes, va="bottom", ha="right")
    axes[1].legend(fontsize=5.5, loc="upper left", frameon=False)
    for kk, a in enumerate(axes):
        a.spines[["top", "right"]].set_visible(False); a.grid(lw=0.2, which="both")
        a.text(0.02, 1.02, f"({'abc'[kk]})", transform=a.transAxes, fontweight="bold")
    save(fig, "Figure_S06")
STATS["var_sim_total"] = {c: [float(v) for v in tot[k]] for k, c in enumerate(S.COMPS)}
STATS["var_param"] = {c: [float(v) for v in par[k]] for k, c in enumerate(S.COMPS)}
STATS["var_wn"] = {c: [float(v) for v in wnn[k]] for k, c in enumerate(S.COMPS)}
STATS["sig_nam"] = {c: [float(v) for v in sd[idx[c]]] for c in S.COMPS}

# ---------------------------------------------------------------- SDOF figure
def m_series(theta, seed):
    gm = S.simulate(S.comp_params(np.exp(theta), "M"), int(seed))
    return np.atleast_2d(gm.ac)[0] * G, gm.dt

TS = np.array([0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
Rs = [2, 4, 6]
cr = np.zeros((200, len(TS), len(Rs)))
for i in range(200):
    ag, dt = m_series(smp[i], 70_000 + i)
    for a, T in enumerate(TS):
        ue = elastic_peak(ag, dt, T); fe = ue * (2 * np.pi / T) ** 2
        for b, R in enumerate(Rs):
            cr[i, a, b] = bilinear_response(ag, dt, T, 0.05, fe / R, 0.03) / ue
T1 = 1.0; fy = np.exp(tgt) * G / 4.0; uy = fy / (2 * np.pi / T1) ** 2
mu_abc = []
for th, sds in zip(ab["theta"], ab["seeds"]):
    ag, dt = m_series(th, sds[0]); mu_abc.append(bilinear_response(ag, dt, T1, 0.05, fy, 0.03) / uy)
mu_raw = []
for i in range(200):
    ag, dt = m_series(cs[i], 80_000 + i); mu_raw.append(bilinear_response(ag, dt, T1, 0.05, fy, 0.03) / uy)
mu_abc, mu_raw = np.array(mu_abc), np.array(mu_raw)
STATS["sdof"] = dict(cr_median={str(R): [float(v) for v in np.median(cr[:, :, b], 0)] for b, R in enumerate(Rs)},
                     cr_p16={str(R): [float(v) for v in np.percentile(cr[:, :, b], 16, 0)] for b, R in enumerate(Rs)},
                     cr_p84={str(R): [float(v) for v in np.percentile(cr[:, :, b], 84, 0)] for b, R in enumerate(Rs)},
                     T=list(map(float, TS)), mu_abc_median=float(np.median(mu_abc)), mu_abc_lnsd=float(np.log(mu_abc).std()),
                     mu_raw_median=float(np.median(mu_raw)), mu_raw_lnsd=float(np.log(mu_raw).std()),
                     mu_abc_p16=float(np.percentile(mu_abc, 16)), mu_abc_p84=float(np.percentile(mu_abc, 84)))
with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.6 * cm)}):
    fig, axes = plt.subplots(1, 2)
    for b, (R, col) in enumerate(zip(Rs, ["tab:blue", "tab:orange", "tab:red"])):
        axes[0].fill_between(TS, np.percentile(cr[:, :, b], 16, 0), np.percentile(cr[:, :, b], 84, 0), color=col, alpha=0.15, lw=0)
        axes[0].plot(TS, np.median(cr[:, :, b], 0), "o-", color=col, ms=3, label=f"R = {R}")
    axes[0].axhline(1, color="k", lw=0.8, ls="--"); axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("Period $T$ (s)"); axes[0].set_ylabel(r"Inelastic displacement ratio $C_R$"); axes[0].legend(loc="upper right")
    for arr, col, lab in [(mu_abc, "tab:green", "Simulation-consistent"),
                          (mu_raw, "tab:blue", "Conditional parameters")]:
        xs = np.sort(arr); axes[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, lw=1.3, label=lab)
    axes[1].axvline(4, color="k", lw=0.8, ls="--"); axes[1].set_xscale("log")
    axes[1].set_xlabel(r"Ductility demand $\mu$ ($T_1$ = 1.0 s, $R$ = 4)"); axes[1].set_ylabel("Cumulative probability")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=6.5, handlelength=1.2)
    for kk, a in enumerate(axes):
        a.grid(which="both")
        panel(a, "ab"[kk])
    save(fig, "Figure_26")
json.dump(STATS, open(C.RES / "scenario_stats.json", "w"), indent=1)
print("done")
