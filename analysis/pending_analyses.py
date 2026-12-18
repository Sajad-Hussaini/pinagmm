"""Covariance sensitivity (jackknife over CV folds + shrinkage) and ablation of the response vector.
Writes R1_results/pending.json and Figures S5 and S10.   Usage: python pending_analyses.py covsens|ablation"""
import sys, json
import numpy as np, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import R1_sim as S
import R1_common as C
from Style import rc_config, cm, FW, save, panel

RES = C.RES; OUTF = RES / "figs"
PJ = RES / "pending.json"
OUT = json.load(open(PJ)) if PJ.exists() else {}
YV = S.YV
PAR = [v for v in YV if v[2:] in C.PARAM_KEYS]                    # 18 simulation parameters
IMS_M = ["M_Sa_0"] + [f"M_Sa_{p:g}" for p in S.PERIODS]
scn = dict(np.load(RES / "scenario.npz"))
j1 = YV.index("M_Sa_1"); tgt = float(scn["cms_target"])           # 2475-yr CMS target (ln)


def cond_mean(mu, Sln, cond):
    f = np.array(list(cond)); x = np.array([cond[k] for k in f]); r = np.setdiff1d(np.arange(len(mu)), f)
    Sff, Srf = Sln[np.ix_(f, f)], Sln[np.ix_(r, f)]
    mc = mu[r] + Srf @ np.linalg.solve(Sff, x - mu[f])
    Sc = Sln[np.ix_(r, r)] - Srf @ np.linalg.solve(Sff, Srf.T)
    full_m = np.full(len(mu), np.nan); full_s = np.full(len(mu), np.nan)
    full_m[r], full_s[r] = mc, np.sqrt(np.diag(Sc))
    return full_m, full_s


def corr(Sg):
    d = np.sqrt(np.diag(Sg)); return Sg / np.outer(d, d)


def covsens():
    M = S.Model(); sc = M.sy.scale_
    mu = scn["mu"]
    G0 = M.G[0] * np.outer(sc, sc); Gs = M.G[1] * np.outer(sc, sc); Rr = M.R * np.outer(sc, sc)
    Stot = G0 + Gs + Rr
    pi = [YV.index(v) for v in PAR]
    m0, s0 = cond_mean(mu, Stot, {j1: tgt})
    folds = [joblib.load(RES / f"fit_pinam_full_cv{k}_s1.joblib") for k in range(5)]
    taus, rhos, shifts = [], [], {}
    iu = np.triu_indices(len(IMS_M), 1); im = [YV.index(v) for v in IMS_M]
    ims_all = [i for i, v in enumerate(YV) if "Sa_" in v or "PGV" in v]
    for k, f in enumerate(folds):
        s = f["scale"]; G0k = f["G"][0] * np.outer(s, s); Sk = G0k + f["G"][1] * np.outer(s, s) + f["R"] * np.outer(s, s)
        taus.append(np.sqrt(np.diag(G0k))); rhos.append(corr(G0k)[np.ix_(im, im)][iu])
        mk, _ = cond_mean(mu, Sk, {j1: tgt}); shifts[f"fold {k + 1}"] = np.abs(mk[pi] - m0[pi]) / s0[pi]
    for lam in [0.25, 0.5]:
        G0l = (1 - lam) * G0 + lam * np.diag(np.diag(G0))
        ml, _ = cond_mean(mu, G0l + Gs + Rr, {j1: tgt}); shifts[f"shrinkage {lam}"] = np.abs(ml[pi] - m0[pi]) / s0[pi]
    taus, rhos = np.array(taus), np.array(rhos); g = len(folds)
    se = lambda a: np.sqrt((g - 1) / g * ((a - a.mean(0)) ** 2).sum(0))      # standard error from the g fold estimates (jackknife formula)
    tau_se_rel = float((se(taus[:, ims_all]) / taus[:, ims_all].mean(0)).mean())
    rho_se = float(se(rhos).mean())
    allsh = np.concatenate(list(shifts.values()))
    OUT["covsens"] = dict(tau_se_rel=tau_se_rel, rho_se=rho_se, max_shift_sd=float(allsh.max()), med_shift_sd=float(np.median(allsh)),
                          max_shift_folds=float(np.concatenate([v for k, v in shifts.items() if k.startswith("fold")]).max()),
                          max_shift_shrink=float(np.concatenate([v for k, v in shifts.items() if k.startswith("shrink")]).max()))
    print(OUT["covsens"])
    # ---- Figure S5
    at = np.load(RES / "analysis_tables.npz")
    with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.6 * cm)}):
        fig, ax = plt.subplots(1, 3)
        for kname, col in [("between-event", "tab:red"), ("between-site", "tab:green"), ("within-event", "tab:blue"), ("total", "k")]:
            e = at[f"eig_{kname}"]; ax[0].plot(np.arange(1, len(e) + 1), np.cumsum(e) / e.sum(), color=col, lw=1.2, label=kname)
        ax[0].axhline(0.9, color="0.5", lw=0.6, ls="--"); ax[0].set_xscale("log")
        ax[0].set_xlabel("Number of principal components"); ax[0].set_ylabel("Cumulative fraction of trace"); ax[0].legend(fontsize=6, loc="lower right")
        x = np.array([0.01] + list(S.PERIODS)); tf = np.sqrt(np.diag(G0))[im]
        for t in taus: ax[1].plot(x, t[im], color="0.6", lw=0.7)
        ax[1].plot(x, tf, color="tab:red", lw=1.5, label="Final model")
        ax[1].fill_between(x, tf - se(taus[:, im]), tf + se(taus[:, im]), color="tab:red", alpha=0.2, lw=0, label="± standard error from the folds")
        ax[1].plot([], [], color="0.6", lw=0.7, label="Cross-validation folds")
        ax[1].set_xscale("log"); ax[1].set_xlabel("Period (s)"); ax[1].set_ylabel(r"$\tau$, SA$_M$ (ln units)"); ax[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(0.08, 1.0))
        labs = [S.stp.ylabels[YV.index(v)] for v in PAR]
        for k, (nm, v) in enumerate(shifts.items()):
            ax[2].plot(np.arange(len(PAR)), v, "o" if nm.startswith("fold") else "s", ms=2.5, label=nm,
                       color=plt.cm.tab10(k), alpha=0.85)
        ax[2].set_xticks(np.arange(len(PAR))); ax[2].set_xticklabels(labs, rotation=90, fontsize=5.5)
        ax[2].set_ylabel("Change of conditional mean\n(conditional SD)"); ax[2].legend(fontsize=5.5, ncol=2, loc="upper left", bbox_to_anchor=(0.08, 1.0))
        for kk, a in enumerate(ax):
            a.grid(which="both")
            panel(a, "abc"[kk])
        save(fig, "Figure_S05")


def load_variant(tag):
    m = joblib.load(RES / f"model_{tag}.joblib"); f = joblib.load(RES / f"fit_{tag}.joblib")
    df = M0.scen_df(6.5, 1.0, 25.0, 560.0, "0")
    p = m["model"].predict(m["pre"].transform(df)); p = getattr(p, "value", p)
    mu = m["sy"].inverse_transform(np.atleast_2d(p))[0]
    s = f["scale"]; Sln = (f["G"][0] + f["G"][1] + f["R"]) * np.outer(s, s)
    return m["yvars"], mu, Sln, f


def ablation():
    global M0
    M0 = S.Model()
    out = {}
    tags = {"A": "pinam_params_orig_s1", "B": "pinam_params_rep_orig_s1", "C": "pinam_full_orig_s1"}
    V = {k: load_variant(t) for k, t in tags.items()}
    for k, (yv, mu, Sln, f) in V.items():
        te = C.metrics_table(f["yte"], f["pte"], yv)
        out[f"R2p_{k}"] = float(te.R2[[v for v in yv if v[2:] in C.PARAM_KEYS]].mean())
    # CMS conditional means of the 18 parameters in B and C
    cm_ = {}
    for k in ["B", "C"]:
        yv, mu, Sln, _ = V[k]
        m, s = cond_mean(mu, Sln, {yv.index("M_Sa_1"): tgt})
        cm_[k] = (np.array([m[yv.index(v)] for v in PAR]), np.array([s[yv.index(v)] for v in PAR]))
    out["cms_shift_sd"] = float(np.max(np.abs(cm_["B"][0] - cm_["C"][0]) / cm_["C"][1]))
    # UHS conditioning: B at its 4 SA ordinates, C at all 15; same target (final-model 2475-yr UHS)
    uhs = scn["uhs_target"]                                        # ln, 15 periods
    P = list(S.PERIODS); rng = np.random.default_rng(11); spec = {}
    for k, per in [("B", [0.2, 1.0, 3.0]), ("C", P)]:
        yv, mu, Sln, _ = V[k]
        cond = {yv.index(f"M_Sa_{p:g}"): uhs[P.index(p)] for p in per}
        if k == "B":   # PGA as ~0.01 s ordinate: use the final-model UHS level at PGA
            cond[yv.index("M_Sa_0")] = float(scn["mu"][YV.index("M_Sa_0")] + scn["eps_rp"][1] * scn["sd"][YV.index("M_Sa_0")])
        f_, r_ = np.array(list(cond)), None
        x = np.array([cond[i] for i in f_]); r_ = np.setdiff1d(np.arange(len(mu)), f_)
        Sff, Srf = Sln[np.ix_(f_, f_)], Sln[np.ix_(r_, f_)]
        mc = mu[r_] + Srf @ np.linalg.solve(Sff, x - mu[f_]); Sc = Sln[np.ix_(r_, r_)] - Srf @ np.linalg.solve(Sff, Srf.T)
        smp = np.empty((100, len(mu))); smp[:, f_] = x; smp[:, r_] = rng.multivariate_normal(mc, 0.5 * (Sc + Sc.T), size=100)
        sas = []
        for i, sv in enumerate(smp):
            full = np.array(scn["mu"]).copy()                     # map variant vector -> full 69 vector for comp_params
            for j, v in enumerate(yv):
                full[YV.index(v)] = sv[j]
            a, pga, _ = S.sim_sa(S.comp_params(np.exp(full), "M"), 900_000 + i)
            sas.append(a[0])
        sas = np.log(np.array(sas)); spec[k] = sas
        out[f"uhs_rms_{k}"] = float(np.median(np.sqrt(((sas - uhs) ** 2).mean(1))))
    OUT["ablation"] = out; print(out)
    with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5.6 * cm)}):
        fig, ax = plt.subplots(1, 2)
        names = ["E", "$f_U$", "$f_L$", "D", "C", "S"]; keys = ["q_energy", "wu_value", "wl_value", "q_duration", "q_centroid", "q_spread"]
        for b, (k, col) in enumerate(zip("ABC", ["tab:gray", "tab:orange", "tab:blue"])):
            yv, _, _, f = V[k]; te = C.metrics_table(f["yte"], f["pte"], yv)
            vals = [np.mean([te.R2[f"{c}_{q}"] for c in S.COMPS]) for q in keys]
            ax[0].bar(np.arange(6) + (b - 1) * 0.27, vals, 0.27, color=col, edgecolor="k", lw=0.3,
                      label={"A": "A: parameters only", "B": "B: parameters and 5 IMs", "C": "C: full model"}[k])
        ax[0].set_xticks(np.arange(6)); ax[0].set_xticklabels(names); ax[0].set_ylabel(r"Test $R^2$ (mean of 3 components)")
        ax[0].legend(fontsize=6); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylim(0, 1.0)
        x = np.array(P)
        ax[1].plot(x, np.exp(uhs), "k*", ms=5, label="Target UHS (2475-year)")
        for k, col, lab in [("B", "tab:orange", "B: conditioned at PGA, 0.2, 1.0, 3.0 s"), ("C", "tab:blue", "C: conditioned at 15 periods")]:
            ax[1].plot(x, np.exp(np.median(spec[k], 0)), color=col, lw=1.3, label=lab)
            ax[1].fill_between(x, np.exp(np.percentile(spec[k], 16, 0)), np.exp(np.percentile(spec[k], 84, 0)), color=col, alpha=0.15, lw=0)
        ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Period (s)"); ax[1].set_ylabel(r"SA$_{Sim}$, major (g)"); ax[1].legend(fontsize=6)
        for kk, a in enumerate(ax):
            a.grid(which="both")
            panel(a, "ab"[kk])
        save(fig, "Figure_S10")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        {"covsens": covsens, "ablation": ablation}[a]()
    json.dump(OUT, open(PJ, "w"), indent=1)
