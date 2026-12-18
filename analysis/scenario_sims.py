"""Scenario-level simulation analyses for Revision 1 (results saved to R1_results/scenario.npz).
 - unconditional ensemble with variance decomposition (R4-C12)
 - single-source hazard link, CMS (T*=1.0 s) and UHS conditioning with target statistics (R1-C8, R2-C6, R4-C1/2/24)
 - optional phase screening of white-noise realizations at the target period(s)
 - RotD50 of simulated M-I pairs vs BSSA14, vertical vs BC16 (R4-C10)
All samples and all components use independent white-noise sequences."""
import numpy as np
from scipy.stats import norm
import R1_sim as S
import R1_common as C

rng = np.random.default_rng(2026)
M = S.Model()
SC = dict(mw=6.5, ztor=1.0, rrup=25.0, vs30=560.0, fm="0")
mu = M.mu_ln(M.scen_df(**SC))[0]
sd = np.sqrt(np.diag(M.S_ln))
YV = S.YV
iM = {c: [YV.index(f"{c}_Sa_0")] + [YV.index(f"{c}_Sa_{p:g}") for p in S.PERIODS] for c in S.COMPS}
seed_ctr = [10_000_000]


def nxt():
    seed_ctr[0] += 1
    return seed_ctr[0]


def sim_vector(ln_vec, n_real=1, keep=False):
    """Simulate n_real independent 3C realizations for one ln response vector -> sa (n_real,3,16)."""
    ph = np.exp(ln_vec)
    sa = np.zeros((n_real, 3, 16)); gms = []
    for c, comp in enumerate(S.COMPS):
        p = S.comp_params(ph, comp)
        a, pga, gm = S.sim_sa(p, nxt(), n=n_real)
        sa[:, c, 0], sa[:, c, 1:] = pga, a
        gms.append(gm)
    return (sa, gms) if keep else sa


out = {"mu": mu, "sd": sd}
# ---------------------------------------------------------------- 1) unconditional ensemble
NP, K = 400, 10
smp = M.sample_ln(mu, NP, rng)
out["unc_samples"] = smp
out["unc_sa"] = np.stack([sim_vector(s, K) for s in smp])            # (NP,K,3,16)
out["mu_sa"] = np.stack([sim_vector(mu, 1000)])[0]                    # white-noise only (1000,3,16)

# ---------------------------------------------------------------- 2) hazard link (single characteristic source)
nu = 0.01                                     # annual rate of the scenario earthquake (100-yr recurrence)
RP = np.array([475.0, 2475.0])
eps_rp = norm.isf(1.0 / (RP * nu))             # epsilon reached at all periods for each return period
out.update(nu=nu, RP=RP, eps_rp=eps_rp)
eps = eps_rp[1]                                # 2475-yr (2% in 50 yr)
j1 = YV.index("M_Sa_1")
tgt_cms = {j1: mu[j1] + eps * sd[j1]}
NC, KS = 200, 30
cs = M.sample_conditional_ln(mu, tgt_cms, NC, rng)
out["cms_samples"] = cs
sa_all = np.stack([sim_vector(s, KS) for s in cs])                    # (NC,KS,3,16)
out["cms_sa_raw"] = sa_all[:, 0]                                      # one realization per sample
k1 = 1 + list(S.PERIODS).index(1.0)
best = np.argmin(np.abs(np.log(sa_all[:, :, 0, k1]) - tgt_cms[j1]), axis=1)
out["cms_sa_scr"] = sa_all[np.arange(NC), best]                       # phase-screened realization
out["cms_target"] = tgt_cms[j1]
f, r, mu_c, S_c = M.conditional_ln(mu, tgt_cms)
full = np.empty_like(mu); full[f] = tgt_cms[j1]; full[r] = mu_c
out["cms_mean"] = full
# UHS (all 15 SA of the major component at the 2475-yr level)
jU = [YV.index(f"M_Sa_{p:g}") for p in S.PERIODS]
tgt_uhs = {j: mu[j] + eps * sd[j] for j in jU}
us = M.sample_conditional_ln(mu, tgt_uhs, NC, rng)
out["uhs_samples"] = us
sa_all = np.stack([sim_vector(s, KS) for s in us])
out["uhs_sa_raw"] = sa_all[:, 0]
tv = np.array([tgt_uhs[j] for j in jU])
mis = np.sqrt(np.mean((np.log(sa_all[:, :, 0, 1:]) - tv) ** 2, axis=2))
best = np.argmin(mis, axis=1)
out["uhs_sa_scr"] = sa_all[np.arange(NC), best]
out["uhs_target"] = tv
f, r, mu_c, S_c = M.conditional_ln(mu, tgt_uhs)
full = np.empty_like(mu); full[f] = tv; full[r] = mu_c
out["uhs_mean"] = full
# 475-yr UHS as well
tgt475 = {j: mu[j] + eps_rp[0] * sd[j] for j in jU}
us475 = M.sample_conditional_ln(mu, tgt475, NC, rng)
out["uhs475_sa_raw"] = np.stack([sim_vector(s, 1)[0] for s in us475])
out["uhs475_target"] = np.array([tgt475[j] for j in jU])

# ---------------------------------------------------------------- 3) RotD50 of simulated pairs (unconditional)
rot = []
for s in smp[:200]:
    _, gms = sim_vector(s, 1, keep=True)
    rot.append(S.pair_rotd50(gms[0], gms[1]))
out["unc_rotd50"] = np.array(rot)
rot = []
for s in cs[:200]:
    _, gms = sim_vector(s, 1, keep=True)
    rot.append(S.pair_rotd50(gms[0], gms[1]))
out["cms_rotd50"] = np.array(rot)

# ---------------------------------------------------------------- 4) reference GMMs (strike-slip, consistent with the scenario)
from openquake.hazardlib import imt
from openquake.hazardlib.gsim import get_available_gsims
from openquake.hazardlib.contexts import RuptureContext


def gmm(name, periods):
    g = get_available_gsims()[name]()
    ctx = RuptureContext()
    rjb = np.sqrt(max(SC["rrup"] ** 2 - SC["ztor"] ** 2, 0.0))       # vertical strike-slip fault
    for k, v in dict(mag=SC["mw"], rjb=rjb, rrup=SC["rrup"], vs30=SC["vs30"], vs30measured=True,
                     ztor=SC["ztor"], rake=0.0, hypo_depth=SC["ztor"] + 7.0, rx=rjb, ry0=0.0, dip=90.0,
                     width=12.0, z1pt0=np.nan, z2pt5=np.nan).items():
        setattr(ctx, k, np.array([v]))
    ctx.sids = np.array([0])
    imts = [imt.PGA()] + [imt.SA(period=p) for p in periods]
    mean, sig, tau, phi = [np.zeros((len(imts), 1)) for _ in range(4)]
    g.compute(ctx, imts, mean, sig, tau, phi)
    return mean[:, 0], sig[:, 0]


out["bssa14"] = np.array(gmm("BooreEtAl2014", S.PERIODS))
out["bc16"] = np.array(gmm("BozorgniaCampbell2016", S.PERIODS))
np.savez(C.RES / "scenario.npz", **out)
print("done", eps_rp)
