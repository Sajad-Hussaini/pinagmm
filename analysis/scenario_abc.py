"""Simulation-consistent conditioning on SA_M(T*) by ABC rejection (R2-C6, R4-C2, R4-C24):
proposals (theta, white noise) are drawn from the UNCONDITIONAL scenario distribution, the major component is
simulated, and a proposal is accepted when ln SA_sim(T*) lies within +/-TOL of the ln target. Accepted
proposals are exact samples of p(theta, noise | SA_sim(T*) in target window). I and V are then simulated
for the accepted parameter vectors (independent noise)."""
import numpy as np
import R1_sim as S
import R1_common as C

d = dict(np.load(C.RES / "scenario.npz"))
M = S.Model()
mu = d["mu"]; tgt = float(d["cms_target"])
k1 = 1 + list(S.PERIODS).index(1.0)
TOL, NACC, BATCH = np.log(1.10), 100, 2000
rng = np.random.default_rng(77)
acc_theta, acc_sa, acc_seed = [], [], []
n_prop, seed = 0, 50_000_000
while len(acc_theta) < NACC:
    th = M.sample_ln(mu, BATCH, rng)
    for s in th:
        seed += 1; n_prop += 1
        p = S.comp_params(np.exp(s), "M")
        a, pga, _ = S.sim_sa(p, seed)
        if abs(np.log(a[0, k1 - 1]) - tgt) <= TOL:
            sa = np.zeros((3, 16)); sa[0, 0], sa[0, 1:] = pga[0], a[0]
            sds = [seed]
            for c, comp in enumerate(["I", "V"], start=1):
                seed += 1
                a2, pga2, _ = S.sim_sa(S.comp_params(np.exp(s), comp), seed)
                sa[c, 0], sa[c, 1:] = pga2[0], a2[0]
                sds.append(seed)
            acc_theta.append(s); acc_sa.append(sa); acc_seed.append(sds)
            if len(acc_theta) >= NACC:
                break
    print(n_prop, len(acc_theta), flush=True)
np.savez(C.RES / "scenario_abc.npz", theta=np.array(acc_theta), sa=np.array(acc_sa), seeds=np.array(acc_seed), n_prop=n_prop, tol=TOL)
print("acceptance rate", NACC / n_prop)
