"""PINAGMM example: median prediction, conditional prediction and simulation for one scenario.
Run:  python run_me.py   (results are written to the folder 'output' next to this file)"""
from pathlib import Path

from pinagmm import PINAGMM

out = Path(__file__).parent / "output"
gmm = PINAGMM()
scenario = dict(Mw=6.5, Ztor=1.0, Rrup=25.0, Vs30=560.0, Fm=0)  # Fm: 0 strike-slip, 2 reverse, 3 reverse-oblique

# 1) Median of the 69 outputs and their standard deviations (ln units)
pred = gmm.predict(**scenario)
print(pred[["M_PGA", "M_PGV", "M_SA_1", "M_D", "I_SA_1", "V_SA_1"]].round(4).to_string(index=False))
print("ln standard deviation of M_SA_1:", round(gmm.std()["M_SA_1"], 3))

# 2) Prediction conditioned on a target, e.g. SA(1 s) of the major component from a hazard analysis
target = {"M_SA_1": 0.5}
cond = gmm.predict(**scenario, conditions=target)
print("Conditional median of M_PGV (cm/s):", round(cond["M_PGV"].iloc[0], 2))

# 3) Ten three-component motions (unconditional) and ten motions that match the target
sim = gmm.simulate(**scenario, n=10, seed=1)
sim.save(out / "unconditional")
sim_t = gmm.simulate(**scenario, n=10, conditions=target, match_target=True, seed=1)
sim_t.save(out / "match_target")
print("Motions:", sim_t.acc.shape, "(motion, component M/I/V, time step), dt =", sim_t.dt, "s")
print("SA(1 s) of the major components (g):", sim_t.spectra([1.0])[:, 0, 0].round(3))
print("Files written to", out)
