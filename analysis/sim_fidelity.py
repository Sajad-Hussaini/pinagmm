"""Fidelity of the reduced six-parameter stochastic representation (Reviewer 4, Comment 4; Reviewer 3, Comment 7):
for every record of the dataset, simulate 10 realizations from each record's OWN fitted parameters
(E, D, C, S, fL, fU) and compare the median simulated PGA/SA with the recorded values.
python sim_fidelity.py <chunk> <nchunks>"""
import sys, time
import multiprocessing as mp
import numpy as np
import R1_sim as S
import pandas as pd

NREAL = 10
df = pd.read_csv(S.BASE / 'Processed_data' / 'full_data.csv', low_memory=False)
sel = np.arange(len(df))   # all 1747 records


def work(i):
    r = df.iloc[i]
    ph = np.array([r[v] for v in S.YV], float)
    sa = np.zeros((3, NREAL, 16)); rec = np.zeros((3, 16))
    for c, comp in enumerate(S.COMPS):
        p = S.comp_params(ph, comp)
        a, pga, _ = S.sim_sa(p, seed=i * 3 + c, n=NREAL)
        sa[c, :, 0], sa[c, :, 1:] = pga, a
        rec[c] = [r[f"{comp}_Sa_0"]] + [r[f"{comp}_Sa_{p:g}"] for p in S.PERIODS]
    return i, sa, rec


if __name__ == "__main__":
    import R1_common as C
    OUT = C.RES / "fidelity"; OUT.mkdir(exist_ok=True)
    k, K = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    ids = np.array_split(sel, K)[k]
    if (OUT / f"chunk_{k:02d}.npz").exists():
        print("exists"); sys.exit()
    t0 = time.time()
    res = [work(i) for i in ids]
    np.savez(OUT / f"chunk_{k:02d}.npz", ids=ids, sa=np.stack([r[1] for r in res]), rec=np.stack([r[2] for r in res]))
    print(k, len(ids), f"{time.time()-t0:.0f}s")
