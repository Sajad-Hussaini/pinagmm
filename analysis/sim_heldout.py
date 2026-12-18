"""Held-out validation (Reviewer 4, Comment 13): for every record of the reserved test set, sample N response
vectors from the scenario distribution N(mu, Sigma_total) and generate one three-component realization per sample
(independent white noise per sample and component). Results are written per chunk so that the job can be run
in pieces:  python sim_heldout.py <chunk> <nchunks>"""
import sys, time
import multiprocessing as mp
import numpy as np
import R1_sim as S

N = 50


def work(args):
    i, smp = args
    sa = np.zeros((N, 3, 16)); st = {}
    for s in range(N):
        ph = np.exp(smp[s])
        for c, comp in enumerate(S.COMPS):
            p = S.comp_params(ph, comp, stats=st)
            a, pga, _ = S.sim_sa(p, seed=(i * 1000 + s) * 3 + c)
            sa[s, c, 0], sa[s, c, 1:] = pga[0], a[0]
    return i, sa, st


if __name__ == "__main__":
    import R1_common as C
    OUT = C.RES / "heldout"; OUT.mkdir(exist_ok=True)
    a, b = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 10**6)
    k = a
    if (OUT / f"chunk_{k:03d}.npz").exists():
        print("exists"); sys.exit()
    df = C.load_full_data()
    te = df[~C.original_split(df)].reset_index(drop=True)
    M = S.Model()
    ids = np.arange(a, min(b, len(te)))
    mus = M.mu_ln(te.iloc[ids][S.stp.xvars])
    smps = [M.sample_ln(mus[j], N, np.random.default_rng(1000 + int(i))) for j, i in enumerate(ids)]
    t0 = time.time()
    res = [work((int(i), smps[j])) for j, i in enumerate(ids)]
    nam = np.stack([np.stack([S.ims_from_phys(s, c) for c in S.COMPS], 1) for s in smps])   # ln, (n,N,3,16)
    np.savez(OUT / f"chunk_{k:03d}.npz", ids=ids, sa=np.stack([r[1] for r in res]), nam=nam, mu=mus,
             stats=np.array([[r[2].get(x, 0) for x in ["n", "clip_c", "clip_s", "adm"]] for r in res]))
    print(k, len(ids), f"{time.time()-t0:.0f}s")
