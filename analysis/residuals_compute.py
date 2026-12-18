"""Posterior residual decomposition (full data set) with the final ensemble -> R1_results/residuals.npz"""
import numpy as np, pandas as pd
import R1_sim as S
import R1_common as C
df = C.load_full_data().reset_index(drop=True)
M = S.Model()
X = M.pre.transform(df[S.stp.xvars])
y = M.sy.transform(np.log(df[S.YV].to_numpy(float)))
g = df[S.stp.gvars].to_numpy()
post = M.model.infer(X, y, g)
sc = M.sy.scale_
res = post.observations.residuals.value * sc
groups = post.groups
ev_lv, ev_eff = groups[0].levels, groups[0].effects.value
st_lv, st_eff = groups[1].levels, groups[1].effects.value
print(ev_eff.shape, st_eff.shape, res.shape)
np.savez(C.RES / "residuals.npz", within=res, ev_levels=ev_lv, ev_eff=np.asarray(ev_eff) , st_levels=st_lv,
         st_eff=np.asarray(st_eff), scale=sc)
