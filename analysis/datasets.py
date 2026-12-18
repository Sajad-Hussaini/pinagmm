"""Digital datasets of the Supplementary Material (final model):
Dataset S1: per-variable metrics (training and test sets, 90% event-bootstrap confidence intervals) and standard
            deviations of the aleatory components (ln units), all 69 responses.
Dataset S2: total correlation matrix of the 69 responses.
Needs R1_results/per_variable_metrics.csv (analysis_tables.py)."""
import re
import numpy as np
import pandas as pd
import R1_sim as S
import R1_common as C

OUT = C.RES / "datasets"
OUT.mkdir(exist_ok=True)


def name(v):
    """M_q_duration -> D_M, M_Sa_0.2 -> SA_0.2s_M, M_Sa_0 -> PGA_M."""
    c, q = v.split("_", 1)
    q = {"q_duration": "D", "q_centroid": "C", "q_spread": "S", "q_energy": "E", "wu_value": "f_U", "wl_value": "f_L",
         "PGV": "PGV", "Sa_0": "PGA"}.get(q) or "SA_" + f"{float(re.sub('Sa_', '', q)):.2f}".rstrip("0").rstrip(".") + "s"
    q = q.replace("SA_1s", "SA_1.0s").replace("SA_2s", "SA_2.0s").replace("SA_3s", "SA_3.0s").replace("SA_4s", "SA_4.0s")
    return f"{q}_{c}"


M = S.Model()
sc = M.sy.scale_
labels = [name(v) for v in S.YV]
pv = pd.read_csv(C.RES / "per_variable_metrics.csv").set_index("var").loc[S.YV]
cols = [c for c in pv.columns if c != "label"]
s1 = pv[cols].round(3)
s1.insert(0, "Variable", labels)
s1["Between-event SD"] = np.sqrt(np.diag(M.G[0])) * sc
s1["Between-site SD"] = np.sqrt(np.diag(M.G[1])) * sc
s1["Within-event SD"] = np.sqrt(np.diag(M.R)) * sc
s1["Total SD"] = np.sqrt(np.diag(M.S_ln))
s1 = s1.round(3).rename(columns=lambda c: c.replace("bias", "mean_residual"))
s1.to_csv(OUT / "Dataset_S1_Metrics_and_Standard_Deviations.csv", index=False)

corr = M.S_ln / np.sqrt(np.outer(np.diag(M.S_ln), np.diag(M.S_ln)))
pd.DataFrame(corr, index=labels, columns=labels).round(3).to_csv(OUT / "Dataset_S2_Total_Correlation_Matrix.csv")
print(s1.head(3).to_string())
