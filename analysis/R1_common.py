"""Shared utilities for the Revision-1 analyses (data, splits, model variants, metrics)."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parents[2]
import Setup as stp  # noqa: E402  (local copy in Revision1)
import PINAM  # noqa: E402  (local copy in Revision1)

RES = BASE / "R1_results"
RES.mkdir(exist_ok=True)

DTYPES = {
    "Earthquake Name": "str",
    "EQID": "str",
    "Station Name": "str",
    "Mechanism Based on Rake Angle": "str",
    **{v: "float" for v in stp.xnumeric},
}


def load_full_data():
    return pd.read_csv(BASE / "Processed_data" / "full_data.csv", dtype=DTYPES, low_memory=False)


def make_preprocessor():
    """Identical to Preprocessing.py."""
    scale = Pipeline([("scaler", StandardScaler())])
    log_scale = Pipeline([("transformer", FunctionTransformer(func=np.log1p, inverse_func=np.expm1)),
                          ("scaler", StandardScaler())])
    cat = Pipeline([("encoder", OneHotEncoder(drop=None, sparse_output=False, handle_unknown="ignore"))])
    return ColumnTransformer([("scale", scale, stp.xraw),
                              ("transform_scale", log_scale, stp.xlog),
                              ("categorical", cat, stp.xcat)])


def original_split(df):
    gtr = pd.read_csv(BASE / "Processed_data" / "group_train.csv", dtype=str)
    return df["Earthquake Name"].isin(gtr["Earthquake Name"].unique()).to_numpy()


def cv_splits(df, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    out = []
    for tr, te in gkf.split(df, groups=df["EQID"]):
        m = np.zeros(len(df), bool)
        m[tr] = True
        out.append(m)
    return out


def prepare(df, train_mask, yvars):
    """Fit preprocessing on the training part only (as in Preprocessing.py)."""
    tr, te = df[train_mask], df[~train_mask]
    pre = make_preprocessor()
    Xtr = pre.fit_transform(tr[stp.xvars])
    Xte = pre.transform(te[stp.xvars])
    sy = StandardScaler()
    ytr = sy.fit_transform(np.log(tr[yvars].to_numpy()))
    yte = sy.transform(np.log(te[yvars].to_numpy()))
    gtr = tr[stp.gvars].to_numpy()
    gte = te[stp.gvars].to_numpy()
    return dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, gtr=gtr, gte=gte, pre=pre, sy=sy, tr=tr, te=te)


# ----------------------------------------------------------------------------------
# Output sets
# ----------------------------------------------------------------------------------
PARAM_KEYS = ["q_duration", "q_centroid", "q_spread", "q_energy", "wu_value", "wl_value"]
REP_IMS = ["PGV", "Sa_0", "Sa_0.2", "Sa_1", "Sa_3"]


def output_set(name):
    if name == "full":
        return list(stp.yvars)
    if name == "params":
        return [v for v in stp.yvars if v[2:] in PARAM_KEYS]
    if name == "params_rep":
        return [v for v in stp.yvars if v[2:] in PARAM_KEYS or v[2:] in REP_IMS]
    raise ValueError(name)


def group_defs_for(yvars):
    """Rebuild the four constraint groups of Setup.group_definitions for an arbitrary output list."""
    idx = lambda subs: [i for i, v in enumerate(yvars) if any(s in v for s in subs)]
    defs = []
    for g in stp.group_definitions:
        name = g["name"]
        if name == "IM_Energy":
            out = idx(["PGV", "Sa_"]) + idx(["energy"])
        elif name == "Duration":
            out = idx(["duration"]) + idx(["centroid"]) + idx(["spread"])
        elif name == "Freq_Lower":
            out = idx(["wl_"])
        else:
            out = idx(["wu_"])
        if out:
            defs.append({**g, "out_idx": out})
    return defs


def load_configs():
    return {k: json.load(open(BASE / "Tuned_model" / f"newconfig_pinam_{k}.json"))
            for k in ["IM_Energy", "Duration", "Freq_Lower", "Freq_Upper"]}


# ----------------------------------------------------------------------------------
# Model variants
# ----------------------------------------------------------------------------------
class FreeArchitecture(PINAM.GroupArchitecture):
    """Same additive architecture and capacity as the constrained NAM, but the M_w, R_rup and
    (M_w, R_rup) subnetworks use ordinary (unconstrained) weights instead of softplus weights."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        net = self.network
        for sub in list(net.mono_nets) + list(net.interaction_nets):
            for i, layer in enumerate(sub.deep_path):
                if isinstance(layer, PINAM.MonotonicLinear):
                    new = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None)
                    sub.deep_path[i] = new
        self.to(self.device)


class FreeNoPenArchitecture(FreeArchitecture):
    """Unconstrained variant in which the M_w, R_rup and (M_w, R_rup) subnetworks are NOT L2-penalised
    (diagnostic: separates the effect of the sign constraint from that of the regularisation)."""

    def compute_l2_penalty(self):
        l2 = torch.tensor(0.0)
        for sub in self.network.free_nets:
            for name, mod in sub.named_modules():
                if isinstance(mod, nn.Linear) and "skip" not in name:
                    l2 = l2 + torch.sum(mod.weight ** 2)
        return l2


class MLPArchitecture(nn.Module):
    """Fully connected multi-output MLP (standard ML baseline); all predictors interact."""

    def __init__(self, input_dim, out_idx, mono_in, signs, config, device="cpu"):
        super().__init__()
        self.device = device
        h = config.get("mlp_hidden", [32, 32])
        layers, d = [], input_dim
        for hh in h:
            layers += [nn.Linear(d, hh), nn.Tanh()]
            d = hh
        layers.append(nn.Linear(d, len(out_idx)))
        self.net = nn.Sequential(*layers)
        self.to(device)

    def forward(self, x):
        return self.net(x)

    def compute_l2_penalty(self):
        return sum(torch.sum(m.weight ** 2) for m in self.modules() if isinstance(m, nn.Linear))


ARCH = {"pinam": PINAM.GroupArchitecture, "free": FreeArchitecture, "free_nopen": FreeNoPenArchitecture,
        "mlp": MLPArchitecture}


class VariantGroupGMM(PINAM.SingleGroupGMM):
    def __init__(self, *args, arch="pinam", **kw):
        super().__init__(*args, **kw)
        self.arch = arch

    def fit(self, X, y, X_val=None, y_val=None):
        # Temporarily swap the architecture class used inside SingleGroupGMM.fit
        orig = PINAM.GroupArchitecture
        PINAM.GroupArchitecture = ARCH[self.arch]
        try:
            return super().fit(X, y, X_val, y_val)
        finally:
            PINAM.GroupArchitecture = orig


class VariantEnsembleGMM(PINAM.EnsembleGMM):
    def __init__(self, input_dim, output_dim, configs, group_defs, arch="pinam", device="cpu"):
        self.output_dim = output_dim
        self.device = device
        self.groups = group_defs
        self.models = {
            g["name"]: VariantGroupGMM(input_dim=input_dim, out_idx=g["out_idx"], mono_in=g["mono_in"],
                                       signs=g["signs"], config=configs[g["name"]], device=device, arch=arch)
            for g in group_defs
        }


def set_seeds(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------
def metrics_table(y_true, y_pred, names):
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred, multioutput="raw_values")
    r = np.array([np.corrcoef(y_true[:, i], y_pred[:, i])[0, 1] for i in range(y_true.shape[1])])
    e = y_true - y_pred
    return pd.DataFrame({"R2": r2, "r": r, "MAE": np.abs(e).mean(0), "RMSE": np.sqrt((e ** 2).mean(0)),
                         "bias": e.mean(0)}, index=names)
