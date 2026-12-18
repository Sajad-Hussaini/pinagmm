"""Export the final PINAGMM ensemble (R1_results/final) to the portable file used by the package.

The file holds plain arrays only: input and output scaling, the weights of the five ensemble members
(softplus already applied to the weights of the monotonic subnetworks) and the total covariance matrix
in ln units. Run from this folder:  python export_model.py <output .npz>"""
import sys
import joblib
import numpy as np
import torch.nn.functional as F
import R1_common as C

FINAL = C.RES / "final"


def arrays(net, mono):
    """Weights of one subnetwork: W1 (h, d), b1 (h), W2 (out, h), skip (out, d) or None."""
    sd = {k: v.detach().double() for k, v in net.state_dict().items()}
    W1, b1, W2 = sd["deep_path.0.weight"], sd["deep_path.0.bias"], sd["deep_path.2.weight"]
    if mono:
        W1, W2 = F.softplus(W1), F.softplus(W2)
        return W1.numpy(), b1.numpy(), W2.numpy(), None
    return W1.numpy(), b1.numpy(), W2.numpy(), sd["skip.weight"].numpy()


def main(out_path):
    ens = joblib.load(FINAL / "ensemble.joblib")
    pre = joblib.load(FINAL / "preprocessor_x.joblib")
    sy = joblib.load(FINAL / "scaler_y.joblib")
    yvars = C.output_set("full")
    out = {"yvars": np.array(yvars), "y_mean": sy.mean_, "y_scale": sy.scale_}

    s1 = pre.named_transformers_["scale"].named_steps["scaler"]
    s2 = pre.named_transformers_["transform_scale"].named_steps["scaler"]
    out["x_mean"] = np.r_[s1.mean_, s2.mean_]          # Mw, Ztor, ln(1 + Rrup), ln(1 + Vs30)
    out["x_scale"] = np.r_[s1.scale_, s2.scale_]
    enc = pre.named_transformers_["categorical"].named_steps["encoder"]
    out["fm_codes"] = np.array([str(c) for c in enc.categories_[0]])

    cov = np.mean([m.marginal_cov() for m in ens.models], axis=0)  # scaled space
    out["cov_ln"] = cov * np.outer(sy.scale_, sy.scale_)

    groups = list(ens.models[0].fixed_effects_model.models)
    out["groups"] = np.array(groups)
    out["n_members"] = np.array(len(ens.models))
    for k, m in enumerate(ens.models):
        for g in groups:
            sg = m.fixed_effects_model.models[g]
            a, net = sg._arch, sg._arch.network
            p = f"m{k}_{g}_"
            if k == 0:
                inter = a.interactions[0]
                out[f"{g}_out_idx"] = np.array(sg.out_idx)
                out[f"{g}_mono_idx"] = a.mono_idx.numpy()
                out[f"{g}_mono_signs"] = a.signs_t.double().numpy()
                out[f"{g}_free_idx"] = a.free_idx.numpy()
                out[f"{g}_inter_idx"] = np.array(inter["features"])
                out[f"{g}_inter_signs"] = np.array(inter["signs"], dtype=float)
                assert len(a.interactions) == 1 and inter["monotonic"]
            for kind, nets, mono in [("mono", net.mono_nets, True), ("free", net.free_nets, False),
                                     ("inter", net.interaction_nets, True)]:
                ws = [arrays(n, mono) for n in nets]
                out[p + kind + "_W1"] = np.stack([w[0] for w in ws])
                out[p + kind + "_b1"] = np.stack([w[1] for w in ws])
                out[p + kind + "_W2"] = np.stack([w[2] for w in ws])
                if not mono:
                    out[p + kind + "_skip"] = np.stack([w[3] for w in ws])
            out[p + "bias"] = net.global_bias.detach().double().numpy()
    np.savez_compressed(out_path, **out)
    print("written", out_path)


if __name__ == "__main__":
    main(sys.argv[1])
