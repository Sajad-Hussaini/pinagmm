"""PINAGMM ground motion model: median prediction, conditioning, sampling and simulation.

Reference: Hussaini SMS, Karimzadeh S, Lourenço PB. A Physics-Constrained Neural Additive Ground Motion Model
for Conditional Three-Component Stochastic Simulation. Earthquake Engineering & Structural Dynamics.
"""
from __future__ import annotations

import warnings
from importlib.resources import files

import numpy as np
import pandas as pd

from . import names
from .simulation import Simulation, component_motion, motion_value, simulate_motions

_SCREEN_TRIES = 200  # redraws allowed when screening samples


class PINAGMM:
    """Joint model of PGA, PGV, SA (15 periods) and six simulation parameters for the major (M),
    intermediate (I) and vertical (V) principal components.

    Inputs: Mw, Ztor (km), Rrup (km), Vs30 (m/s) and Fm (0 strike-slip, 2 reverse, 3 reverse-oblique).
    Outputs (69 columns, see names.OUTPUTS): {M,I,V}_PGA (g), _PGV (cm/s), _SA_<T> (g), _E (g2*s), _D, _C, _S (s),
    _fL, _fU (Hz).
    """

    def __init__(self):
        d = np.load(files("pinagmm") / "data" / "pinagmm_model.npz", allow_pickle=False)
        self._d = {k: d[k] for k in d.files}
        model_order = [names.public_name(str(v)) for v in self._d["yvars"]]
        self.outputs = list(names.OUTPUTS)
        self._order = np.array([model_order.index(v) for v in self.outputs])  # model order -> output order
        self._idx = {v: i for i, v in enumerate(self.outputs)}
        # ln(value in output units) = ln(model value) + offset (PGV: g*s -> cm/s)
        self._offset = np.array([np.log(names.G) if names.quantity(v) == "PGV" else 0.0 for v in self.outputs])
        # total covariance of the ln outputs (homoscedastic)
        self.cov = self._d["cov_ln"][np.ix_(self._order, self._order)]
        self._fm = [str(c) for c in self._d["fm_codes"]]

    # ------------------------------------------------------------------ inputs and median
    def _features(self, Mw, Ztor, Rrup, Vs30, Fm):
        Mw, Ztor, Rrup, Vs30, Fm = np.broadcast_arrays(*(np.atleast_1d(v) for v in (Mw, Ztor, Rrup, Vs30, Fm)))
        fm = [str(int(float(f))) for f in Fm.ravel()]
        if any(f not in self._fm for f in fm):
            raise ValueError("Fm must be 0 (strike-slip), 2 (reverse) or 3 (reverse-oblique).")
        num = np.c_[Mw.ravel(), Ztor.ravel(), np.log1p(Rrup.ravel()), np.log1p(Vs30.ravel())].astype(float)
        self._check_domain(Mw, Ztor, Rrup, Vs30)
        X = np.c_[(num - self._d["x_mean"]) / self._d["x_scale"],
                  np.array([[f == c for c in self._fm] for f in fm], dtype=float)]
        inputs = pd.DataFrame({"Mw": Mw.ravel(), "Ztor": Ztor.ravel(), "Rrup": Rrup.ravel(),
                               "Vs30": Vs30.ravel(), "Fm": [int(f) for f in fm]})
        return X, inputs

    @staticmethod
    def _check_domain(Mw, Ztor, Rrup, Vs30):
        for key, v in dict(Mw=Mw, Ztor=Ztor, Rrup=Rrup, Vs30=Vs30).items():
            lo, hi = names.DOMAIN[key]
            if np.any((v < lo) | (v > hi)):
                warnings.warn(f"{key} outside the recommended range {lo:g} to {hi:g}; results are not validated.",
                              stacklevel=3)

    def _median_ln(self, X):
        """Ensemble mean of the fixed-effects networks, in ln units (model units)."""
        d = self._d
        scaled = np.zeros((X.shape[0], len(self.outputs)))
        for k in range(int(d["n_members"])):
            for g in (str(v) for v in d["groups"]):
                p = f"m{k}_{g}_"
                out = np.tile(d[p + "bias"], (X.shape[0], 1))
                xm = X[:, d[f"{g}_mono_idx"]] * d[f"{g}_mono_signs"]
                for j in range(xm.shape[1]):
                    out += np.tanh(xm[:, j:j + 1] @ d[p + "mono_W1"][j].T + d[p + "mono_b1"][j]) @ d[p + "mono_W2"][j].T
                for j, col in enumerate(d[f"{g}_free_idx"]):
                    x = X[:, col:col + 1]
                    out += np.tanh(x @ d[p + "free_W1"][j].T + d[p + "free_b1"][j]) @ d[p + "free_W2"][j].T
                    out += x @ d[p + "free_skip"][j].T
                xi = X[:, d[f"{g}_inter_idx"]] * d[f"{g}_inter_signs"]
                out += np.tanh(xi @ d[p + "inter_W1"][0].T + d[p + "inter_b1"][0]) @ d[p + "inter_W2"][0].T
                scaled[:, d[f"{g}_out_idx"]] += out
        scaled /= int(d["n_members"])
        return (scaled * d["y_scale"] + d["y_mean"])[:, self._order] + self._offset

    # ------------------------------------------------------------------ conditioning
    def _targets(self, conditions):
        """{name: value} -> (indices, ln values). Only PGA, PGV and SA can be conditioned."""
        idx, val = [], []
        for name, value in (conditions or {}).items():
            if name not in self._idx or not names.is_im(name):
                raise ValueError(f"'{name}' cannot be a target. Use a PGA, PGV or SA output, e.g. 'M_SA_1'.")
            if not value > 0:
                raise ValueError(f"Target value of '{name}' must be positive.")
            idx.append(self._idx[name])
            val.append(np.log(float(value)))
        return np.array(idx, dtype=int), np.array(val)

    def _conditional(self, mu, conditions):
        """Exact multivariate normal conditioning: mean (n, 69) and covariance (69, 69) in ln units."""
        f, x = self._targets(conditions)
        if f.size == 0:
            return mu, self.cov
        r = np.setdiff1d(np.arange(len(self.outputs)), f)
        S = self.cov
        Sff, Srf = S[np.ix_(f, f)], S[np.ix_(r, f)]
        mean = mu.copy()
        mean[:, f] = x
        mean[:, r] = mu[:, r] + np.linalg.solve(Sff, (x - mu[:, f]).T).T @ Srf.T
        cov = np.zeros_like(S)
        Sc = S[np.ix_(r, r)] - Srf @ np.linalg.solve(Sff, Srf.T)
        cov[np.ix_(r, r)] = 0.5 * (Sc + Sc.T)
        return mean, cov

    # ------------------------------------------------------------------ public API
    def predict(self, Mw, Ztor, Rrup, Vs30, Fm, conditions: dict | None = None) -> pd.DataFrame:
        """Median of all outputs (conditional median if targets are given). Inputs may be arrays."""
        X, inputs = self._features(Mw, Ztor, Rrup, Vs30, Fm)
        mean, _ = self._conditional(self._median_ln(X), conditions)
        return pd.concat([inputs, pd.DataFrame(np.exp(mean), columns=self.outputs)], axis=1)

    def std(self, conditions: dict | None = None) -> pd.Series:
        """Total standard deviation of each output in ln units (conditional if targets are given)."""
        _, cov = self._conditional(np.zeros((1, len(self.outputs))), conditions)
        return pd.Series(np.sqrt(np.clip(np.diag(cov), 0.0, None)), index=self.outputs)

    def sample(self, Mw, Ztor, Rrup, Vs30, Fm, n: int = 10, conditions: dict | None = None,
               seed=None) -> pd.DataFrame:
        """n random output vectors for one scenario (conditional if targets are given).
        Samples with E_I > E_M or fL >= fU in any component are drawn again."""
        rng = np.random.default_rng(seed)
        X, _ = self._features(Mw, Ztor, Rrup, Vs30, Fm)
        if X.shape[0] != 1:
            raise ValueError("sample() and simulate() take one scenario (scalar inputs).")
        mean, cov = self._conditional(self._median_ln(X), conditions)
        return pd.DataFrame(np.exp(self._draw(mean[0], cov, int(n), rng)), columns=self.outputs)

    def _draw(self, mean, cov, n, rng):
        """Screened draws from N(mean, cov) in ln units."""
        out = np.empty((n, len(mean)))
        todo = np.arange(n)
        for _ in range(_SCREEN_TRIES):
            out[todo] = rng.multivariate_normal(mean, cov, size=todo.size, method="eigh")
            todo = todo[~self._valid(out[todo])]
            if todo.size == 0:
                return out
        raise RuntimeError("Could not draw valid samples (E_M >= E_I and fL < fU) for these targets.")

    def _valid(self, ln):
        i = self._idx
        ok = ln[:, i["M_E"]] >= ln[:, i["I_E"]]
        for c in names.COMPONENTS:
            ok &= ln[:, i[f"{c}_fL"]] < ln[:, i[f"{c}_fU"]]
        return ok

    def simulate(self, Mw, Ztor, Rrup, Vs30, Fm, n: int = 10, conditions: dict | None = None,
                 match_target: bool = False, dt: float = 0.005, seed=None) -> Simulation:
        """n three-component ground motions for one scenario, each from its own output sample.

        conditions   : targets such as {'M_SA_1': 0.5} (g for PGA and SA, cm/s for PGV).
        match_target : with targets, select motions whose own PGA, PGV or SA match the targets:
                       one target -> simulation-consistent conditioning (accept within +/-10%),
                       several targets -> best of 30 white-noise realizations per sample.
        All motions have the same length (zero padding at the end)."""
        rng = np.random.default_rng(seed)
        X, _ = self._features(Mw, Ztor, Rrup, Vs30, Fm)
        if X.shape[0] != 1:
            raise ValueError("simulate() takes one scenario (scalar inputs).")
        mu = self._median_ln(X)
        n = int(n)
        if not conditions or not match_target:
            mean, cov = self._conditional(mu, conditions)
            ln = self._draw(mean[0], cov, n, rng)
            return simulate_motions(np.exp(ln), self.outputs, dt, rng)
        f, x = self._targets(conditions)
        if f.size == 1:
            return self._consistent(mu[0], self.outputs[f[0]], float(np.exp(x[0])), n, dt, rng)
        mean, cov = self._conditional(mu, conditions)
        ln = self._draw(mean[0], cov, n, rng)
        return simulate_motions(np.exp(ln), self.outputs, dt, rng, targets=dict(zip(
            [self.outputs[j] for j in f], np.exp(x))), n_screen=30)

    def _consistent(self, mu, name, target, n, dt, rng, tol=np.log(1.10), max_proposals=20_000):
        """Simulation-consistent conditioning: draw unconditional samples and white noise, keep a motion
        when its own value of the target quantity is within +/-10% of the target. Stops early when the
        acceptance rate after 2000 trials shows that n motions need more than max_proposals trials."""
        comp = name[0]
        kept, n_prop = [], 0
        while len(kept) < n:
            if n_prop >= max_proposals or (n_prop >= 2000 and len(kept) * max_proposals < n * n_prop):
                raise RuntimeError(f"Only {len(kept)} of {n} motions matched the target after {n_prop} trials. "
                                   "The target is far from this scenario; use match_target=False.")
            for row in np.exp(self._draw(mu, self.cov, 500, rng)):
                n_prop += 1
                seed = int(rng.integers(2**63 - 1))
                acc = component_motion(row, self.outputs, comp, dt, seed)
                if abs(np.log(motion_value(acc, dt, name)) - np.log(target)) <= tol:
                    kept.append((row, seed))
                    if len(kept) == n:
                        break
        params = np.array([k[0] for k in kept])
        return simulate_motions(params, self.outputs, dt, rng, fixed_seeds={comp: [k[1] for k in kept]})
