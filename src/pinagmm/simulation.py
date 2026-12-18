"""Stochastic simulation of three-component motions from PINAGMM outputs (sgsim, stationary filter)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import irfft, rfft
from sgsim import GroundMotion, StochasticModel

from . import names


def component_params(row, outputs, comp, dt):
    """sgsim parameters of one component. The centroid and spread ratios are limited to 0.05 to 0.9 and
    0.01 to 0.45, and the spread is reduced if needed so that the Beta envelope is unimodal and vanishes
    at both ends. The motion length is 1.2 D."""
    g = lambda q: float(row[outputs.index(f"{comp}_{q}")])
    D = g("D")
    cr = np.clip(g("C") / D, 0.05, 0.9)
    sr = np.clip(g("S") / D, 0.01, 0.45)
    vmin = 1.0 / min(cr, 1 - cr) + 1e-6
    if cr * (1 - cr) / sr ** 2 - 1 < vmin:
        sr = np.sqrt(cr * (1 - cr) / (1 + vmin))
    return dict(q_type="BetaCentroidSpread", time_shift=0.0, q_centroid=cr, q_spread=sr, q_energy=g("E"),
                q_duration=D, wu_type="Constant", wu_value=g("fU"), wl_type="Constant", wl_value=g("fL"),
                zu_type="Constant", zu_value=0.707, zl_type="Constant", zl_value=1.0,
                npts=int(1.2 * np.ceil(D / dt)), dt=float(dt))


def _simulate(params, seed, n=1):
    """Acceleration (n, npts) in g. Same result as sgsim StochasticModel.simulate(n, seed=seed) for the
    constant filter used here, computed with one FFT."""
    mdl = StochasticModel.from_dict(params)
    npts, dt = mdl.npts, mdl.dt
    wn = np.random.default_rng(int(seed)).standard_normal((int(n), npts))
    nfft = int(2 ** np.ceil(np.log2(2 * npts)))
    w = 2 * np.pi * np.fft.rfftfreq(nfft, dt)
    wu, zu, wl, zl = 2 * np.pi * mdl.wu[0], mdl.zu[0], 2 * np.pi * mdl.wl[0], mdl.zl[0]
    H = -w ** 2 / (((wl ** 2 - w ** 2) + 2j * zl * wl * w) * ((wu ** 2 - w ** 2) + 2j * zu * wu * w))
    scale = (mdl.q / np.sqrt(mdl._variance)) * np.sqrt(2 * np.pi / dt)
    return irfft(H * rfft(wn * scale, n=nfft, axis=-1), axis=-1)[..., :npts]


def component_motion(row, outputs, comp, dt, seed, n=1):
    acc = _simulate(component_params(row, outputs, comp, dt), seed, n)
    return acc[0] if n == 1 else acc


def motion_value(acc, dt, name):
    """PGA (g), PGV (cm/s) or SA (g) of one or more accelerations in g (last axis = time)."""
    q = names.quantity(name)
    if q == "PGA":
        return np.abs(acc).max(axis=-1)
    if q == "PGV":
        return np.abs(GroundMotion(dt, acc * names.G).vel).max(axis=-1)
    sa = GroundMotion(dt, acc).response_spectra(np.array([float(name.split("_")[2])]))[2]
    return np.asarray(sa)[..., 0]


def simulate_motions(params, outputs, dt, rng, targets=None, n_screen=30, fixed_seeds=None):
    """One motion per parameter row; independent white noise for every row and component.
    targets: {name: value}; for components with targets the best of n_screen realizations is kept."""
    targets = targets or {}
    rows = []
    for i, row in enumerate(params):
        comps = []
        for comp in names.COMPONENTS:
            seed = fixed_seeds[comp][i] if fixed_seeds and comp in fixed_seeds else int(rng.integers(2**63 - 1))
            tc = {k: v for k, v in targets.items() if k[0] == comp}
            if not tc:
                comps.append(component_motion(row, outputs, comp, dt, seed))
                continue
            acc = component_motion(row, outputs, comp, dt, seed, n=n_screen)
            mis = np.mean([(np.log(motion_value(acc, dt, k)) - np.log(v)) ** 2 for k, v in tc.items()], axis=0)
            comps.append(acc[int(np.argmin(mis))])
        rows.append(comps)
    npts = max(a.size for r in rows for a in r)
    acc = np.zeros((len(rows), 3, npts))
    for i, r in enumerate(rows):
        for c, a in enumerate(r):
            acc[i, c, :a.size] = a
    return Simulation(dt=float(dt), acc=acc, params=pd.DataFrame(params, columns=outputs))


@dataclass
class Simulation:
    """Simulated motions. acc has shape (n, 3, npts) in g; the components are M, I, V; all motions have
    the same length. params holds the output values used for each motion (same units as predict())."""
    dt: float
    acc: np.ndarray
    params: pd.DataFrame

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.acc.shape[-1]) * self.dt

    def motion(self, i: int, comp: str) -> GroundMotion:
        """sgsim GroundMotion of motion i and component 'M', 'I' or 'V' (acceleration in cm/s2)."""
        return GroundMotion(self.dt, self.acc[i, names.COMPONENTS.index(comp)] * names.G)

    def spectra(self, periods=names.PERIODS) -> np.ndarray:
        """5%-damped SA (g) with shape (n, 3, len(periods))."""
        p = np.atleast_1d(np.asarray(periods, dtype=float))
        sa = GroundMotion(self.dt, self.acc.reshape(-1, self.acc.shape[-1])).response_spectra(p)[2]
        return np.asarray(sa).reshape(self.acc.shape[0], 3, p.size)

    def save(self, folder) -> Path:
        """Write params.csv and one file per motion (motion_001.csv, ...) with time (s) and M, I, V (g)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        p = self.params.set_axis(np.arange(1, len(self.params) + 1))
        p.to_csv(folder / "params.csv", index_label="motion", float_format="%.6g")
        for i in range(self.acc.shape[0]):
            df = pd.DataFrame({"time_s": self.t, **{f"{c}_g": self.acc[i, k] for k, c in enumerate(names.COMPONENTS)}})
            df.to_csv(folder / f"motion_{i + 1:03d}.csv", index=False, float_format="%.7g")
        return folder
