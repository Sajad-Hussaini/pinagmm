"""Simulation helpers for the Revision-1 analyses.
Every parameter sample and every principal component uses an INDEPENDENT white-noise sequence."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sgsim import StochasticModel

BASE = Path(__file__).resolve().parents[2]
FINAL = BASE / "R1_results" / "final"
import Setup as stp  # noqa: E402  (local copy in Revision1)

PERIODS = np.array(stp.periods)                     # 15 periods used in the model
IM_PERIODS = np.r_[0.01, PERIODS]                   # PGA treated as SA(0.01 s) for plotting
YV = list(stp.yvars)
COMPS = ["M", "I", "V"]
DT = 0.005


class Model:
    def __init__(self, model_path=None):
        self.model = joblib.load(model_path or FINAL / "ensemble.joblib")
        self.pre = joblib.load(FINAL / "preprocessor_x.joblib")
        self.sy = joblib.load(FINAL / "scaler_y.joblib")
        cov = self.model.marginal_cov()
        self.S = cov.value if hasattr(cov, "value") else cov            # total covariance (scaled space)
        self.G = [g.value for g in self.model.G]
        self.R = self.model.R.value
        sc = self.sy.scale_
        self.S_ln = self.S * np.outer(sc, sc)                            # total covariance (ln space)

    def scen_df(self, mw, ztor, rrup, vs30, fm):
        return pd.DataFrame({"Earthquake Magnitude": np.atleast_1d(mw).astype(float),
                             "Depth to Top Of Fault Rupture Model": np.atleast_1d(ztor).astype(float),
                             "ClstD (km)": np.atleast_1d(rrup).astype(float),
                             "Vs30 (m/s) selected for analysis": np.atleast_1d(vs30).astype(float),
                             "Mechanism Based on Rake Angle": np.atleast_1d(fm).astype(str)})

    def mu_ln(self, df):
        """Median prediction in ln space (rows = scenarios)."""
        p = self.model.predict(self.pre.transform(df))
        p = p.value if hasattr(p, "value") else p
        return self.sy.inverse_transform(np.atleast_2d(p))

    def sample_ln(self, mu_ln, n, rng):
        return rng.multivariate_normal(mu_ln, self.S_ln, size=n)

    def conditional_ln(self, mu_ln, cond: dict, S_ln=None):
        """Exact MVN conditioning in ln space. cond = {index: ln target}."""
        S = self.S_ln if S_ln is None else S_ln
        f = np.array(list(cond.keys()))
        x = np.array(list(cond.values()))
        r = np.setdiff1d(np.arange(len(mu_ln)), f)
        Sff, Srf = S[np.ix_(f, f)], S[np.ix_(r, f)]
        mu_c = mu_ln[r] + Srf @ np.linalg.solve(Sff, x - mu_ln[f])
        S_c = S[np.ix_(r, r)] - Srf @ np.linalg.solve(Sff, Srf.T)
        return f, r, mu_c, 0.5 * (S_c + S_c.T)

    def sample_conditional_ln(self, mu_ln, cond, n, rng, S_ln=None):
        f, r, mu_c, S_c = self.conditional_ln(mu_ln, cond, S_ln)
        out = np.empty((n, len(mu_ln)))
        out[:, f] = np.array(list(cond.values()))
        out[:, r] = rng.multivariate_normal(mu_c, S_c, size=n)
        return out


def comp_params(phys, comp, dt=DT, stats=None):
    """Map a physical response vector to sgsim parameters of one component (as in
    Sampling_newsgsim.extract_components, incl. the same clipping of the shape ratios)."""
    g = lambda k: float(phys[YV.index(f"{comp}_{k}")])
    D = g("q_duration")
    cr = np.clip(g("q_centroid") / D, 0.05, 0.9)
    sr = np.clip(g("q_spread") / D, 0.01, 0.45)
    # admissibility of the Beta envelope (alpha, beta > 1, i.e. unimodal, vanishing at both ends)
    vmin = 1.0 / min(cr, 1 - cr) + 1e-6
    v = cr * (1 - cr) / sr ** 2 - 1
    if stats is not None:
        stats["n"] = stats.get("n", 0) + 1
        stats["clip_c"] = stats.get("clip_c", 0) + int(cr != g("q_centroid") / D)
        stats["clip_s"] = stats.get("clip_s", 0) + int(sr != g("q_spread") / D)
        stats["adm"] = stats.get("adm", 0) + int(v < vmin)
    if v < vmin:
        sr = np.sqrt(cr * (1 - cr) / (1 + vmin))
    return dict(q_type="BetaCentroidSpread", time_shift=0.0, q_centroid=cr, q_spread=sr,
                q_energy=g("q_energy"), q_duration=D, wu_type="Constant", wu_value=g("wu_value"),
                wl_type="Constant", wl_value=g("wl_value"), zu_type="Constant", zu_value=0.707,
                zl_type="Constant", zl_value=1.0, npts=int(1.2 * np.ceil(D / dt)), dt=float(dt))


def simulate(params, seed, n=1):
    """Numerically equivalent to StochasticModel.from_dict(params).simulate(n, seed=seed) for the
    stationary (constant) filter used in this study, but evaluated with an FFT instead of the generic
    time-varying-filter double loop (identical white noise, identical result up to round-off)."""
    from scipy.fft import rfft, irfft
    from sgsim import GroundMotion
    mdl = StochasticModel.from_dict(params)
    npts, dt = mdl.npts, mdl.dt
    rng = np.random.default_rng(int(seed))
    wn = rng.standard_normal((int(n), npts))
    nsim = int(2 ** np.ceil(np.log2(2 * npts)))
    w = 2 * np.pi * np.fft.rfftfreq(nsim, dt)
    wu, zu = 2 * np.pi * mdl.wu[0], mdl.zu[0]
    wl, zl = 2 * np.pi * mdl.wl[0], mdl.zl[0]
    H = -w ** 2 / (((wl ** 2 - w ** 2) + 2j * zl * wl * w) * ((wu ** 2 - w ** 2) + 2j * zu * wu * w))
    scale = (mdl.q / np.sqrt(mdl._variance)) * np.sqrt(2 * np.pi / dt)
    fourier = H * rfft(wn * scale, n=nsim, axis=-1)
    ac = irfft(fourier, axis=-1)[..., :npts]
    gm = GroundMotion(dt, ac)
    return gm


def pad_to_length(gm, npts):
    """Append zeros so that a simulated component has npts samples (the motion is zero after D).
    Gives the three components a common length for plotting or for three-dimensional analysis;
    not used in the analyses, so it does not change any result."""
    from sgsim import GroundMotion
    ac = np.atleast_2d(gm.ac)
    ac = np.pad(ac, ((0, 0), (0, int(npts) - ac.shape[1])))
    return GroundMotion(gm.dt, ac if ac.shape[0] > 1 else ac[0])


def simulate_sgsim(params, seed, n=1):
    """Reference implementation (sgsim)."""
    return StochasticModel.from_dict(params).simulate(n=n, seed=int(seed))


def sim_sa(params, seed, periods=PERIODS, n=1):
    gm = simulate(params, seed, n)
    _, _, sa = gm.response_spectra(periods)
    pga = np.abs(np.atleast_2d(gm.ac)).max(axis=1)
    return np.atleast_2d(sa), pga, gm


def ims_from_phys(phys_ln, comp):
    """NAM-predicted ln IMs (PGA + 15 SA) of one component from an ln response vector."""
    idx = [YV.index(f"{comp}_Sa_0")] + [YV.index(f"{comp}_Sa_{p:g}") for p in PERIODS]
    return phys_ln[..., idx]


def pair_rotd50(gm1, gm2, periods=PERIODS, zeta=0.05):
    """RotD50 spectral acceleration of two orthogonal horizontal components (zero-padded to equal
    length). Pseudo-spectral acceleration from the rotated oscillator displacement."""
    from sgsim.motion import signal
    a1, a2 = np.atleast_2d(gm1.ac)[0], np.atleast_2d(gm2.ac)[0]
    n = max(a1.size, a2.size)
    rec = np.vstack([np.pad(a1, (0, n - a1.size)), np.pad(a2, (0, n - a2.size))])
    d = signal.sdof_response(gm1.dt, rec, np.asarray(periods), zeta=zeta)[0]   # (2, npts, nper)
    ang = np.radians(np.arange(0, 180, 1.0))
    peaks = np.array([np.abs(d[0] * np.cos(t) - d[1] * np.sin(t)).max(axis=0) for t in ang])  # (180, nper)
    w2 = (2 * np.pi / np.asarray(periods)) ** 2
    sd50 = np.percentile(peaks, 50, axis=0)
    # consistency check: same units as response_spectra (sa in g, sd in cm)
    return sd50 * w2            # pseudo-SA in g (input acceleration in g)
