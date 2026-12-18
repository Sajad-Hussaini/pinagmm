"""Bilinear (kinematic-hardening) SDOF oscillator, Newmark average-acceleration with Newton-Raphson iterations."""
import numpy as np
from numba import njit

G = 980.665  # cm/s2 per g


@njit(cache=True)
def bilinear_response(ag, dt, T, zeta, fy, alpha):
    """ag: ground acceleration (cm/s2); fy: yield force per unit mass (cm/s2); returns peak |u| (cm)."""
    m = 1.0
    w = 2 * np.pi / T
    k0 = m * w * w
    c = 2 * zeta * m * w
    uy = fy / k0
    n = ag.size
    u = 0.0; v = 0.0
    fs = 0.0
    a = -ag[0] - c * v / m - fs / m
    gam, bet = 0.5, 0.25
    umax = 0.0
    for i in range(n - 1):
        p1 = -m * ag[i + 1]
        u1 = u
        fs1 = fs
        kt = k0
        # Newton iterations on u_{i+1}
        for it in range(30):
            v1 = gam / (bet * dt) * (u1 - u) + (1 - gam / bet) * v + dt * (1 - gam / (2 * bet)) * a
            a1 = 1 / (bet * dt * dt) * (u1 - u) - v / (bet * dt) - (1 / (2 * bet) - 1) * a
            # bilinear kinematic hardening return mapping from committed state (u, fs)
            ftrial = fs + k0 * (u1 - u)
            fb_up = alpha * k0 * u1 + (1 - alpha) * fy
            fb_lo = alpha * k0 * u1 - (1 - alpha) * fy
            if ftrial > fb_up:
                fs1 = fb_up; kt = alpha * k0
            elif ftrial < fb_lo:
                fs1 = fb_lo; kt = alpha * k0
            else:
                fs1 = ftrial; kt = k0
            r = p1 - m * a1 - c * v1 - fs1
            keff = kt + gam * c / (bet * dt) + m / (bet * dt * dt)
            du = r / keff
            u1 += du
            if abs(du) < 1e-10 * max(1.0, abs(u1)):
                break
        v1 = gam / (bet * dt) * (u1 - u) + (1 - gam / bet) * v + dt * (1 - gam / (2 * bet)) * a
        a1 = 1 / (bet * dt * dt) * (u1 - u) - v / (bet * dt) - (1 / (2 * bet) - 1) * a
        ftrial = fs + k0 * (u1 - u)
        fb_up = alpha * k0 * u1 + (1 - alpha) * fy
        fb_lo = alpha * k0 * u1 - (1 - alpha) * fy
        if ftrial > fb_up:
            fs1 = fb_up
        elif ftrial < fb_lo:
            fs1 = fb_lo
        else:
            fs1 = ftrial
        u, v, a, fs = u1, v1, a1, fs1
        if abs(u) > umax:
            umax = abs(u)
    return umax


def elastic_peak(ag, dt, T, zeta=0.05):
    return bilinear_response(ag, dt, T, zeta, 1e12, 1.0)


if __name__ == "__main__":
    # verification against sgsim linear spectrum
    from sgsim.motion import signal
    rng = np.random.default_rng(0)
    ag = rng.standard_normal(4000) * 0.1 * np.hanning(4000)          # g
    for T in [0.2, 1.0, 2.0]:
        sd = elastic_peak(ag * G, 0.005, T)
        _, _, sa = signal.response_spectra(0.005, ag, np.array([T]))
        print(T, sd * (2 * np.pi / T) ** 2 / G / sa[0])
    # EPP sanity: very large fy -> same as elastic; fy small -> ductility >1
    T = 1.0; sd = elastic_peak(ag * G, 0.005, T); fe = sd * (2 * np.pi / T) ** 2
    for R in [1, 2, 4]:
        um = bilinear_response(ag * G, 0.005, T, 0.05, fe / R, 0.03)
        print("R", R, "mu", um / (fe / R / (2 * np.pi / T) ** 2), "CR", um / sd)
