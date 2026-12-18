"""Figure 2: fit of the reduced stochastic model to the major component of one record of the dataset.
Needs the NGA-West2 waveform file used for the parameter inversion (HDF5).

Usage:  python figs_example.py   (record RSN 984; waveforms in Dataset/NGA-FullDatabase.h5)
Prints the record identification and the fitted parameters for the caption of Figure 2."""

import sys
import h5py
import matplotlib.pyplot as plt
from sgsim import ModelInverter, GroundMotion, Functions, Signal
import R1_common as C
from Style import rc_config, cm, FW, save, panel

FIT_RANGE = (
    0.001,
    0.999,
)  # energy window: use the same values as in the parameter inversion (Data_inversion.py)
VERTICAL = ("UP", "Z", "DWN", "V", "DN", "V1", "VER", "UD", "XX", "VT", "ZU")


def major_component(h5_path, rsn):
    """Rotate the two horizontal components to the principal axes and return the major one."""
    with h5py.File(h5_path, "r") as f:
        keys = [k for k in f if int(k.split("_")[0].replace("RSN", "")) == rsn]
        hor = [
            GroundMotion.from_array(dt=round(f[k].attrs["dt"], 3), ac=f[k][:], unit="g")
            for k in keys
            if not k.split("_")[-1].upper().endswith(VERTICAL)
        ]
    n = min(m.npts for m in hor)
    h1, h2 = (m.trim_by_index(0, n) for m in hor)
    a1, a2 = Signal.rotate(h1.ac, h2.ac, Signal.principal_angle(h1.ac, h2.ac))
    return max(
        [GroundMotion(h1.dt, a1), GroundMotion(h1.dt, a2)], key=lambda m: m.ce[-1]
    )


def horizontal_components(h5_path, rsn):
    """Return the two horizontal components of the record as recorded (no rotation, no trimming).
    The HDF5 data are in g; unit="cm/s2" means no conversion, so everything stays in g
    (unit="g" would convert to cm/s2), as with GroundMotion.from_file(fmt="nga") on the AT2 files."""
    with h5py.File(h5_path, "r") as f:
        keys = [k for k in f if int(k.split("_")[0].replace("RSN", "")) == rsn]
        hor = [
            GroundMotion.from_array(
                dt=round(f[k].attrs["dt"], 3), ac=f[k][:], unit="cm/s2"
            )
            for k in keys
            if not k.split("_")[-1].upper().endswith(VERTICAL)
        ]
    return hor[0], hor[1]


def fit(gm):
    ig = {
        "upper_frequency": [10.0],
        "upper_damping": [0.707],
        "lower_frequency": [0.3],
        "lower_damping": [1.0],
    }
    bs = {
        "upper_frequency": [(0.1, 40.0)],
        "upper_damping": [(0.707, 0.707)],
        "lower_frequency": [(0.01, 0.99)],
        "lower_damping": [(1.0, 1.0)],
    }
    return ModelInverter(
        ground_motion=gm,
        modulating=Functions.BetaCentroidSpread(),
        upper_frequency=Functions.Constant(),
        upper_damping=Functions.Constant(),
        lower_frequency=Functions.Constant(),
        lower_damping=Functions.Constant(),
    ).fit(fit_range=FIT_RANGE, initial_guess=ig, bounds=bs)


def figure(gm, model):
    p = model.params
    t0, d = p["time_shift"], p["q_duration"]
    c, s = p["q_centroid"] * d + t0, p["q_spread"] * d
    with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 5 * cm)}):
        fig, axes = plt.subplots(1, 3)
        ax = axes[0]
        ax.plot(gm.t, gm.ac, color="tab:blue", lw=0.4, label="Recorded motion")
        ax.plot(
            model.t,
            model.q,
            "--",
            color="tab:red",
            lw=1.0,
            label="Fitted stochastic model",
        )
        ax.plot(model.t, -model.q, "--", color="tab:red", lw=1.0)
        ax.axvspan(c - s, c + s, color="0.85", lw=0, zorder=0)
        for x, lab in [(c, "$C$"), (d + t0, "$D$")]:
            ax.axvline(x, color="k", lw=0.5, ls=":")
            ax.text(
                x,
                1.0,
                lab,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
            )
        ax.text(c, 0.04, r"$C \pm S$", transform=ax.get_xaxis_transform(), ha="center")
        ax.set_xlim(0, d + t0 + 1)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Acceleration (g)")
        ax = axes[1]
        ax.plot(gm.t, gm.ce, color="tab:blue")
        ax.plot(model.t, model.ce, "--", color="tab:red", lw=1.0)
        ax.axhline(gm.ce[-1], color="k", lw=0.5, ls=":")
        ax.text(1.0, gm.ce[-1], " $E$", transform=ax.get_yaxis_transform(), va="center")
        ax.set_xlim(0, d + t0 + 1)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(r"Cumulative energy ($g^2\cdot s$)")
        ax = axes[2]
        ax.loglog(gm.freq, gm.fas, color="tab:blue", lw=0.4)
        ax.loglog(
            gm.freq, model.fas, "--", color="tab:red", lw=1.0
        )  # model.freq is rad/s, gm.freq is Hz
        for f, lab in [(p["wl_value"], "$f_L$"), (p["wu_value"], "$f_U$")]:
            ax.axvline(f, color="k", lw=0.5, ls=":")
            ax.text(
                f,
                1.0,
                lab,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
            )
        ax.set_xlim(0.05, 30)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(r"FAS ($g\cdot s$)")
        for k, ax in enumerate(axes):
            panel(ax, "abc"[k], x=0.03, y=0.97)
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2
        )
        save(fig, "Figure_02")


if __name__ == "__main__":
    # h5_path, rsn = sys.argv[1], int(sys.argv[2])
    h5_path, rsn = (
        str(C.BASE / "Dataset" / "NGA-FullDatabase.h5"),
        984,  # This is the RSN of the record used for Figure 2 in the paper
    )
    # gm = major_component(h5_path, rsn)
    gm, gm_next = horizontal_components(
        h5_path, rsn
    )  # this is the right component of the record used for Figure 2 in the paper
    model = fit(gm)
    figure(gm, model)
    # df = C.load_full_data()
    # r = df[df["Record Sequence Number"] == rsn].iloc[0]
    p = model.params
    # print(
    #     f"RSN {rsn}: {r['Earthquake Name']}, station {r['Station Name']}, Mw {r['Earthquake Magnitude']}, Rrup {r['ClstD (km)']} km"
    # )
    print(
        f"E = {gm.ce[-1]:.4g} g2s, D = {p['q_duration']:.2f} s, C = {p['q_centroid'] * p['q_duration']:.2f} s, "
        f"S = {p['q_spread'] * p['q_duration']:.2f} s, fL = {p['wl_value']:.2f} Hz, fU = {p['wu_value']:.2f} Hz t0 = {p['time_shift']:.2f} s"
    )
