"""Figure 1: distribution of the dataset over the predictors (histograms and Mw-Rrup scatter by mechanism)."""
import numpy as np
import matplotlib.pyplot as plt
import R1_common as C
from Style import rc_config, cm, FW, save, panel

df = C.load_full_data()
MECH = {"0": ("Strike-slip", "tab:blue"), "2": ("Reverse", "tab:green"), "3": ("Reverse-oblique", "tab:orange"),
        "1": ("Normal", "tab:red"), "4": ("Normal-oblique", "tab:purple")}
HIST = [("Earthquake Magnitude", r"$M_w$", np.arange(4.5, 7.76, 0.25)),
        ("ClstD (km)", r"$R_{rup}$ (km)", np.arange(0, 301, 20)),
        ("Vs30 (m/s) selected for analysis", r"$V_{S30}$ (m/s)", np.arange(150, 851, 50)),
        ("Depth to Top Of Fault Rupture Model", r"$Z_{tor}$ (km)", np.arange(0, 15.1, 1))]

with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 8 * cm)}):
    fig, axd = plt.subplot_mosaic([["a", "b", "c"], ["d", "e", "e"]])
    for k, (col, lab, bins) in zip("abcd", HIST):
        ax = axd[k]
        ax.hist(df[col].astype(float), bins=bins, color="tab:blue", edgecolor="k", lw=0.4)
        ax.set_xlabel(lab); ax.set_ylabel("Number of records"); ax.grid(axis="y")
        panel(ax, k, x=0.86)
    ax = axd["e"]
    for code, (lab, colr) in MECH.items():
        m = df["Mechanism Based on Rake Angle"] == code
        ax.scatter(df.loc[m, "ClstD (km)"], df.loc[m, "Earthquake Magnitude"], s=5, color=colr, ec="k", lw=0.2, label=lab)
    ax.set_xscale("log"); ax.set_xlabel(r"$R_{rup}$ (km)"); ax.set_ylabel(r"$M_w$"); ax.set_ylim(4.4, 8.0); ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.5)
    panel(ax, "e")
    save(fig, "Figure_01")
print("ok")
