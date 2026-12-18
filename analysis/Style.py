"""Common figure style: all figures are 15.5 cm wide (manuscript text width), 900 dpi PNG, 7-8 pt fonts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cm = 1 / 2.54
FW = 15.5 * cm         # figure width
DPI = 900
OUTF = Path(__file__).resolve().parents[2] / "R1_results" / "figs"
OUTF.mkdir(parents=True, exist_ok=True)

rc_config = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "DejaVu Sans",
    "mathtext.it": "DejaVu Sans",
    "mathtext.bf": "DejaVu Sans:bold",
    "mathtext.sf": "DejaVu Sans",
    "mathtext.cal": "DejaVu Sans",
    "mathtext.tt": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 0.8,
    "lines.markersize": 3,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.linewidth": 0.2,
    "patch.linewidth": 0.6,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "figure.figsize": (FW, 8 * cm),
    "figure.constrained_layout.use": True,
}
plt.rcParams.update(rc_config)


def panel(ax, k, x=0.01, y=0.99):
    """Bold panel label (a), (b), ... in the upper-left corner."""
    ax.text(x, y, f"({k})", transform=ax.transAxes, va="top", ha="left", fontweight="bold")


def save(fig, name):
    """Save at the exact figure size (no cropping)."""
    fig.savefig(OUTF / f"{name}.png")
    plt.close(fig)
