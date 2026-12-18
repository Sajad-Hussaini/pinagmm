"""Figure 3: architecture of the physics-constrained NAM, (a) one subnetwork and (b) the NAM of one response group.
Notation as in Section 3.1.1: Eq. (5) y = b0 + sum_{i=1..5} f_i(x_i) + f(Mw, Rrup), softplus w* = ln(1 + e^w)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from Style import rc_config, cm, FW, save

MONO, FREE, GREY = "#c0392b", "#1f5fa8", "0.4"


def box(ax, x, y, w, h, text, ec="k", fs=7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                ec=ec, fc="white", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=ec)


def arrow(ax, x0, y0, x1, y1, col="k"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=7))


def node(ax, x, y, text):
    ax.add_patch(Circle((x, y), 2.4, ec="k", fc="white", lw=0.8))
    ax.text(x, y, text, ha="center", va="center")


with plt.rc_context(rc={**rc_config, "figure.figsize": (FW, 7.5 * cm), "figure.constrained_layout.use": False}):
    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 155); ax.set_ylim(0, 75); ax.axis("off")

    # ---------------- (a) one subnetwork f_i(x_i)
    ax.add_patch(FancyBboxPatch((1, 1), 47, 73, boxstyle="round,pad=0,rounding_size=2", ec=GREY, fc="none", lw=0.6, ls="--"))
    ax.text(3, 72.5, "(a)", fontweight="bold", va="top")
    box(ax, 24.5, 65, 12, 5, "Input $x_i$")
    box(ax, 12.5, 49, 19, 7, "Linear path\n$w^* x_i$, no bias", fs=6.5, ec=FREE)
    ax.text(12.5, 44.3, "nonmonotonic only", ha="center", va="top", fontsize=6, color=FREE)
    box(ax, 36.5, 51, 19, 9, "Nonlinear path\n3 Tanh units\n($w^*$, $b$)", fs=6.5)
    box(ax, 36.5, 36, 19, 6, "Linear\n($w^*$, no bias)", fs=6.5)
    arrow(ax, 22, 62.2, 13.5, 52.8); arrow(ax, 27, 62.2, 35.5, 55.8)
    arrow(ax, 36.5, 46.2, 36.5, 39.3)
    node(ax, 24.5, 24, r"$\Sigma$")
    arrow(ax, 12.5, 40.5, 22.6, 25.8); arrow(ax, 36.5, 32.7, 26.4, 25.8)
    arrow(ax, 24.5, 21.4, 24.5, 17.5)
    ax.text(24.5, 15.5, "$f_i(x_i)$", ha="center", va="top")
    ax.text(4, 6, "Monotonic: $w^* = \\mathrm{softplus}(w)$\nNonmonotonic: $w^* = w$", fontsize=6.5, va="center")

    # ---------------- (b) NAM of one response group, Eq. (5)
    ax.text(52, 72.5, "(b)", fontweight="bold", va="top")
    inputs = [("$M_w$", MONO), ("$R_{rup}$", MONO), ("$Z_{tor}$", FREE), ("$V_{S30}$", FREE), ("$F_m$", FREE), ("$M_w$, $R_{rup}$", MONO)]
    subs = ["$f(M_w)$", "$f(R_{rup})$", "$f(Z_{tor})$", "$f(V_{S30})$", "$f(F_m)$", "$f(M_w, R_{rup})$"]
    xs = [63 + 16.6 * k for k in range(6)]
    for x, (t, c), s in zip(xs, inputs, subs):
        box(ax, x, 64, 13.5, 5, t, ec=c)
        box(ax, x, 51, 13.5, 5, s, ec=c, fs=6.5)
        arrow(ax, x, 61.4, x, 53.8, col=c)
        ax.plot([x, x], [48.4, 43], color="k", lw=0.7)
    ax.plot([xs[0], xs[-1]], [43, 43], color="k", lw=0.7)
    xc = (xs[0] + xs[-1]) / 2
    node(ax, xc, 35, r"$\Sigma$")
    arrow(ax, xc, 43, xc, 37.6)
    box(ax, xc - 22, 35, 13, 5, "$\\beta_0$"); arrow(ax, xc - 15.3, 35, xc - 2.6, 35)
    box(ax, xc + 22, 35, 13, 5, "$y$"); arrow(ax, xc + 2.6, 35, xc + 15.3, 35)
    ax.text(62, 72.5, "monotonic", color=MONO, va="top", fontsize=6.5)
    ax.text(78, 72.5, "nonmonotonic", color=FREE, va="top", fontsize=6.5)

    # ---------------- the four response groups (Table 2), one NAM each
    ax.text(54, 24, "One NAM for each response group:", va="center", fontsize=7)
    groups = ["$E$, PGA, PGV, SA\n(54 responses)", "$D$, $C$, $S$\n(9 responses)", "$f_L$\n(3 responses)", "$f_U$\n(3 responses)"]
    gx = [68, 96, 119, 140]; gw = [25, 20, 17, 17]
    for x, w, t in zip(gx, gw, groups):
        box(ax, x, 14, w, 7.5, t, fs=6.5)
    save(fig, "Figure_03")
print("ok")
