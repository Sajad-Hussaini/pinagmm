"""Plotly figures of the PINAGMM GUI."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import names

COLORS = {"M": "#4f46e5", "I": "#e16b16", "V": "#059669"}
FAINT = {"M": "rgba(79,70,229,0.25)", "I": "rgba(225,107,22,0.25)", "V": "rgba(5,150,105,0.25)"}
PGA_T = 0.01  # PGA is plotted at this period
MAX_SHOWN = 10  # time series shown in the plot
X_TICKS = (0.01, 0.03, 0.1, 0.3, 1, 3)
LAYOUT = dict(template="plotly_white", font=dict(size=12), margin=dict(l=70, r=20, t=80, b=50),
              legend=dict(orientation="h", yanchor="bottom", y=1.09, x=0))


def empty(message):
    fig = go.Figure()
    fig.update_layout(template="plotly_white", xaxis=dict(visible=False), yaxis=dict(visible=False),
                      annotations=[dict(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                                        showarrow=False, font=dict(size=14, color="#94a3b8"))])
    return fig


def _sa_columns(comp):
    return [f"{comp}_PGA"] + [f"{comp}_SA_{T:g}" for T in names.PERIODS]


def _periods():
    return np.r_[PGA_T, names.PERIODS]


def _add_targets(fig, targets):
    """Stars for the PGA and SA targets in the panel of their component (PGV targets are not plotted)."""
    first = True
    for c, comp in enumerate(names.COMPONENTS, start=1):
        pts = [(PGA_T if names.quantity(k) == "PGA" else float(k.split("_")[2]), v)
               for k, v in targets.items() if k[0] == comp and names.quantity(k) in ("PGA", "SA")]
        if pts:
            x, y = zip(*pts)
            fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Target", showlegend=first,
                                     marker=dict(symbol="star", size=12, color="black")), row=1, col=c)
            first = False


def _log_axes(fig, cols):
    for c in range(1, cols + 1):
        fig.update_xaxes(type="log", title_text="Period (s)", tickvals=X_TICKS, ticktext=[f"{v:g}" for v in X_TICKS],
                         row=1, col=c)
    fig.update_yaxes(type="log", dtick=1)
    fig.update_yaxes(title_text="SA (g)", row=1, col=1)


def _panels():
    return make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                         subplot_titles=[names.COMPONENT_NAMES[c] for c in names.COMPONENTS])


def prediction(pred, std, targets):
    """Median SA (PGA at 0.01 s) with the 16th to 84th percentiles, one panel per component.
    pred: one row of PINAGMM.predict(); std: PINAGMM.std()."""
    fig = _panels()
    T = _periods()
    for c, comp in enumerate(names.COMPONENTS, start=1):
        cols = _sa_columns(comp)
        med, sd = pred[cols].to_numpy(float), std[cols].to_numpy(float)
        first = c == 1
        fig.add_trace(go.Scatter(x=np.r_[T, T[::-1]], y=np.r_[med * np.exp(sd), (med * np.exp(-sd))[::-1]],
                                 fill="toself", fillcolor=FAINT[comp], line=dict(width=0), hoverinfo="skip",
                                 name="16th to 84th percentiles", showlegend=first, legendgroup="band"), row=1, col=c)
        fig.add_trace(go.Scatter(x=T, y=med, mode="lines+markers", name="Median", showlegend=first,
                                 legendgroup="median", line=dict(color=COLORS[comp], width=2), marker=dict(size=5)),
                      row=1, col=c)
    _add_targets(fig, targets)
    _log_axes(fig, 3)
    fig.update_layout(**LAYOUT)
    return fig


def time_series(sim, channel):
    """Three stacked panels (M, I, V); the first motion is bold, the others faint."""
    labels = {"acc": "Acceleration (g)", "vel": "Velocity (cm/s)", "disp": "Displacement (cm)"}
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[names.COMPONENT_NAMES[c] for c in names.COMPONENTS])
    n = min(sim.acc.shape[0], MAX_SHOWN)
    t = sim.t
    for r, comp in enumerate(names.COMPONENTS, start=1):
        for i in reversed(range(n)):
            if channel == "acc":
                y = sim.acc[i, r - 1]
            else:
                gm = sim.motion(i, comp)
                y = gm.vel if channel == "vel" else gm.disp
            line = dict(color=COLORS[comp], width=1.2) if i == 0 else dict(color=FAINT[comp], width=0.8)
            fig.add_trace(go.Scattergl(x=t, y=y, mode="lines", showlegend=False, line=line,
                                       hoverinfo="x+y" if i == 0 else "skip"), row=r, col=1)
        fig.update_yaxes(title_text=labels[channel] if r == 2 else None, row=r, col=1)
    fig.update_layout(**{**LAYOUT, "margin": dict(l=70, r=20, t=30, b=50)})
    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    return fig


def spectra(T, sa, pred, targets):
    """SA of the simulated motions (faint), their median (bold) and the model median (dashed).
    sa: (n, 3, len(T)); pred: one row of PINAGMM.predict()."""
    fig = _panels()
    for c, comp in enumerate(names.COMPONENTS, start=1):
        first = c == 1
        for i in range(sa.shape[0]):
            fig.add_trace(go.Scatter(x=T, y=sa[i, c - 1], mode="lines", line=dict(color=FAINT[comp], width=0.8),
                                     hoverinfo="skip", showlegend=False), row=1, col=c)
        fig.add_trace(go.Scatter(x=T, y=np.median(sa[:, c - 1], axis=0), mode="lines", name="Median of motions",
                                 line=dict(color=COLORS[comp], width=2.2), showlegend=first,
                                 legendgroup="sim"), row=1, col=c)
        fig.add_trace(go.Scatter(x=_periods(), y=pred[_sa_columns(comp)].to_numpy(float), mode="lines",
                                 name="Model median", line=dict(color="black", width=1.5, dash="dash"),
                                 showlegend=first, legendgroup="model"), row=1, col=c)
    _add_targets(fig, targets)
    _log_axes(fig, 3)
    fig.update_layout(**LAYOUT)
    return fig
