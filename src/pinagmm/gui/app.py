"""Local web GUI of PINAGMM (Dash). Start it with the command `pinagmm` or `python -m pinagmm`."""
import io
import tempfile
import threading
import time
import uuid
import webbrowser
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

from .. import __version__, names
from ..model import PINAGMM
from . import plots

GMM = PINAGMM()
RUNS = {}  # simulations of this session, kept in memory (local app)
MAX_N = 100
DT = 0.005  # time step of the simulated motions (s)
MEASURES = list(names.IMS)
SCENARIO = [("Mw", "Mw", 6.5), ("Rrup", "Rrup (km)", 25), ("Vs30", "Vs30 (m/s)", 560), ("Ztor", "Ztor (km)", 1)]


def _label(measure):
    return f"SA({measure[3:]} s)" if measure.startswith("SA") else measure


def _field(label, control):
    return html.Div([html.Label(label), control], className="field")


def sidebar():
    scenario = [_field(text, dcc.Input(id=key, type="number", value=v, step="any", debounce=True))
                for key, text, v in SCENARIO]
    rng = names.DOMAIN
    return html.Div([
        html.H3("Scenario"),
        html.Div(scenario, className="grid2"),
        _field("Fault mechanism", dcc.Dropdown(id="Fm", value=0, clearable=False, options=[
            {"label": v, "value": k} for k, v in names.MECHANISMS.items()])),
        html.Small(f"Recommended range: Mw {rng['Mw'][0]:g} to {rng['Mw'][1]:g}, Rrup {rng['Rrup'][0]:g} to "
                   f"{rng['Rrup'][1]:g} km, Vs30 {rng['Vs30'][0]:g} to {rng['Vs30'][1]:g} m/s, Ztor "
                   f"{rng['Ztor'][0]:g} to {rng['Ztor'][1]:g} km. Normal faulting is not covered.", className="tip"),

        html.H3("Targets (optional)"),
        html.Div([dcc.Dropdown(id="t-comp", value="M", clearable=False,
                               options=[{"label": names.COMPONENT_NAMES[c], "value": c} for c in names.COMPONENTS]),
                  dcc.Dropdown(id="t-measure", value="SA_1", clearable=False,
                               options=[{"label": _label(m), "value": m} for m in MEASURES])], className="grid2"),
        html.Div([dcc.Input(id="t-value", type="number", min=0, step="any", placeholder="Value (g)"),
                  html.Button("Add", id="t-add", className="btn small"),
                  html.Button("Clear", id="t-clear", className="btn small light")], className="row"),
        html.Div(id="t-list", className="targets"),
        html.Small("Targets are PGA or SA in g, or PGV in cm/s, for example from a conditional mean spectrum "
                   "or a uniform hazard spectrum. Prediction and motions are then conditioned on them.",
                   className="tip"),

        html.H3("Simulation"),
        html.Div([_field("Number of motions", dcc.Input(id="n", type="number", value=10, min=1, max=MAX_N, step=1)),
                  _field("Seed (optional)", dcc.Input(id="seed", type="number", step=1))],
                 className="grid2"),
        dcc.Checklist(id="match", options=[{"label": " Match targets in the simulated motions", "value": "yes"}],
                      value=[], className="check"),
        html.Small("One target: keeps motions whose own value is within 10% of the target (slower). "
                   "Several targets: keeps the best of 30 noise realizations per motion.", className="tip"),
        html.Button("Simulate", id="simulate", className="btn wide"),
        dcc.Loading(html.Div(id="status", className="status"), type="dot", color="#4f46e5"),
    ], className="sidebar")


def main_area():
    graph = lambda gid: dcc.Graph(id=gid, config={"displaylogo": False}, className="graph")
    return html.Div(dcc.Tabs([
        dcc.Tab(label="Prediction", id="tab-pred", children=[
            graph("g-pred"),
            html.Div([html.Button("Download CSV", id="dl-pred-btn", className="btn small light"),
                      dcc.Download(id="dl-pred")], className="row right"),
            html.Small("Solid lines: median; bands: 16th to 84th percentiles; stars: targets. PGA is shown at "
                       "0.01 s. With targets, the prediction is conditioned on them.", className="tip"),
            dash_table.DataTable(id="t-pred", merge_duplicate_headers=True,
                                 style_cell={"fontFamily": "Segoe UI, Roboto, Arial, sans-serif", "fontSize": 13,
                                             "padding": "4px 10px", "textAlign": "right"},
                                 style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"}
                                                         for c in ("Quantity", "Unit")],
                                 style_header={"fontWeight": 600, "backgroundColor": "#f1f5f9",
                                               "textAlign": "center"}),
        ]),
        dcc.Tab(label="Time series", id="tab-ts", children=[
            dcc.RadioItems(id="channel", value="acc", inline=True, className="radio", options=[
                {"label": " Acceleration", "value": "acc"}, {"label": " Velocity", "value": "vel"},
                {"label": " Displacement", "value": "disp"}]),
            dcc.Loading(graph("g-ts"), type="dot", color="#4f46e5"),
            html.Small(f"Motion 1 is bold; up to 9 more motions are faint. Time step {DT:g} s. All motions and "
                       "components have the same length (zeros at the end). The ZIP has one CSV file per motion "
                       "(time in s, acceleration in g), the sampled parameters and the scenario.", className="tip"),
            html.Div([html.Button("Download motions (ZIP)", id="dl-zip-btn", className="btn small light"),
                      dcc.Download(id="dl-zip")], className="row right"),
        ]),
        dcc.Tab(label="Spectra", id="tab-sa", children=[
            dcc.Loading(graph("g-sa"), type="dot", color="#4f46e5"),
            html.Small("5%-damped SA of each simulated motion (faint), their median (bold) and the model median "
                       "(dashed).", className="tip"),
            html.Div([html.Button("Download CSV", id="dl-sa-btn", className="btn small light"),
                      dcc.Download(id="dl-sa")], className="row right"),
        ]),
    ]), className="main")


app = Dash(__name__, title="PINAGMM")
app.layout = html.Div([
    html.Div([html.Img(src=app.get_asset_url("logo.png")), html.B("PINAGMM"),
              html.Span("Ground motion model and three-component stochastic simulation"),
              html.Span(f"v{__version__}", className="version")], className="header"),
    html.Div([sidebar(), main_area()], className="body"),
    dcc.Store(id="targets", data={}),
    dcc.Store(id="run"),
])


# ---------------------------------------------------------------------- helpers
def _scenario(Mw, Rrup, Vs30, Ztor, Fm):
    """Checked inputs as a dict, or an error message."""
    values = dict(Mw=Mw, Rrup=Rrup, Vs30=Vs30, Ztor=Ztor)
    for key, v in values.items():
        lo, hi = names.DOMAIN[key]
        if v is None or not lo <= v <= hi:
            return f"{key} must be between {lo:g} and {hi:g}."
    return dict(Fm=Fm, **values)


def _pred_table(pred, std):
    """One row per quantity; median and ln standard deviation of each component."""
    rows = []
    for q in MEASURES + list(names.PARAMS):
        row = {"Quantity": _label(q), "Unit": names.unit(f"M_{q}")}
        for c in names.COMPONENTS:
            row[f"{c} median"] = float(f"{pred[f'{c}_{q}']:.4g}")
            row[f"{c} std (ln)"] = round(float(std[f"{c}_{q}"]), 3)
        rows.append(row)
    cols = [{"name": ["", k], "id": k} for k in ("Quantity", "Unit")]
    cols += [{"name": [names.COMPONENT_NAMES[c], k], "id": f"{c} {k}"} for c in names.COMPONENTS
             for k in ("median", "std (ln)")]
    return rows, cols


# ---------------------------------------------------------------------- callbacks
@app.callback(Output("targets", "data"), Output("t-value", "value"),
              Input("t-add", "n_clicks"), Input("t-clear", "n_clicks"),
              State("t-comp", "value"), State("t-measure", "value"), State("t-value", "value"),
              State("targets", "data"), prevent_initial_call=True)
def edit_targets(_, __, comp, measure, value, targets):
    if ctx.triggered_id == "t-clear":
        return {}, None
    if not value or value <= 0:
        return no_update, no_update
    return {**targets, f"{comp}_{measure}": float(value)}, None


@app.callback(Output("t-value", "placeholder"), Input("t-measure", "value"))
def target_unit(measure):
    return "Value (cm/s)" if measure == "PGV" else "Value (g)"


@app.callback(Output("t-list", "children"), Input("targets", "data"))
def show_targets(targets):
    if not targets:
        return html.Span("No targets", className="muted")
    return [html.Span(f"{names.COMPONENT_NAMES[k[0]]} {_label(k[2:])} = {v:g} {names.unit(k)}", className="chip")
            for k, v in targets.items()]


@app.callback(Output("g-pred", "figure"), Output("t-pred", "data"), Output("t-pred", "columns"),
              Input("Mw", "value"), Input("Rrup", "value"), Input("Vs30", "value"), Input("Ztor", "value"),
              Input("Fm", "value"), Input("targets", "data"))
def predict(Mw, Rrup, Vs30, Ztor, Fm, targets):
    s = _scenario(Mw, Rrup, Vs30, Ztor, Fm)
    if isinstance(s, str):
        return plots.empty(s), [], []
    pred = GMM.predict(**s, conditions=targets)
    std = GMM.std(conditions=targets)
    rows, cols = _pred_table(pred.iloc[0], std)
    return plots.prediction(pred.iloc[0], std, targets), rows, cols


@app.callback(Output("run", "data"), Output("status", "children"), Input("simulate", "n_clicks"),
              State("Mw", "value"), State("Rrup", "value"), State("Vs30", "value"), State("Ztor", "value"),
              State("Fm", "value"), State("targets", "data"), State("n", "value"), State("seed", "value"),
              State("match", "value"), prevent_initial_call=True)
def simulate(_, Mw, Rrup, Vs30, Ztor, Fm, targets, n, seed, match):
    s = _scenario(Mw, Rrup, Vs30, Ztor, Fm)
    if isinstance(s, str):
        return no_update, s
    if not n or not 1 <= n <= MAX_N:
        return no_update, f"Number of motions must be 1 to {MAX_N}."
    seed = int(seed) if seed is not None else int(np.random.default_rng().integers(1_000_000))
    match = bool(match) and bool(targets)
    t0 = time.time()
    try:
        sim = GMM.simulate(**s, n=int(n), conditions=targets, match_target=match, dt=DT, seed=seed)
    except (RuntimeError, ValueError) as err:
        return no_update, str(err)
    run = uuid.uuid4().hex
    RUNS.clear()  # keep only the last run
    RUNS[run] = dict(sim=sim, sa=sim.spectra(), scenario=s, targets=targets, seed=seed, match=match)
    return run, (f"{n} motions in {time.time() - t0:.1f} s, seed {seed}, "
                 f"length {sim.acc.shape[-1] * sim.dt:.1f} s.")


@app.callback(Output("g-ts", "figure"), Input("run", "data"), Input("channel", "value"))
def show_time_series(run, channel):
    if run not in RUNS:
        return plots.empty("Click Simulate to generate motions.")
    return plots.time_series(RUNS[run]["sim"], channel)


@app.callback(Output("g-sa", "figure"), Input("run", "data"))
def show_spectra(run):
    if run not in RUNS:
        return plots.empty("Click Simulate to generate motions.")
    r = RUNS[run]
    pred = GMM.predict(**r["scenario"], conditions=r["targets"]).iloc[0]
    return plots.spectra(np.array(names.PERIODS), r["sa"], pred, r["targets"])


@app.callback(Output("dl-pred", "data"), Input("dl-pred-btn", "n_clicks"), State("t-pred", "data"),
              prevent_initial_call=True)
def download_prediction(_, rows):
    if not rows:
        return no_update
    return dcc.send_data_frame(pd.DataFrame(rows).to_csv, "pinagmm_prediction.csv", index=False)


@app.callback(Output("dl-sa", "data"), Input("dl-sa-btn", "n_clicks"), State("run", "data"),
              prevent_initial_call=True)
def download_spectra(_, run):
    if run not in RUNS:
        return no_update
    sa = RUNS[run]["sa"]
    rows = [dict(motion=i + 1, component=c, **{f"SA_{T:g}": sa[i, k, j] for j, T in enumerate(names.PERIODS)})
            for i in range(sa.shape[0]) for k, c in enumerate(names.COMPONENTS)]
    return dcc.send_data_frame(pd.DataFrame(rows).to_csv, "pinagmm_spectra.csv", index=False,
                               float_format="%.6g")


@app.callback(Output("dl-zip", "data"), Input("dl-zip-btn", "n_clicks"), State("run", "data"),
              prevent_initial_call=True)
def download_motions(_, run):
    if run not in RUNS:
        return no_update
    r = RUNS[run]
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        folder = r["sim"].save(tmp)
        info = {**r["scenario"], **{f"target_{k}": v for k, v in r["targets"].items()},
                "match_target": r["match"], "dt": r["sim"].dt, "seed": r["seed"]}
        pd.Series(info, name="value").to_csv(folder / "scenario.csv", index_label="setting")
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(Path(folder).iterdir()):
                z.write(f, f.name)
    return dcc.send_bytes(buf.getvalue(), "pinagmm_motions.zip")


def run_app(port: int = 8050, open_browser: bool = True):
    """Start the GUI on this computer only (http://127.0.0.1:port)."""
    url = f"http://127.0.0.1:{port}/"
    print(f"PINAGMM GUI: {url}  (press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    run_app()
