<p align="center"><img src="src/pinagmm/gui/assets/logo.png" width="120" alt="PINAGMM logo"></p>

# PINAGMM

PINAGMM is a ground motion model (GMM) for the major (M), intermediate (I) and vertical (V) principal components
of ground motion. For an earthquake scenario, it predicts the median and the covariance of 69 outputs per record:
peak ground acceleration (PGA), peak ground velocity (PGV), 5%-damped spectral acceleration (SA) at 15 periods
(0.03 to 4 s) and six stochastic-model parameters for each component. The sampled parameters drive a stochastic
model ([sgsim](https://github.com/Sajad-Hussaini/sgsim)) that generates three-component acceleration time series.
Predictions and motions can be conditioned on target PGA, PGV or SA values, for example from a conditional mean
spectrum or a uniform hazard spectrum.

The model is a physics-constrained neural additive model fitted with multivariate mixed-effects regression
([mmer](https://github.com/Sajad-Hussaini/mmer)) to NGA-West2 records (see [Reference](#reference)).

## Installation

Use a new virtual environment with Python 3.12 or newer. The package pins the versions of sgsim, Dash and Plotly
that were used and tested, so a separate environment avoids conflicts with other installed versions.

```bash
python -m venv pinagmm-env
pinagmm-env\Scripts\activate          # Windows
source pinagmm-env/bin/activate       # Linux and macOS
pip install git+https://github.com/Sajad-Hussaini/pinagmm.git
```

## Graphical user interface

```bash
pinagmm
```

The GUI runs on your computer only (http://127.0.0.1:8050) and opens in your web browser. Press Ctrl+C in the
terminal to stop it.

1. Enter the scenario. The **Prediction** tab updates at once (median, 16th to 84th percentiles and a table of all outputs).
2. Optional: add targets (PGA or SA in g, PGV in cm/s). The prediction and the motions are then conditioned on them.
3. Set the number of motions and click **Simulate**. Enter a seed to repeat a result.
4. Optional: tick **Match targets in the simulated motions** (see [Simulation](#simulation)).
5. See the motions and their spectra in the **Time series** and **Spectra** tabs and download them as CSV files.

## Python API

```python
from pinagmm import PINAGMM

gmm = PINAGMM()
scenario = dict(Mw=6.5, Ztor=1.0, Rrup=25.0, Vs30=560.0, Fm=0)

pred = gmm.predict(**scenario)                                    # medians (inputs may also be arrays)
std = gmm.std()                                                   # standard deviations in ln units
pred_c = gmm.predict(**scenario, conditions={"M_SA_1": 0.5})      # medians conditioned on a target

sim = gmm.simulate(**scenario, n=20, conditions={"M_SA_1": 0.5}, match_target=True, seed=1)
sim.acc            # accelerations in g, shape (20, 3, npts); components M, I, V; time step sim.dt
sim.spectra()      # SA in g, shape (20, 3, 15)
sim.params         # sampled outputs used for each motion
sim.save("motions")  # motion_001.csv, ... (time, M, I, V) and params.csv
```

`example/run_me.py` is a complete example. `gmm.sample()` returns sampled outputs without simulation, and
`gmm.cov` is the covariance matrix of the 69 outputs in ln units.

## Inputs and outputs

| Input | Description | Recommended range |
|---|---|---|
| `Mw` | Moment magnitude | 4.5 to 7.6 |
| `Rrup` | Closest distance to the rupture (km) | 10 to 200 |
| `Vs30` | Time-averaged shear-wave velocity of the top 30 m (m/s) | 180 to 760 |
| `Ztor` | Depth to the top of the rupture (km) | 0 to 15 |
| `Fm` | Fault mechanism: 0 strike-slip, 2 reverse, 3 reverse-oblique | Normal faulting is not covered |

Outside the recommended range, the Python API gives a warning and the GUI does not run.

Outputs are named `<component>_<quantity>`; for example, `M_SA_1` is SA at 1 s of the major component.

| Quantity | Description | Unit |
|---|---|---|
| `PGA`, `PGV` | Peak ground acceleration and velocity | g, cm/s |
| `SA_T` | 5%-damped SA at period T (0.03 to 4 s) | g |
| `E` | Energy, integral of the squared acceleration | g²·s |
| `D` | Duration of the modulating function | s |
| `C`, `S` | Centroid and spread of the modulating function | s |
| `fL`, `fU` | Lower and upper filter frequencies | Hz |

## Simulation

Each motion uses its own sampled output vector and independent white noise for each component. Before
simulation, samples with E_I > E_M or fL ≥ fU in any component are rejected and drawn again, and the centroid
and spread ratios are limited as described in the reference. All motions and components of a simulation have the
same length (zeros are added at the end). The time step is 0.005 s by default.

With targets, the parameters are sampled from the conditional distribution. The simulated SA then scatters around
the targets because of the random white noise. With `match_target=True` (GUI: **Match targets in the simulated
motions**):

- One target: motions are simulated from the unconditional distribution and kept when their own value is within
  ±10% of the target (simulation-consistent conditioning). This is slower for rare targets.
- Several targets: for each conditional sample, the best of 30 white-noise realizations is kept (phase screening).

## Analysis scripts

The `analysis` folder holds the scripts used for the analyses and figures of the reference
(see [analysis/README.md](analysis/README.md)). They are not needed to use the model.

## Reference

Hussaini SMS, Karimzadeh S, Lourenço PB. A physics-constrained neural additive ground motion model for conditional
three-component stochastic simulation. *Earthquake Engineering & Structural Dynamics* (DOI to be added).

Software: https://doi.org/10.5281/zenodo.20746843

## License and contact

GNU General Public License v3 (see [LICENSE](LICENSE)).
Questions and suggestions: S. M. Sajad Hussaini, hussaini.smsajad@gmail.com (please include "PINAGMM" in the subject).
