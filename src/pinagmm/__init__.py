"""PINAGMM: physics-constrained neural additive ground motion model for conditional three-component
stochastic simulation.

>>> from pinagmm import PINAGMM
>>> gmm = PINAGMM()
>>> gmm.predict(Mw=6.5, Ztor=1.0, Rrup=25.0, Vs30=560.0, Fm=0)
>>> sim = gmm.simulate(Mw=6.5, Ztor=1.0, Rrup=25.0, Vs30=560.0, Fm=0, n=10, seed=1)
>>> sim.save("motions")

Run the local GUI with:  pinagmm
"""
from .model import PINAGMM
from .simulation import Simulation
from .names import PERIODS

__version__ = "1.0.0"
__all__ = ["PINAGMM", "Simulation", "PERIODS"]
