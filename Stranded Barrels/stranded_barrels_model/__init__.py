"""
Stranded Barrels + Leverage Model — Cournot Edition

A model of levered oil producers in an anonymous-firm Cournot equilibrium,
facing regime-switching price risk, borrowing-base constraints, and
endogenous default/shutdown decisions.

Key features:
- Regime-switching oil price process (H/L states with transition risk)
- Reserve-based lending with collateral constraints
- Endogenous extraction, investment, and default decisions
- Anonymous-firm (mean-field) Cournot MPRE
- Backward-induction MPRE with countdown to announced demand shock
"""

from .parameters import ModelParameters
from .price_process import PriceProcess
from .costs import CostFunction
from .bellman import BellmanSolver
from .cournot_mpre import CournotMPRE, CournotMPREOutcome, IIDFirmConfig
from .visualization import Visualizer, CountdownVisualizer
from .anticipated_shock import (
    AnticipatedShockParams,
    AnticipatedShockOutcome,
    AnticipatedShockMPRE,
)

__version__ = "2.0.0"
__all__ = [
    "ModelParameters",
    "PriceProcess",
    "CostFunction",
    "BellmanSolver",
    "CournotMPRE",
    "CournotMPREOutcome",
    "IIDFirmConfig",
    "Visualizer",
    "CountdownVisualizer",
    "AnticipatedShockParams",
    "AnticipatedShockOutcome",
    "AnticipatedShockMPRE",
]
