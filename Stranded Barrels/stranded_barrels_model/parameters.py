"""
Model Parameters

Defines all parameters for the Stranded Barrels + Leverage model.
"""

import numpy as np
from dataclasses import dataclass, field, replace
from typing import Optional


@dataclass
class ModelParameters:
    """
    Complete parameter set for the stranded barrels model.
    
    Attributes
    ----------
    Price Process Parameters:
        mu_H : float
            Log price mean in high regime
        mu_L : float  
            Log price mean in low regime
        rho : float
            AR(1) persistence for transitory component z
        sigma : float
            Volatility of transitory shocks
        pi_HL : float
            Transition probability H -> L (green transition risk)
        pi_LH : float
            Transition probability L -> H (recovery probability)
    
    Technology Parameters:
        c1 : float
            Baseline lifting cost per barrel
        c2 : float
            Convex cost parameter (marginal cost rises with intensity)
        phi : float
            Fixed operating cost (creates shutdown threshold)
        kappa_0 : float
            Minimum capital in cost denominator (prevents division issues)
        delta : float
            Capital depreciation rate
        psi : float
            Investment adjustment cost parameter
    
    Financing Parameters:
        r : float
            Interest rate on debt
        theta : float
            Borrowing base haircut (lend against fraction of spot reserve value)
        Omega : float
            Bankruptcy cost
    
    Preferences:
        beta : float
            Discount factor
    
    Grid Parameters:
        n_R : int
            Number of reserve grid points
        n_K : int
            Number of capital grid points  
        n_B : int
            Number of debt grid points
        n_z : int
            Number of transitory price grid points
        
        R_max : float
            Maximum reserves
        K_max : float
            Maximum capacity
        B_max : float
            Maximum debt.  This is scaled to the collateral value of reserves,
            not to the normalized reserve quantity itself.
    
    Simulation Parameters:
        n_simulations : int
            Number of Monte Carlo paths
        T_horizon : int
            Simulation horizon (periods)
    """
    
    # Price process parameters — Hamilton (1989) Markov-switching AR(1), ML on
    # real monthly WTI 1990-2025, time-aggregated to the annual model frequency
    # (see calibration.py / data/calibration_price_process_annual.json).
    mu_H: float = 4.18         # P_H ~ $65/bbl (real, 2025 $)
    mu_L: float = 3.68         # P_L ~ $40/bbl (real, 2025 $)
    rho: float = 0.80          # transitory persistence (annual)
    sigma: float = 0.27        # innovation std (annual)
    pi_HL: float = 0.026       # H->L hazard, 2.6%/yr (estimated)
    pi_LH: float = 0.84        # L->H hazard: low regime is transient in-sample.
                               # The energy-transition scenario sets pi_LH -> ~0.
    
    # Technology parameters
    c1: float = 10.0           # Baseline lifting cost per barrel
    c2: float = 0.5            # Convex cost parameter
    phi: float = 5.0           # Fixed operating cost (shutdown threshold)
    kappa_0: float = 1.0       # Minimum capital for cost function
    capacity_utilization: float = 1.0  # Max extraction per unit of installed capacity
    delta: float = 0.1         # Capital depreciation (10% per period)
    psi: float = 0.5           # Investment adjustment cost
    inverse_demand_slope: float = 0.2  # Cournot-style residual-demand slope (aggregate)
    price_floor: float = 1.0   # Prevent negative/near-zero realized prices
    
    # Financing parameters
    r: float = 0.05            # 5% interest rate
    theta: float = 0.65        # RBL advance rate vs PV of proved reserves (industry 50-65%)
    Omega: float = 10.0        # Bankruptcy cost
    
    # Preferences
    beta: float = 0.95         # Discount factor
    
    # Grid parameters
    n_R: int = 80              # Reserve grid points
    n_K: int = 30              # Capital grid points
    n_B: int = 100             # Debt grid points (more near distress)
    n_z: int = 11              # Transitory price grid points
    
    R_max: float = 100.0       # Maximum reserves (barrels, normalized)
    R_min: float = 0.0         # Minimum reserves
    K_max: float = 20.0        # Maximum capacity
    K_min: float = 0.5         # Minimum capacity
    B_max: float = 5000.0      # Maximum debt, scaled to reserve collateral value
    B_min: float = 0.0         # Minimum debt
    
    # Simulation parameters
    n_simulations: int = 5000
    T_horizon: int = 50
    
    # Numerical parameters
    tol: float = 1e-6          # Convergence tolerance for VFI
    max_iter: int = 1000       # Maximum VFI iterations
    
    def __post_init__(self):
        """Validate parameters after initialization."""
        assert 0 < self.beta < 1, "Discount factor must be in (0,1)"
        assert 0 <= self.pi_HL <= 1, "Transition probability must be in [0,1]"
        assert 0 <= self.pi_LH <= 1, "Transition probability must be in [0,1]"
        assert 0 <= self.rho < 1, "AR persistence must be in [0,1)"
        assert self.sigma > 0, "Volatility must be positive"
        assert self.theta > 0, "Borrowing base haircut must be positive"
        assert self.r >= 0, "Interest rate must be non-negative"
        assert self.capacity_utilization > 0, "Capacity utilization must be positive"
        assert self.inverse_demand_slope >= 0, "Inverse demand slope must be non-negative"
        assert self.price_floor > 0, "Price floor must be positive"

        # Cache the transition matrix (computed once, reused everywhere)
        self._P_regime: Optional[np.ndarray] = None

    def get_regime_transition_matrix(self) -> np.ndarray:
        """
        Returns the 2x2 transition matrix for regime s (cached).

        P[i,j] = Pr(s_{t+1} = j | s_t = i)
        where i,j in {0=H, 1=L}
        """
        if self._P_regime is None:
            self._P_regime = np.array([
                [1 - self.pi_HL, self.pi_HL],
                [self.pi_LH, 1 - self.pi_LH]
            ])
        return self._P_regime
    
    def get_stationary_regime_distribution(self) -> np.ndarray:
        """Returns the stationary distribution of regimes [P(H), P(L)]."""
        P = self.get_regime_transition_matrix()
        # Solve pi @ P = pi with sum(pi) = 1
        # (P.T - I) @ pi = 0, sum(pi) = 1
        A = np.vstack([P.T - np.eye(2), np.ones(2)])
        b = np.array([0, 0, 1])
        pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return pi
    
    def expected_regime_duration(self) -> dict:
        """Returns expected duration in each regime."""
        return {
            'H': 1.0 / self.pi_HL if self.pi_HL > 0 else np.inf,
            'L': 1.0 / self.pi_LH if self.pi_LH > 0 else np.inf
        }
    
    def __repr__(self):
        return (
            f"ModelParameters(\n"
            f"  Price: mu_H={self.mu_H:.2f}, mu_L={self.mu_L:.2f}, "
            f"rho={self.rho:.2f}, sigma={self.sigma:.2f}\n"
            f"  Regime: pi_HL={self.pi_HL:.3f}, pi_LH={self.pi_LH:.3f}\n"
            f"  Costs: c1={self.c1:.1f}, c2={self.c2:.2f}, phi={self.phi:.1f}, "
            f"nu={self.capacity_utilization:.2f}, lambda={self.inverse_demand_slope:.2f}\n"
            f"  Finance: r={self.r:.2%}, theta={self.theta:.2f}, Omega={self.Omega:.1f}\n"
            f"  Grids: R({self.n_R}), K({self.n_K}), B({self.n_B}), z({self.n_z})\n"
            f")"
        )
