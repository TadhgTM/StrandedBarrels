"""
Technology, Costs, and Reserve Dynamics

Cost function that generates realistic shutdown thresholds:
    C(q, K) = c1 * q + (c2/2) * q^2 / (K + kappa_0) + phi * 1{q > 0}

Cournot-style residual demand:
    P_realized(q) = max(price_floor, P_bar - lambda * q)

Reserve dynamics:
    R_{t+1} = R_t - q_t,  0 <= q_t <= R_t

Capacity dynamics:
    K_{t+1} = (1 - delta) * K_t + I_t,  I_t >= 0

Investment adjustment cost:
    Psi(I) = (psi/2) * I^2
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

try:
    from .parameters import ModelParameters
except ImportError:
    from parameters import ModelParameters


class CostFunction:
    """
    Extraction cost function with fixed and convex components.
    
    The cost structure creates:
    - Fixed operating cost (phi): shutdown threshold
    - Convex lifting costs (c2): decreasing returns at high extraction
    - Capacity-dependent efficiency: higher K reduces marginal cost
    - Physical extraction ceiling: q <= nu * K
    - Cournot-style price feedback: higher q lowers realized price
    """
    
    def __init__(self, params: ModelParameters):
        self.params = params
        self.c1 = params.c1
        self.c2 = params.c2
        self.phi = params.phi
        self.kappa_0 = params.kappa_0
        self.capacity_utilization = params.capacity_utilization
        self.delta = params.delta
        self.psi = params.psi
        self.inverse_demand_slope = params.inverse_demand_slope
        self.price_floor = params.price_floor

    def capacity_limit(self, K):
        """Physical extraction limit implied by installed capacity."""
        K_arr = np.asarray(K, dtype=float)
        limit = self.capacity_utilization * np.maximum(K_arr, 0.0)
        return float(limit) if np.isscalar(K) else limit

    def feasible_extraction_limit(self, R, K):
        """Maximum feasible extraction given reserves and capacity."""
        R_arr = np.asarray(R, dtype=float)
        limit = np.minimum(np.maximum(R_arr, 0.0), self.capacity_limit(K))
        return float(limit) if np.isscalar(R) and np.isscalar(K) else limit

    def effective_price(self, P, q):
        """
        Realized price after the firm's own quantity choice.

        P is the residual-demand intercept from the stochastic price process.
        """
        P_arr = np.asarray(P, dtype=float)
        q_arr = np.asarray(q, dtype=float)
        realized = np.maximum(
            self.price_floor,
            P_arr - self.inverse_demand_slope * np.maximum(q_arr, 0.0),
        )
        return float(realized) if np.isscalar(P) and np.isscalar(q) else realized

    def revenue(self, P, q):
        """Revenue with Cournot-style price feedback."""
        q_arr = np.asarray(q, dtype=float)
        revenue = self.effective_price(P, q_arr) * q_arr
        return float(revenue) if np.isscalar(P) and np.isscalar(q) else revenue

    def extraction_cost(self, q: float, K: float, 
                        include_fixed: bool = True) -> float:
        """
        Compute extraction cost C(q, K).
        
        C(q, K) = c1 * q + (c2/2) * q^2 / (K + kappa_0) + phi * 1{q > 0}
        
        Parameters
        ----------
        q : float
            Extraction rate (barrels)
        K : float
            Current capacity capital
        include_fixed : bool
            Whether to include fixed cost phi
            
        Returns
        -------
        cost : float
            Total extraction cost
        """
        if q <= 0:
            return 0.0
        
        # Variable costs
        variable_cost = self.c1 * q
        
        # Convex cost (intensity-dependent)
        convex_cost = (self.c2 / 2) * (q ** 2) / (K + self.kappa_0)
        
        # Fixed operating cost
        fixed_cost = self.phi if include_fixed else 0.0
        
        return variable_cost + convex_cost + fixed_cost
    
    def marginal_extraction_cost(self, q: float, K: float) -> float:
        """
        Compute marginal cost dC/dq.
        
        MC(q, K) = c1 + c2 * q / (K + kappa_0)
        
        Note: This doesn't include the fixed cost discontinuity at q=0.
        """
        return self.c1 + self.c2 * q / (K + self.kappa_0)
    
    def optimal_extraction_unconstrained(self, P: float, K: float) -> float:
        """
        Compute optimal extraction ignoring financing but respecting capacity.

        With inverse demand P(q) = P - lambda q, solve:
            MR(q) = P - 2*lambda*q = MC(q, K)

        The resulting q* is clipped to the physical capacity ceiling.
        """
        if P <= self.c1:
            return 0.0

        mr_slope = 2.0 * self.inverse_demand_slope
        mc_slope = self.c2 / (K + self.kappa_0)
        q_star = (P - self.c1) / max(mr_slope + mc_slope, 1e-12)
        q_star = max(0.0, q_star)
        q_star = min(q_star, self.feasible_extraction_limit(np.inf, K))

        return q_star if self.profit_rate(P, q_star, K) > 0 else 0.0
    
    def shutdown_price(self, K: float, q_min: float = 0.01) -> float:
        """
        Compute price below which firm shuts down.
        
        Firm shuts down when: P * q - C(q, K) < 0 for all q > 0
        
        At the margin, shutting down beats operating when the 
        optimal positive q yields negative profit including fixed costs.
        """
        # With inverse demand, profit is:
        # pi(q) = (P-c1)q - [lambda + c2/(2(K+kappa_0))] q^2 - phi
        # so max_q pi(q) = (P-c1)^2 / (4*alpha) - phi, alpha = lambda + c2/(2(K+kappa_0)).
        alpha = self.inverse_demand_slope + self.c2 / (2.0 * (K + self.kappa_0))
        P_shutdown = self.c1 + 2.0 * np.sqrt(alpha * self.phi)
        return P_shutdown
    
    def investment_cost(self, I: float) -> float:
        """
        Compute investment adjustment cost.
        
        Psi(I) = (psi/2) * I^2
        """
        return (self.psi / 2) * (I ** 2)
    
    def marginal_investment_cost(self, I: float) -> float:
        """Marginal investment cost: psi * I"""
        return self.psi * I
    
    def cash_flow(self, P: float, q: float, K: float, I: float) -> float:
        """
        Compute operating cash flow.
        
        CF = P(q) * q - C(q, K) - Psi(I)
        """
        revenue = self.revenue(P, q)
        extraction_cost = self.extraction_cost(q, K)
        investment_cost = self.investment_cost(I)
        
        return revenue - extraction_cost - investment_cost
    
    def profit_rate(self, P: float, q: float, K: float) -> float:
        """
        Compute per-period operating profit (excluding investment).
        
        Pi = P(q) * q - C(q, K)
        """
        return self.revenue(P, q) - self.extraction_cost(q, K)
    
    def capacity_next(self, K: float, I: float) -> float:
        """
        Compute next period capacity.
        
        K_{t+1} = (1 - delta) * K_t + I_t
        """
        return (1 - self.delta) * K + I
    
    def reserves_next(self, R: float, q: float) -> float:
        """
        Compute next period reserves.
        
        R_{t+1} = R_t - q_t
        """
        return max(0.0, R - q)
    
    def profit_surface(self, P: float, K: float,
                       q_grid: np.ndarray) -> np.ndarray:
        """
        Compute profit for a grid of extraction levels (vectorized).
        """
        q = np.asarray(q_grid)
        var_cost = self.c1 * q
        conv_cost = (self.c2 / 2) * q ** 2 / (K + self.kappa_0)
        fixed_cost = np.where(q > 0, self.phi, 0.0)
        return self.revenue(P, q) - (var_cost + conv_cost + fixed_cost)
    
    def break_even_analysis(self, K: float, R: float,
                            P_grid: np.ndarray) -> dict:
        """
        Analyze break-even conditions across prices (vectorized).
        """
        P = np.asarray(P_grid)
        alpha = 2.0 * self.inverse_demand_slope + self.c2 / (K + self.kappa_0)
        q_star = np.maximum(0.0, (P - self.c1) / np.maximum(alpha, 1e-12))
        q_star = np.minimum(q_star, self.feasible_extraction_limit(R, K))

        # Profit at optimal q
        var_cost = self.c1 * q_star
        conv_cost = (self.c2 / 2) * q_star ** 2 / (K + self.kappa_0)
        fixed_cost = np.where(q_star > 0, self.phi, 0.0)
        pi = self.revenue(P, q_star) - (var_cost + conv_cost + fixed_cost)

        operate = (q_star > 0) & (pi > 0)
        q_optimal = np.where(operate, q_star, 0.0)
        profit = np.where(operate, pi, 0.0)

        return {
            'P': P_grid,
            'q_optimal': q_optimal,
            'profit': profit,
            'operate': operate,
            'realized_price': self.effective_price(P, q_optimal),
            'shutdown_price': self.shutdown_price(K)
        }


class Technology:
    """
    Complete technology specification combining costs and dynamics.
    """
    
    def __init__(self, params: ModelParameters):
        self.params = params
        self.costs = CostFunction(params)
        
        # Build grids
        self.R_grid = np.linspace(params.R_min, params.R_max, params.n_R)
        self.K_grid = np.linspace(params.K_min, params.K_max, params.n_K)
        
        # Extraction grid as a fraction of the feasible maximum q <= min(R, nu*K)
        self.q_frac_grid = np.linspace(0, 1, 21)
        
        # Investment grid
        self.I_grid = np.linspace(0, params.K_max * 0.3, 15)  # Up to 30% of max K
        
    def feasible_extraction(self, R: float, K: float) -> np.ndarray:
        """
        Return grid of feasible extraction levels given state.
        
        q in [0, min(R, nu*K)]
        """
        max_q = self.costs.feasible_extraction_limit(R, K)
        return self.q_frac_grid * max_q
    
    def feasible_investment(self, K: float) -> np.ndarray:
        """Return grid of feasible investment levels."""
        # Investment bounded to prevent K from exceeding K_max
        max_I = self.params.K_max - (1 - self.params.delta) * K
        max_I = max(0, max_I)
        return np.minimum(self.I_grid, max_I)
    
    def state_transition(self, R: float, K: float, q: float, I: float) -> Tuple[float, float]:
        """
        Compute deterministic part of state transition.
        
        Returns (R', K')
        """
        R_next = self.costs.reserves_next(R, q)
        K_next = self.costs.capacity_next(K, I)
        return R_next, K_next
    
    def terminal_value(self, R: float, P: float) -> float:
        """
        Terminal value of reserves (e.g., for liquidation).
        
        Simple version: value = theta * P * R (collateral value)
        More sophisticated: present value of extraction at terminal price
        """
        return self.params.theta * P * R
