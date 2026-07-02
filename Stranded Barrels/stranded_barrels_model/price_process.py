"""
Oil Price Intercept Process with Regime Switching

Implements the regime-switching price process:
    log P_t = mu_{s_t} + z_t
    z_t = rho * z_{t-1} + epsilon_t, epsilon_t ~ N(0, sigma^2)
    
With regime transitions:
    Pr(s_{t+1}=L | s_t=H) = pi_HL
    Pr(s_{t+1}=H | s_t=L) = pi_LH
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

try:
    from .parameters import ModelParameters
except ImportError:
    from parameters import ModelParameters


@dataclass
class PriceState:
    """Current state of the price process."""
    P: float           # Current spot price
    s: int             # Current regime (0=H, 1=L)
    z: float           # Current transitory component


class PriceProcess:
    """
    Regime-switching process for the residual-demand intercept.
    
    The process captures both transitory fluctuations and
    permanent/quasi-permanent regime shifts (energy transition risk).
    Actual realized price is determined downstream as P(q) after the
    firm's quantity choice is mapped through inverse demand.
    """
    
    def __init__(self, params: ModelParameters):
        self.params = params
        self.mu = np.array([params.mu_H, params.mu_L])
        self.rho = params.rho
        self.sigma = params.sigma
        self.P_trans = params.get_regime_transition_matrix()
        
        # Build Rouwenhorst grid for z
        self.z_grid, self.z_trans = self._build_rouwenhorst_grid()
        
        # Precompute price grids for each (s, z) combination
        self.price_grids = self._build_price_grids()
        
    def _build_rouwenhorst_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build Rouwenhorst discretization of AR(1) process for z.
        
        Returns
        -------
        z_grid : ndarray
            Grid of n_z values for transitory component
        z_trans : ndarray  
            n_z x n_z transition matrix
        """
        n = self.params.n_z
        rho = self.rho
        sigma = self.sigma
        
        # Unconditional std of z: sigma_z = sigma / sqrt(1 - rho^2)
        sigma_z = sigma / np.sqrt(1 - rho**2) if rho < 1 else sigma
        
        # Rouwenhorst parameters
        p = (1 + rho) / 2
        q = p
        
        # Grid bounds: +/- (n-1)^0.5 * sigma_z
        z_max = np.sqrt(n - 1) * sigma_z
        z_grid = np.linspace(-z_max, z_max, n)
        
        # Build transition matrix recursively
        if n == 1:
            z_trans = np.array([[1.0]])
        else:
            # Start with n=2 case
            P2 = np.array([[p, 1-p], [1-q, q]])
            
            P_n = P2
            for i in range(3, n + 1):
                # Recursion: P_n from P_{n-1}
                P_prev = P_n
                P_n = np.zeros((i, i))
                
                P_n[:-1, :-1] += p * P_prev
                P_n[:-1, 1:] += (1 - p) * P_prev
                P_n[1:, :-1] += (1 - q) * P_prev
                P_n[1:, 1:] += q * P_prev
                
                # Normalize middle rows
                P_n[1:-1, :] /= 2
            
            z_trans = P_n
            
        # Ensure rows sum to 1
        z_trans = z_trans / z_trans.sum(axis=1, keepdims=True)
        
        return z_grid, z_trans
    
    def _build_price_grids(self) -> np.ndarray:
        """
        Build price grids for each (regime, z) combination.

        Returns
        -------
        price_grids : ndarray of shape (2, n_z)
            price_grids[s, iz] = exp(mu_s + z_grid[iz])
        """
        return np.exp(self.mu[:, None] + self.z_grid[None, :])
    
    def get_price(self, s: int, iz: int) -> float:
        """Get the residual-demand intercept for a given regime and z index."""
        return self.price_grids[s, iz]
    
    def get_transition_probs(self, s: int, iz: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get joint transition probabilities from state (s, iz).
        
        Returns
        -------
        probs : ndarray of shape (2, n_z)
            probs[s', iz'] = Pr(s_{t+1}=s', z_{t+1}=iz' | s_t=s, z_t=iz)
        """
        probs = np.outer(self.P_trans[s, :], self.z_trans[iz, :])
        return probs
    
    def simulate_path(self, T: int, s0: int = 0, z0: float = 0.0,
                      seed: Optional[int] = None) -> dict:
        """
        Simulate a single price path.
        
        Parameters
        ----------
        T : int
            Number of periods
        s0 : int
            Initial regime (0=H, 1=L)
        z0 : float
            Initial transitory component
        seed : int, optional
            Random seed
            
        Returns
        -------
        path : dict
            Contains 't', 'P', 's', 'z', 'log_P' arrays
        """
        if seed is not None:
            np.random.seed(seed)
            
        # Initialize arrays
        t = np.arange(T)
        s = np.zeros(T, dtype=int)
        z = np.zeros(T)
        
        s[0] = s0
        z[0] = z0
        
        # Simulate
        for i in range(1, T):
            # Regime transition
            s[i] = np.random.choice(
                2, 
                p=self.P_trans[s[i-1], :]
            )
            # Transitory component
            epsilon = np.random.normal(0, self.sigma)
            z[i] = self.rho * z[i-1] + epsilon
            
        # Compute prices
        log_P = self.mu[s] + z
        P = np.exp(log_P)
        
        return {
            't': t,
            'P': P,
            's': s,
            'z': z,
            'log_P': log_P
        }
    
    def simulate_paths(self, n_paths: int, T: int, s0: int = 0,
                       z0: float = 0.0, seed: Optional[int] = None) -> dict:
        """
        Simulate multiple price paths.
        
        Returns dict with arrays of shape (n_paths, T).
        """
        if seed is not None:
            np.random.seed(seed)
            
        # Initialize
        s = np.zeros((n_paths, T), dtype=int)
        z = np.zeros((n_paths, T))
        
        s[:, 0] = s0
        z[:, 0] = z0
        
        # Generate all random numbers upfront
        regime_draws = np.random.random((n_paths, T-1))
        epsilon = np.random.normal(0, self.sigma, (n_paths, T-1))
        
        # Simulate
        # Precompute stay-in-state-0 thresholds for vectorized regime transition
        threshold_row = self.P_trans[:, 0]  # (2,) — P(stay in H) and P(go to H from L)
        for i in range(1, T):
            # Vectorized regime transition: lookup threshold by previous state
            thresh = threshold_row[s[:, i - 1]]  # (n_paths,)
            s[:, i] = np.where(regime_draws[:, i - 1] < thresh, 0, 1)

            # Transitory component
            z[:, i] = self.rho * z[:, i - 1] + epsilon[:, i - 1]
        
        # Compute prices
        log_P = self.mu[s] + z
        P = np.exp(log_P)
        
        return {
            'P': P,
            's': s,
            'z': z,
            'log_P': log_P
        }
    
    def expected_price(self, s: int, z: float) -> float:
        """Expected price in current state."""
        return np.exp(self.mu[s] + z + 0.5 * self.sigma**2)

