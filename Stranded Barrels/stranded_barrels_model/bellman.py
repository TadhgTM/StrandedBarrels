"""
Bellman Solver: Value Function Iteration  (vectorised NumPy edition)

Solves the firm's dynamic optimisation problem using fully vectorised
NumPy operations and scipy RegularGridInterpolator.

The outer (s, iz) loop is parallelised with ThreadPoolExecutor so all
CPU cores on Apple Silicon are used.

V(x_t) = max{ V_cont(x_t), V_def(x_t) }

V_cont(x_t) = max_{q,I} beta * E[V(x_{t+1}) | x_t]
subject to:
    R_{t+1} = R_t - q_t
    K_{t+1} = (1-delta)*K_t + I_t
    B_{t+1} = (1+r)*B_t - CF_t
    B_{t+1} <= theta * P(q_t) * R_{t+1}  (borrowing base)
    q_t in [0, min(R_t, nu*K_t)], I_t >= 0

V_def(x_t) = -Omega
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates

try:
    from .parameters import ModelParameters
    from .price_process import PriceProcess
    from .costs import CostFunction
except ImportError:
    from parameters import ModelParameters
    from price_process import PriceProcess
    from costs import CostFunction


@dataclass
class SolverResult:
    """Results from solving the Bellman equation."""
    V: np.ndarray
    q_policy: np.ndarray
    I_policy: np.ndarray
    default_policy: np.ndarray
    shutdown_policy: np.ndarray
    converged: bool
    iterations: int
    sup_norm: float
    elapsed_time: float


class BellmanSolver:
    """
    Solves the firm's Bellman equation using value function iteration.

    State vector: x = (R, K, B, s, z)
    - R : reserves          (n_R grid points)
    - K : capacity          (n_K grid points)
    - B : debt              (n_B grid points)
    - s : regime            (2 states: H=0, L=1)
    - z : transitory shock  (n_z grid points)

    Value function shape:  (n_R, n_K, n_B, 2, n_z)

    Performance notes
    -----------------
    * Joint transition weights are precomputed as a (n_s, n_z, n_s*n_z)
      array so the EV computation is a single matrix-vector multiply
      instead of a double Python loop.
    * Each VFI iteration processes all states in batches (one per
      (s, iz) pair) dispatched concurrently via ThreadPoolExecutor.
    """

    def __init__(self, params: ModelParameters,
                 rival_output_grid: Optional[np.ndarray] = None,
                 warm_start: Optional[SolverResult] = None,
                 bb_price_grid: Optional[np.ndarray] = None):
        """
        Parameters
        ----------
        bb_price_grid : ndarray of shape (2, n_z), optional
            Override price used for borrowing-base valuation.  When None (default)
            the borrowing base uses the current realized market price P_eff — this
            is Variant A (myopic lenders).  Pass a pre-computed blended price grid
            to implement Variant B (forward-looking lenders).
        """
        self.params = params

        # Store frequently-used scalar parameters directly
        self.beta = params.beta
        self.r = params.r
        self.theta = params.theta
        self.delta = params.delta
        self.c1 = params.c1
        self.c2 = params.c2
        self.phi = params.phi
        self.kappa_0 = params.kappa_0
        self.capacity_utilization = params.capacity_utilization
        self.psi = params.psi
        self.inverse_demand_slope = params.inverse_demand_slope
        self.price_floor = params.price_floor
        self.V_def = -params.Omega
        self.rival_output_grid = None if rival_output_grid is None else np.asarray(rival_output_grid, dtype=float)

        self.bb_price_grid = (
            None if bb_price_grid is None
            else np.asarray(bb_price_grid, dtype=float)
        )

        self.price_proc = PriceProcess(params)
        self.costs = CostFunction(params)

        self._build_grids()
        self._build_transition_matrices()
        self._initialize_value_function()
        if warm_start is not None:
            self._apply_warm_start(warm_start)

        # Worker count: cap at n_s*n_z slices; respect available cores
        n_slices = self.n_s * self.n_z
        self._n_workers = min(n_slices, os.cpu_count() or 4)

    def _build_grids(self):
        """Build discretised state and control grids."""
        p = self.params

        self.R_grid = np.linspace(p.R_min, p.R_max, p.n_R)
        self.K_grid = np.linspace(p.K_min, p.K_max, p.n_K)
        # Non-uniform debt grid: more points in the low-to-middle range where
        # RBL constraints bind.  Clustered via a 1.5-power transform.
        uniform = np.linspace(0, 1, p.n_B)
        self.B_grid = p.B_min + (p.B_max - p.B_min) * uniform ** 1.5
        self.z_grid = self.price_proc.z_grid

        # Control grids
        self.q_frac_grid = np.linspace(0.0, 1.0, 21)
        self.I_grid = np.linspace(0.0, p.K_max * 0.3, 11)

        self.n_R, self.n_K, self.n_B = p.n_R, p.n_K, p.n_B
        self.n_z = p.n_z
        self.n_s = 2

        self.R_min, self.R_max = self.R_grid[0], self.R_grid[-1]
        self.K_min, self.K_max = self.K_grid[0], self.K_grid[-1]
        self.B_min, self.B_max = self.B_grid[0], self.B_grid[-1]
        self.capacity_grid = self.costs.capacity_limit(self.K_grid)
        self.q_max_grid = np.minimum(self.R_grid[:, None], self.capacity_grid[None, :])

        # Uniform-grid spacing for fast fractional-index interpolation
        # (R and K grids are linspace; the B grid is a 1.5-power transform).
        self.dR = (self.R_max - self.R_min) / max(self.n_R - 1, 1)
        self.dK = (self.K_max - self.K_min) / max(self.n_K - 1, 1)
        self.B_index = np.arange(self.n_B, dtype=float)

    def _build_transition_matrices(self):
        """Precompute regime and z transition matrices and joint weights."""
        self.P_regime = self.params.get_regime_transition_matrix()  # (2, 2)
        self.P_z = self.price_proc.z_trans                         # (n_z, n_z)
        self.base_price_grid = self.price_proc.price_grids         # (2, n_z)
        self.price_grid = self.base_price_grid.copy()
        if self.rival_output_grid is not None:
            if self.rival_output_grid.shape != self.price_grid.shape:
                raise ValueError(
                    f"rival_output_grid must have shape {self.price_grid.shape}, "
                    f"got {self.rival_output_grid.shape}"
                )
            self.price_grid = np.maximum(
                self.price_floor,
                self.base_price_grid - self.inverse_demand_slope * np.maximum(self.rival_output_grid, 0.0),
            )

        # Precompute joint transition weights for fast EV computation.
        # joint_weights[s, iz] is a flat vector of length n_s * n_z
        # ordered as (s2=0,iz2=0), (s2=0,iz2=1), ..., (s2=1,iz2=n_z-1)
        # so that EV = V.reshape(n_R,n_K,n_B, n_s*n_z) @ joint_weights[s,iz]
        n_sz = self.n_s * self.n_z
        self._joint_weights = np.zeros((self.n_s, self.n_z, n_sz))
        for s in range(self.n_s):
            for iz in range(self.n_z):
                w = np.outer(self.P_regime[s, :], self.P_z[iz, :])  # (n_s, n_z)
                self._joint_weights[s, iz, :] = w.ravel()

    def _initialize_value_function(self):
        """Initialise value function to a liquidation-value approximation."""
        shape = (self.n_R, self.n_K, self.n_B, self.n_s, self.n_z)
        self.V = np.zeros(shape)
        self.q_policy = np.zeros(shape)
        self.I_policy = np.zeros(shape)
        self.default_policy = np.zeros(shape, dtype=np.int8)
        self.shutdown_policy = np.zeros(shape, dtype=np.int8)

        # Vectorized initialization: liq = max(0, P * R * theta - B)
        # price_grid is (n_s, n_z), R_grid is (n_R,), B_grid is (n_B,)
        R = self.R_grid[:, None, None, None]          # (n_R, 1, 1, 1)
        B = self.B_grid[None, None, :, None]           # (1, 1, n_B, 1)
        # P for all (s, iz) combinations flattened then reshaped
        P = self.price_grid.ravel()[None, None, None, :]  # (1, 1, 1, n_s*n_z)
        liq = np.maximum(0.0, P * R * self.theta - B)  # (n_R, 1, n_B, n_s*n_z)
        # Broadcast across K dimension and reshape last axis to (n_s, n_z)
        self.V = np.broadcast_to(liq, (self.n_R, self.n_K, self.n_B, self.n_s * self.n_z)).copy()
        self.V = self.V.reshape(shape)

    def _apply_warm_start(self, warm_start: SolverResult):
        """Seed VFI with a previous solution from a nearby equilibrium guess."""
        if warm_start.V.shape != self.V.shape:
            raise ValueError(
                f"warm_start V has shape {warm_start.V.shape}, expected {self.V.shape}"
            )
        self.V = warm_start.V.copy()
        self.q_policy = warm_start.q_policy.copy()
        self.I_policy = warm_start.I_policy.copy()
        self.default_policy = warm_start.default_policy.copy()
        self.shutdown_policy = warm_start.shutdown_policy.copy()

    # ------------------------------------------------------------------
    # Core vectorised slice solver
    # ------------------------------------------------------------------

    def _compute_slice(self, s: int, iz: int, V_snap: np.ndarray):
        """
        Bellman update for a single (s, iz) slice.

        Uses precomputed joint transition weights for fast EV computation
        via matrix-vector multiply instead of double Python loop.

        Parameters
        ----------
        s, iz   : regime and transitory-shock index
        V_snap  : read-only snapshot of V, shape (n_R, n_K, n_B, 2, n_z)

        Returns
        -------
        V_sz, q_sz, I_sz, d_sz, sd_sz  each shape (n_R, n_K, n_B)
        """
        beta = self.beta
        r, theta = self.r, self.theta
        delta = self.delta
        c1, c2, phi = self.c1, self.c2, self.phi
        kappa_0, psi = self.kappa_0, self.psi
        V_def = self.V_def

        n_R, n_K, n_B = self.n_R, self.n_K, self.n_B
        n_I = len(self.I_grid)
        P = float(self.price_grid[s, iz])

        # Forward-looking lender BB price (None => use realized spot price P_eff)
        bb_P_override = (
            float(self.bb_price_grid[s, iz])
            if self.bb_price_grid is not None else None
        )

        # ----------------------------------------------------------
        # 1. Expected continuation value via matrix-vector multiply
        # ----------------------------------------------------------
        V_flat = V_snap.reshape(n_R, n_K, n_B, -1)  # (n_R, n_K, n_B, n_s*n_z)
        w = self._joint_weights[s, iz]               # (n_s*n_z,)
        EV_grid = np.ascontiguousarray(V_flat @ w)   # (n_R, n_K, n_B)

        # All next-state coordinates (R', K', B') are inside the grid by
        # construction (R'=R-q in [0,R_max], K' clipped, B' clipped), so the
        # trilinear interpolation is exact via scipy.ndimage.map_coordinates,
        # which is far cheaper than constructing a RegularGridInterpolator and
        # querying it once per q_frac.

        # ----------------------------------------------------------
        # 2. Precompute investment-related arrays (shared across q)
        # ----------------------------------------------------------
        Kn_all = np.clip(
            (1.0 - delta) * self.K_grid[None, :] + self.I_grid[:, None],
            self.K_min, self.K_max,
        )  # (n_I, n_K)
        ic_all = (psi / 2.0) * self.I_grid ** 2  # (n_I,)

        # ----------------------------------------------------------
        # 3. Loop over q_frac, vectorise over I
        # ----------------------------------------------------------
        best_val = np.full((n_R, n_K, n_B), -np.inf)
        best_q = np.zeros((n_R, n_K, n_B))
        best_I = np.zeros((n_R, n_K, n_B))
        K_2d = self.K_grid[None, :]

        for q_frac in self.q_frac_grid:
            q_2d = q_frac * self.q_max_grid
            Rn_2d = np.maximum(0.0, self.R_grid[:, None] - q_2d)
            P_eff = np.maximum(self.price_floor, P - self.inverse_demand_slope * q_2d)

            # Extraction cost: (n_R, n_K)
            ec = np.where(
                q_2d > 1e-10,
                c1 * q_2d + (c2 / 2.0) * q_2d ** 2 / (K_2d + kappa_0) + phi,
                0.0,
            )

            # Cash flow: (n_I, n_R, n_K)
            CF = (P_eff[None, :, :] * q_2d[None, :, :]
                  - ec[None, :, :]
                  - ic_all[:, None, None])

            # Next-period debt: (n_I, n_R, n_K, n_B)
            Bn = ((1.0 + r) * self.B_grid[None, None, None, :]
                  - CF[:, :, :, None])

            # Borrowing-base constraint
            # Variant A (myopic): use realized spot price P_eff
            # Variant B (forward-looking): use pre-computed blended price
            if bb_P_override is not None:
                BB_limit = theta * bb_P_override * Rn_2d
            else:
                BB_limit = theta * P_eff * Rn_2d  # (n_R, n_K)
            Bn_clip = np.clip(Bn, self.B_min, self.B_max)
            feasible = (
                (Bn <= BB_limit[None, :, :, None] + 1e-6)
                & (Bn <= self.B_max + 1e-6)
            )

            dividend = np.maximum(0.0, -Bn)  # (n_I, n_R, n_K, n_B)

            # Trilinear interpolation via fractional grid indices.
            # R, K grids are uniform -> closed-form index; B grid is
            # non-uniform -> invert it with a 1-D np.interp.
            shape4 = (n_I, n_R, n_K, n_B)
            Rn_frac = np.broadcast_to(
                ((Rn_2d - self.R_min) / self.dR)[None, :, :, None], shape4)
            Kn_frac = np.broadcast_to(
                ((Kn_all - self.K_min) / self.dK)[:, None, :, None], shape4)
            Bn_frac = np.interp(
                Bn_clip.ravel(), self.B_grid, self.B_index).reshape(shape4)
            coords = np.stack(
                [Rn_frac.ravel(), Kn_frac.ravel(), Bn_frac.ravel()], axis=0)
            EV = map_coordinates(
                EV_grid, coords, order=1, mode='nearest').reshape(shape4)

            V_action = np.where(feasible,
                                dividend + beta * EV,
                                -np.inf)

            best_iI = np.argmax(V_action, axis=0)
            best_Vq = np.take_along_axis(
                V_action, best_iI[None, :, :, :], axis=0)[0]

            improved = best_Vq > best_val
            best_val = np.where(improved, best_Vq, best_val)
            best_q = np.where(improved,
                              q_2d[:, :, None],
                              best_q)
            best_I = np.where(improved,
                              self.I_grid[best_iI],
                              best_I)

        # ----------------------------------------------------------
        # 4. Assemble outputs
        # ----------------------------------------------------------
        any_feasible = np.isfinite(best_val)
        # Non-preemptive default: firms default only when no action can satisfy
        # rollover feasibility. They do not strategically default just because
        # equity continuation value is below the bankruptcy payoff.
        continue_mask = any_feasible

        V_sz = np.where(continue_mask, best_val, V_def)
        q_sz = np.where(continue_mask, best_q, 0.0)
        I_sz = np.where(continue_mask, best_I, 0.0)
        d_sz = (~continue_mask).astype(np.int8)
        sd_sz = np.where(
            continue_mask,
            (q_sz < 1e-6).astype(np.int8),
            np.ones((n_R, n_K, n_B), dtype=np.int8),
        )

        # Handle depleted-reserve states (R ~ 0)
        R_small = self.R_grid < 1e-6
        if R_small.any():
            B_pos = self.B_grid > 1e-6
            mask_def = (R_small[:, None, None]
                        & B_pos[None, None, :]
                        & np.ones((1, n_K, 1), dtype=bool))
            mask_shut = np.broadcast_to(
                R_small[:, None, None], (n_R, n_K, n_B))
            V_sz = np.where(mask_def, V_def, V_sz)
            q_sz = np.where(mask_shut, 0.0, q_sz)
            I_sz = np.where(mask_shut, 0.0, I_sz)
            d_sz = np.where(mask_def, 1, d_sz).astype(np.int8)
            sd_sz = np.where(mask_shut, 1, sd_sz).astype(np.int8)

        return V_sz, q_sz, I_sz, d_sz, sd_sz

    # ------------------------------------------------------------------
    # VFI iteration
    # ------------------------------------------------------------------

    def iterate(self, v_snap_override: Optional[np.ndarray] = None) -> float:
        """
        One VFI iteration — fully vectorised, multi-threaded over (s, iz).

        Parameters
        ----------
        v_snap_override : ndarray, optional
            If provided, use this array as the continuation-value snapshot
            instead of the current self.V.  Used in backward-induction MPRE
            where V(tau-1) is the known external continuation.

        Returns the sup-norm of the value-function change (relative to self.V
        before the update; always 0.0 when v_snap_override is provided).
        """
        V_snap = self.V.copy() if v_snap_override is None else v_snap_override

        V_new = np.empty_like(self.V)
        q_new = np.empty_like(self.q_policy)
        I_new = np.empty_like(self.I_policy)
        d_new = np.empty_like(self.default_policy)
        sd_new = np.empty_like(self.shutdown_policy)

        def _task(s, iz):
            return s, iz, self._compute_slice(s, iz, V_snap)

        with ThreadPoolExecutor(max_workers=self._n_workers) as pool:
            futures = {
                pool.submit(_task, s, iz): (s, iz)
                for s in range(self.n_s)
                for iz in range(self.n_z)
            }
            for fut in as_completed(futures):
                s, iz, (V_sz, q_sz, I_sz, d_sz, sd_sz) = fut.result()
                V_new[:, :, :, s, iz] = V_sz
                q_new[:, :, :, s, iz] = q_sz
                I_new[:, :, :, s, iz] = I_sz
                d_new[:, :, :, s, iz] = d_sz
                sd_new[:, :, :, s, iz] = sd_sz

        sup_norm = float(np.max(np.abs(V_new - self.V)))

        self.V = V_new
        self.q_policy = q_new
        self.I_policy = I_new
        self.default_policy = d_new
        self.shutdown_policy = sd_new

        return sup_norm

    # ------------------------------------------------------------------
    # Full solve loop
    # ------------------------------------------------------------------

    def solve(self, verbose: bool = True,
              progress_interval: int = 10) -> SolverResult:
        """Solve the Bellman equation by value function iteration."""
        start = time.time()

        total = self.n_R * self.n_K * self.n_B * self.n_s * self.n_z
        if verbose:
            print(f"Solving Bellman equation "
                  f"(vectorised NumPy, {self._n_workers} threads)...")
            print(f"State space: {self.n_R}x{self.n_K}x{self.n_B}"
                  f"x2x{self.n_z} = {total:,}")

        converged = False
        sup_norm = np.inf
        for iteration in range(1, self.params.max_iter + 1):
            sup_norm = self.iterate()

            if verbose and iteration % progress_interval == 0:
                print(f"  Iter {iteration:4d}: sup norm = {sup_norm:.3e}"
                      f"  ({time.time()-start:.1f}s)")

            if sup_norm < self.params.tol:
                converged = True
                break

        elapsed = time.time() - start
        if verbose:
            if converged:
                print(f"Converged in {iteration} iterations ({elapsed:.1f}s)")
            else:
                print(f"Did not converge after {iteration} iterations  "
                      f"(sup norm = {sup_norm:.3e},  {elapsed:.1f}s)")

        return SolverResult(
            V=self.V.copy(),
            q_policy=self.q_policy.copy(),
            I_policy=self.I_policy.copy(),
            default_policy=self.default_policy.copy(),
            shutdown_policy=self.shutdown_policy.copy(),
            converged=converged,
            iterations=iteration,
            sup_norm=sup_norm,
            elapsed_time=elapsed,
        )

    def apply_bellman_once(self, V_continuation: np.ndarray) -> SolverResult:
        """
        Apply the Bellman operator exactly once using an external continuation.

        Used in the backward-induction Cournot MPRE with countdown state tau:
        at each tau we compute V(tau) = T[V(tau-1)] in a single pass rather
        than running VFI to convergence (V(tau-1) is already known).

        Parameters
        ----------
        V_continuation : ndarray of shape (n_R, n_K, n_B, 2, n_z)
            The continuation-value function V(tau-1), treated as fixed.

        Returns
        -------
        SolverResult with the updated policies.
        """
        if V_continuation.shape != self.V.shape:
            raise ValueError(
                f"V_continuation has shape {V_continuation.shape}, "
                f"expected {self.V.shape}"
            )
        start = time.time()
        self.iterate(v_snap_override=V_continuation)
        elapsed = time.time() - start
        return SolverResult(
            V=self.V.copy(),
            q_policy=self.q_policy.copy(),
            I_policy=self.I_policy.copy(),
            default_policy=self.default_policy.copy(),
            shutdown_policy=self.shutdown_policy.copy(),
            converged=True,
            iterations=1,
            sup_norm=0.0,
            elapsed_time=elapsed,
        )

    # ------------------------------------------------------------------
    # Policy lookup (used by Simulator)
    # ------------------------------------------------------------------

    def get_policy(self, R: float, K: float, B: float,
                   s: int, iz: int) -> Dict:
        """Nearest-grid-point policy lookup for simulation."""
        R = np.clip(R, self.R_min, self.R_max)
        K = np.clip(K, self.K_min, self.K_max)
        B = np.clip(B, self.B_min, self.B_max)

        iR = self._nearest_grid_index(self.R_grid, R)
        iK = self._nearest_grid_index(self.K_grid, K)
        iB = self._nearest_grid_index(self.B_grid, B)

        q = self.q_policy[iR, iK, iB, s, iz]
        I = self.I_policy[iR, iK, iB, s, iz]
        default = self.default_policy[iR, iK, iB, s, iz]
        shutdown = self.shutdown_policy[iR, iK, iB, s, iz]

        grid_max = min(self.R_grid[iR], self.capacity_grid[iK])
        actual_max = min(R, self.costs.capacity_limit(K))
        utilization = (q / grid_max) if grid_max > 1e-10 else 0.0
        q_scaled = np.clip(utilization * actual_max, 0.0, actual_max)

        return {
            'q': float(q_scaled),
            'I': float(I),
            'default': bool(default),
            'shutdown': bool(shutdown),
        }

    @staticmethod
    def _nearest_grid_index(grid: np.ndarray, value: float) -> int:
        """Return the index of the nearest point on a sorted one-dimensional grid."""
        idx = int(np.searchsorted(grid, value))
        if idx <= 0:
            return 0
        if idx >= len(grid):
            return len(grid) - 1
        left = idx - 1
        return left if abs(value - grid[left]) <= abs(grid[idx] - value) else idx

    # ------------------------------------------------------------------
    # Analysis helpers
    # ------------------------------------------------------------------

    def compute_default_regions(self, K_idx: int = None,
                                iz: int = None) -> Dict:
        if K_idx is None:
            K_idx = self.n_K // 2
        if iz is None:
            iz = self.n_z // 2

        regions = {}
        for s in range(2):
            d = self.default_policy[:, K_idx, :, s, iz]
            sd = self.shutdown_policy[:, K_idx, :, s, iz]
            reg = np.where(d, 2, np.where(sd, 1, 0)).astype(int)
            regions['H' if s == 0 else 'L'] = reg

        return {
            'regions': regions,
            'R_grid': self.R_grid,
            'B_grid': self.B_grid,
            'K': self.K_grid[K_idx],
            'z': self.z_grid[iz],
        }

    def extraction_policy_heatmap(self, s: int, iz: int,
                                  K_idx: int = None) -> Dict:
        if K_idx is None:
            K_idx = self.n_K // 2
        return {
            'q': self.q_policy[:, K_idx, :, s, iz],
            'R_grid': self.R_grid,
            'B_grid': self.B_grid,
            'K': self.K_grid[K_idx],
            's': s,
            'z': self.z_grid[iz],
        }


# Backward-compat alias
FastBellmanSolver = BellmanSolver
