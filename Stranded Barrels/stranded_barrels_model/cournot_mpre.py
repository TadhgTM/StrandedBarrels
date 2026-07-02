"""
Anonymous-Firm Cournot MPRE Solver

This module upgrades the stranded-barrels model from a single-firm
residual-demand problem to an anonymous-industry Cournot equilibrium.

Key idea
--------
Each firm solves a dynamic problem against an expected rivals' output
schedule Q_-i(s, z). A simulation step over many iid firms then updates
that schedule from the implied cross-sectional output. Iterating on that
mapping yields a mean-field / anonymous-firm Cournot equilibrium.

This is tractable and much cheaper than solving a full N-firm joint
state-space dynamic game.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from .bellman import BellmanSolver, SolverResult
    from .costs import CostFunction
    from .parameters import ModelParameters
    from .price_process import PriceProcess
except ImportError:
    from bellman import BellmanSolver, SolverResult
    from costs import CostFunction
    from parameters import ModelParameters
    from price_process import PriceProcess


@dataclass
class IIDFirmConfig:
    """Configuration for the anonymous-firm Cournot industry."""

    n_firms: int = 25
    n_cost_types: int = 3
    c1_std: float = 1.5

    reserve_mean_frac: float = 0.80
    reserve_std_frac: float = 0.10
    capacity_mean_frac: float = 0.65
    capacity_std_frac: float = 0.10

    # Leverage heterogeneity
    # n_leverage_types=1 → single beta draw (original behaviour)
    # n_leverage_types=2 → low-debt / high-debt buckets per cost type
    n_leverage_types: int = 1
    leverage_low_frac: float = 0.15   # low-debt target: B ≈ 15% of borrowing base
    leverage_high_frac: float = 0.50  # high-debt target: B ≈ 50% of borrowing base
    leverage_spread: float = 0.05     # Gaussian noise (fraction of BB) within each bucket

    debt_beta_a: float = 2.0
    debt_beta_b: float = 8.0
    initial_debt_price: Optional[float] = None

    horizon: int = 12
    simulation_paths: int = 20
    store_industry_paths: int = 6

    damping: float = 0.60
    mpre_tol: float = 0.25
    mpre_max_iter: int = 6
    seed: int = 42
    simulation_workers: Optional[int] = None

    def __post_init__(self):
        if self.n_firms < 1:
            raise ValueError("n_firms must be at least 1")
        if self.n_cost_types < 1:
            raise ValueError("n_cost_types must be at least 1")
        if self.simulation_paths < 1:
            raise ValueError("simulation_paths must be at least 1")
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1")
        if self.mpre_max_iter < 1:
            raise ValueError("mpre_max_iter must be at least 1")
        if not 0.0 < self.damping <= 1.0:
            raise ValueError("damping must be in (0, 1]")
        if self.mpre_tol <= 0:
            raise ValueError("mpre_tol must be positive")
        if self.initial_debt_price is not None and self.initial_debt_price <= 0:
            raise ValueError("initial_debt_price must be positive when supplied")
        if self.simulation_workers is not None and self.simulation_workers < 1:
            raise ValueError("simulation_workers must be at least 1 when supplied")


@dataclass
class CournotMPREOutcome:
    """Outputs from the anonymous-firm Cournot fixed-point solver."""

    converged: bool
    iterations: int
    max_diff: float
    rival_output_grid: np.ndarray
    total_output_grid: np.ndarray
    market_price_grid: np.ndarray
    type_costs: np.ndarray
    type_weights: np.ndarray
    default_rate: float
    cumulative_default_rate: float
    mean_stranded_share: float
    median_stranded_share: float
    solvers: List[BellmanSolver]
    sample_industry_paths: List[Dict[str, np.ndarray]]
    sample_total_output_path: np.ndarray
    sample_price_path: np.ndarray


class CournotMPRE:
    """
    Solve an anonymous-industry dynamic Cournot equilibrium.

    The common shock is (s, z). Firm heterogeneity enters through:
    - Fixed cost floor / lifting cost c1
    - Initial reserves
    - Initial capacity
    - Initial debt
    """

    def __init__(self, params: ModelParameters, config: Optional[IIDFirmConfig] = None):
        self.params = params
        self.config = config or IIDFirmConfig()
        self.price_proc = PriceProcess(params)
        self.base_price_grid = self.price_proc.price_grids

        (
            self.type_costs,        # full type c1 values  (n_cost × n_lev)
            self.type_weights,      # uniform weights       (n_cost × n_lev)
            self.type_leverage_fracs,  # target B/BB per type  (n_cost × n_lev) or None list
            self.type_solver_idx,   # maps full type → unique cost-type index
            self.unique_costs,      # unique c1 values      (n_cost,)
        ) = self._build_type_grid()

        # Full type params (cost function in simulation) — length n_cost × n_lev
        self.type_params = [replace(self.params, c1=float(c)) for c in self.type_costs]
        self.type_cost_functions = [CostFunction(p) for p in self.type_params]
        # Unique cost params (Bellman solvers) — length n_cost
        self.unique_type_params = [replace(self.params, c1=float(c)) for c in self.unique_costs]
        self.initial_debt_price = self._resolve_initial_debt_price()

    def _build_type_grid(self):
        """
        Build the (cost × leverage) type grid.

        When n_leverage_types == 1 the result is identical to the old
        _build_cost_types() behaviour (n_cost distinct types, beta-drawn debt).
        When n_leverage_types > 1 each cost level is paired with each leverage
        bucket, giving n_cost × n_lev firm archetypes.
        """
        n_c = max(1, self.config.n_cost_types)
        n_l = max(1, self.config.n_leverage_types)

        # Unique cost levels
        if n_c == 1:
            unique_costs = np.array([self.params.c1], dtype=float)
        else:
            centered = np.linspace(-1.0, 1.0, n_c)
            unique_costs = np.clip(
                self.params.c1 + self.config.c1_std * centered, 0.1, None
            )

        # Leverage targets (None means use the beta fallback)
        if n_l == 1:
            lev_fracs = [None]
        else:
            lev_fracs = list(np.linspace(
                self.config.leverage_low_frac,
                self.config.leverage_high_frac,
                n_l,
            ))

        # Build all (cost, leverage) combinations
        all_costs, all_lev_fracs, all_solver_idx = [], [], []
        for ci, cost in enumerate(unique_costs):
            for lev in lev_fracs:
                all_costs.append(cost)
                all_lev_fracs.append(lev)
                all_solver_idx.append(ci)

        n_full = len(all_costs)
        type_costs = np.array(all_costs, dtype=float)
        type_weights = np.full(n_full, 1.0 / n_full, dtype=float)
        type_solver_idx = np.array(all_solver_idx, dtype=int)
        return type_costs, type_weights, all_lev_fracs, type_solver_idx, unique_costs

    def _initial_rival_output_guess(self) -> np.ndarray:
        """
        Static Cournot-style guess based on average capacity and unique cost types.
        Leverage heterogeneity does not affect static output, so we iterate over
        unique cost types only.
        """
        avg_k = max(self.params.K_min, self.config.capacity_mean_frac * self.params.K_max)
        per_firm_q = np.zeros_like(self.base_price_grid)
        unique_weight = 1.0 / len(self.unique_type_params)

        for type_params in self.unique_type_params:
            costs = CostFunction(type_params)
            q_type = np.zeros_like(self.base_price_grid)
            for s in range(q_type.shape[0]):
                for iz in range(q_type.shape[1]):
                    q_type[s, iz] = self._static_cournot_quantity(
                        costs,
                        float(self.base_price_grid[s, iz]),
                        avg_k,
                    )
            per_firm_q += unique_weight * q_type

        return max(self.config.n_firms - 1, 0) * per_firm_q

    def _static_cournot_quantity(
        self,
        costs: CostFunction,
        P_bar: float,
        K: float,
    ) -> float:
        """Symmetric static Cournot quantity for a representative firm."""
        if P_bar <= costs.c1:
            return 0.0
        n = max(self.config.n_firms, 1)
        lambda_ = self.params.inverse_demand_slope
        mc_slope = costs.c2 / (K + costs.kappa_0)
        q_star = (P_bar - costs.c1) / max(lambda_ * (n + 1) + mc_slope, 1e-12)
        q_star = min(max(0.0, q_star), costs.feasible_extraction_limit(np.inf, K))
        market_price = max(self.params.price_floor, P_bar - lambda_ * n * q_star)
        profit = market_price * q_star - costs.extraction_cost(q_star, K)
        return q_star if profit > 0 else 0.0

    def _resolve_initial_debt_price(self) -> float:
        """
        Price used to scale initial reserve-based loans.

        The baseline model treats RBL debt as written against the pre-existing
        price deck.  Anticipated-shock runs pass this price into the post-shock
        solve so debt is not quietly reissued against the lower post-shock deck.
        """
        if self.config.initial_debt_price is not None:
            return float(max(self.params.price_floor, self.config.initial_debt_price))

        z_mid = self.params.n_z // 2
        return float(max(self.params.price_floor, self.base_price_grid[0, z_mid]))

    def _fill_unobserved_rival_output(
        self,
        simulated_grid: np.ndarray,
        obs_count: np.ndarray,
        fallback_grid: np.ndarray,
    ) -> np.ndarray:
        """
        Keep the previous fixed-point guess in states with no active-firm data.

        A zero in an unvisited state is a missing Monte Carlo observation, not
        evidence that rivals produce zero there. Treating it as literal output
        can create the all-default/overproduce two-cycle seen in small samples.
        """
        return np.where(obs_count > 0, simulated_grid, fallback_grid)

    def _implied_total_output(self, rival_output_grid: np.ndarray) -> np.ndarray:
        """Approximate total output implied by an anonymous rivals' schedule."""
        if self.config.n_firms <= 1:
            return np.zeros_like(rival_output_grid)
        scale = self.config.n_firms / (self.config.n_firms - 1.0)
        return scale * rival_output_grid

    def _fill_unobserved_total_output(
        self,
        simulated_grid: np.ndarray,
        obs_count: np.ndarray,
        rival_output_grid: np.ndarray,
    ) -> np.ndarray:
        """Fill state cells without market observations using the current MPRE guess."""
        fallback_grid = self._implied_total_output(rival_output_grid)
        return np.where(obs_count > 0, simulated_grid, fallback_grid)

    def _resolved_simulation_workers(self, n_tasks: int) -> int:
        """Resolve the worker count for path-level simulation."""
        if n_tasks <= 1:
            return 1
        configured = self.config.simulation_workers
        if configured is None:
            configured = os.cpu_count() or 1
        return max(1, min(int(configured), n_tasks))

    def _simulate_industry_path(
        self,
        path_idx: int,
        solvers: List[BellmanSolver],
        rng_seed: int,
    ) -> Dict[str, np.ndarray]:
        """Simulate one industry path and return local aggregates."""
        rng = np.random.default_rng(rng_seed)
        n_s, n_z = self.base_price_grid.shape

        rival_output_sum = np.zeros((n_s, n_z))
        firm_obs_count = np.zeros((n_s, n_z))
        total_output_sum = np.zeros((n_s, n_z))
        market_obs_count = np.zeros((n_s, n_z))

        price_seed = int(rng.integers(0, 2**31 - 1))
        price_path = self.price_proc.simulate_path(
            self.config.horizon, s0=0, z0=0.0, seed=price_seed
        )

        type_idx, R, K, B, initial_R = self._draw_initial_states(rng)
        alive = np.ones(self.config.n_firms, dtype=bool)
        stranded_reserves = np.full(self.config.n_firms, np.nan)
        path_output = np.zeros(self.config.horizon)
        path_price = np.zeros(self.config.horizon)
        path_mean_R = np.zeros(self.config.horizon)
        path_mean_B = np.zeros(self.config.horizon)
        path_active_share = np.zeros(self.config.horizon)

        first_period_defaults = 0
        total_defaults = 0

        for t in range(self.config.horizon):
            alive_start = alive.copy()
            s = int(price_path["s"][t])
            iz = int(np.argmin(np.abs(self.price_proc.z_grid - price_path["z"][t])))
            base_price = float(self.price_proc.get_price(s, iz))

            q = np.zeros(self.config.n_firms)
            I = np.zeros(self.config.n_firms)

            active_idx = np.where(alive)[0]
            for j in active_idx:
                policy = solvers[type_idx[j]].get_policy(R[j], K[j], B[j], s, iz)
                if policy["default"]:
                    alive[j] = False
                    stranded_reserves[j] = R[j]
                else:
                    q[j] = policy["q"]
                    I[j] = policy["I"]

            active_idx = np.where(alive)[0]
            total_output = float(q.sum())
            market_price = float(
                max(self.params.price_floor, base_price - self.params.inverse_demand_slope * total_output)
            )
            path_output[t] = total_output
            path_price[t] = market_price
            path_mean_R[t] = float(np.mean(R))
            path_mean_B[t] = float(np.mean(B))
            path_active_share[t] = float(np.mean(alive))

            if active_idx.size > 0:
                total_output_sum[s, iz] += total_output
                market_obs_count[s, iz] += 1.0
                rival_output_sum[s, iz] += np.sum(total_output - q[active_idx])
                firm_obs_count[s, iz] += float(active_idx.size)

            for j in active_idx:
                costs = self.type_cost_functions[type_idx[j]]
                cash_flow = (
                    market_price * q[j]
                    - costs.extraction_cost(q[j], K[j])
                    - costs.investment_cost(I[j])
                )
                R_next = max(0.0, R[j] - q[j])
                K_next = np.clip(
                    (1.0 - self.params.delta) * K[j] + I[j],
                    self.params.K_min,
                    self.params.K_max,
                )
                B_raw_next = (1.0 + self.params.r) * B[j] - cash_flow
                borrowing_base = self.params.theta * market_price * R_next

                if (
                    B_raw_next > borrowing_base + 1e-8
                    or B_raw_next > self.params.B_max + 1e-8
                ):
                    alive[j] = False
                    stranded_reserves[j] = R_next
                else:
                    R[j] = R_next
                    K[j] = K_next
                    B[j] = max(self.params.B_min, B_raw_next)

            if t == 0:
                first_period_defaults += int(np.sum(alive_start & ~alive))

        stranded_reserves = np.where(np.isnan(stranded_reserves), R, stranded_reserves)
        total_defaults += int(np.sum(~alive))

        return {
            "path_idx": np.array(path_idx, dtype=int),
            "rival_output_sum": rival_output_sum,
            "firm_obs_count": firm_obs_count,
            "total_output_sum": total_output_sum,
            "market_obs_count": market_obs_count,
            "first_period_defaults": np.array(first_period_defaults, dtype=float),
            "total_defaults": np.array(total_defaults, dtype=float),
            "stranded_share": stranded_reserves / np.maximum(initial_R, 1e-8),
            "path_output": path_output,
            "path_price": path_price,
            "path_mean_R": path_mean_R,
            "path_mean_B": path_mean_B,
            "path_active_share": path_active_share,
        }

    def _solve_type_problems(
        self,
        rival_output_grid: np.ndarray,
        warm_starts: Optional[List[SolverResult]] = None,
        verbose: bool = False,
    ) -> Tuple[List[BellmanSolver], List[SolverResult]]:
        """
        Solve one Bellman problem per *unique* cost type, then expand to the
        full (cost × leverage) type list for simulation.  warm_starts is indexed
        by unique cost type (length n_cost_types), not by the full type grid.
        """
        unique_solvers: List[BellmanSolver] = []
        unique_results: List[SolverResult] = []

        for idx, type_params in enumerate(self.unique_type_params):
            warm = None if warm_starts is None else warm_starts[idx]
            solver = BellmanSolver(
                type_params,
                rival_output_grid=rival_output_grid,
                warm_start=warm,
            )
            result = solver.solve(verbose=verbose, progress_interval=25)
            unique_solvers.append(solver)
            unique_results.append(result)

        # Expand: solvers[i] for full type i → unique solver for that cost level
        full_solvers = [unique_solvers[i] for i in self.type_solver_idx]
        return full_solvers, unique_results

    def _draw_initial_states(
        self, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Draw iid firm types and initial states.

        When n_leverage_types == 1, debt is drawn from the beta distribution
        (original behaviour).  When n_leverage_types > 1 each full type has a
        target leverage fraction (B / borrowing_base) drawn from a Gaussian
        centred on that target.
        """
        n = self.config.n_firms
        type_idx = rng.choice(len(self.type_costs), size=n, p=self.type_weights)

        R0 = np.clip(
            rng.normal(
                self.config.reserve_mean_frac * self.params.R_max,
                self.config.reserve_std_frac * self.params.R_max,
                size=n,
            ),
            self.params.R_min, self.params.R_max,
        )
        K0 = np.clip(
            rng.normal(
                self.config.capacity_mean_frac * self.params.K_max,
                self.config.capacity_std_frac * self.params.K_max,
                size=n,
            ),
            self.params.K_min, self.params.K_max,
        )

        initial_BB = self.params.theta * self.initial_debt_price * R0

        if self.config.n_leverage_types == 1:
            # Original: single beta draw, same for all types
            debt_draw = rng.beta(self.config.debt_beta_a, self.config.debt_beta_b, size=n)
            B0 = np.clip(debt_draw * initial_BB, self.params.B_min, self.params.B_max)
        else:
            # Type-specific leverage targets
            B0 = np.zeros(n)
            noise = rng.normal(0.0, self.config.leverage_spread, size=n)
            for j in range(n):
                lev_frac = self.type_leverage_fracs[type_idx[j]]
                B0[j] = np.clip(
                    (lev_frac + noise[j]) * initial_BB[j],
                    self.params.B_min, self.params.B_max,
                )

        return type_idx, R0.copy(), K0.copy(), B0.copy(), R0.copy()

    def _simulate_industry(
        self,
        solvers: List[BellmanSolver],
        seed: int,
    ) -> Dict[str, np.ndarray]:
        """
        Simulate many iid firms under a given policy profile and update rivals' output.
        """
        n_s, n_z = self.base_price_grid.shape
        total_firms = self.config.simulation_paths * self.config.n_firms
        rng = np.random.default_rng(seed)
        path_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(self.config.simulation_paths)]

        n_workers = self._resolved_simulation_workers(self.config.simulation_paths)
        if n_workers == 1:
            path_results = [self._simulate_industry_path(i, solvers, path_seeds[i]) for i in range(self.config.simulation_paths)]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [
                    pool.submit(self._simulate_industry_path, i, solvers, path_seeds[i])
                    for i in range(self.config.simulation_paths)
                ]
                path_results = [future.result() for future in as_completed(futures)]

        path_results.sort(key=lambda result: int(result["path_idx"]))

        rival_output_sum = np.zeros((n_s, n_z))
        firm_obs_count = np.zeros((n_s, n_z))
        total_output_sum = np.zeros((n_s, n_z))
        market_obs_count = np.zeros((n_s, n_z))
        all_stranded_shares: List[np.ndarray] = []
        first_period_defaults = 0.0
        total_defaults = 0.0
        sample_industry_paths: List[Dict[str, np.ndarray]] = []
        sample_total_output_path = np.zeros(self.config.horizon)
        sample_price_path = np.zeros(self.config.horizon)

        for result in path_results:
            rival_output_sum += result["rival_output_sum"]
            firm_obs_count += result["firm_obs_count"]
            total_output_sum += result["total_output_sum"]
            market_obs_count += result["market_obs_count"]
            first_period_defaults += float(result["first_period_defaults"])
            total_defaults += float(result["total_defaults"])
            all_stranded_shares.append(result["stranded_share"])
            if int(result["path_idx"]) < self.config.store_industry_paths:
                sample_industry_paths.append(
                    {
                        "t": np.arange(self.config.horizon),
                        "output": result["path_output"].copy(),
                        "price": result["path_price"].copy(),
                        "mean_reserves": result["path_mean_R"].copy(),
                        "mean_debt": result["path_mean_B"].copy(),
                        "active_share": result["path_active_share"].copy(),
                    }
                )
                if int(result["path_idx"]) == 0:
                    sample_total_output_path = result["path_output"].copy()
                    sample_price_path = result["path_price"].copy()

        stranded_shares = np.concatenate(all_stranded_shares) if all_stranded_shares else np.array([])
        rival_output_grid = np.divide(rival_output_sum, firm_obs_count, out=np.zeros_like(rival_output_sum), where=firm_obs_count > 0)
        total_output_grid = np.divide(total_output_sum, market_obs_count, out=np.zeros_like(total_output_sum), where=market_obs_count > 0)

        return {
            "rival_output_grid": rival_output_grid,
            "total_output_grid": total_output_grid,
            "firm_obs_count": firm_obs_count,
            "market_obs_count": market_obs_count,
            "default_rate": np.array(first_period_defaults / max(total_firms, 1), dtype=float),
            "cumulative_default_rate": np.array(total_defaults / max(total_firms, 1), dtype=float),
            "mean_stranded_share": np.array(np.mean(stranded_shares), dtype=float),
            "median_stranded_share": np.array(np.median(stranded_shares), dtype=float),
            "sample_industry_paths": sample_industry_paths,
            "sample_total_output_path": sample_total_output_path,
            "sample_price_path": sample_price_path,
        }

    def solve(self, verbose: bool = True) -> CournotMPREOutcome:
        """
        Iterate on the anonymous rivals' output schedule until convergence.
        """
        rival_output_guess = self._initial_rival_output_guess()
        warm_starts: Optional[List[SolverResult]] = None
        converged = False
        max_diff = np.inf
        latest_summary: Dict[str, np.ndarray] = {}
        solvers: List[BellmanSolver] = []
        # The simulation map has a sharp default discontinuity. Large moves
        # toward the new Monte Carlo estimate can jump across it and create a
        # high-output/all-default two-cycle, so cap the effective relaxation.
        relaxation = min(self.config.damping, 0.2)

        for it in range(1, self.config.mpre_max_iter + 1):
            if verbose:
                print(f"MPRE iteration {it}/{self.config.mpre_max_iter}")

            solvers, warm_starts = self._solve_type_problems(
                rival_output_guess, warm_starts=warm_starts, verbose=False
            )
            latest_summary = self._simulate_industry(
                solvers, seed=self.config.seed
            )

            rival_output_new = self._fill_unobserved_rival_output(
                latest_summary["rival_output_grid"],
                latest_summary["firm_obs_count"],
                rival_output_guess,
            )
            latest_summary["rival_output_grid"] = rival_output_new
            rival_output_next = (
                relaxation * rival_output_new
                + (1.0 - relaxation) * rival_output_guess
            )
            max_diff = float(np.max(np.abs(rival_output_next - rival_output_guess)))
            rival_output_guess = rival_output_next

            if verbose:
                default_rate = float(latest_summary["default_rate"])
                mean_stranded = float(latest_summary["mean_stranded_share"])
                print(
                    f"  max damped |ΔQ_-| = {max_diff:.3f} | "
                    f"default rate = {default_rate:.1%} | mean stranded = {mean_stranded:.1%}"
                )

            if max_diff < self.config.mpre_tol:
                converged = True
                break

        # Refresh once at the returned rivals' schedule so policies, diagnostics,
        # and the reported grid all refer to the same fixed-point iterate.
        solvers, warm_starts = self._solve_type_problems(
            rival_output_guess, warm_starts=warm_starts, verbose=False
        )
        latest_summary = self._simulate_industry(solvers, seed=self.config.seed)
        mapped_rivals = self._fill_unobserved_rival_output(
            latest_summary["rival_output_grid"],
            latest_summary["firm_obs_count"],
            rival_output_guess,
        )
        latest_summary["rival_output_grid"] = mapped_rivals
        max_diff = float(relaxation * np.max(np.abs(mapped_rivals - rival_output_guess)))
        # Only upgrade False → True; never override a loop-confirmed convergence
        # with a potentially-noisy single-shot refresh residual.
        if not converged:
            converged = max_diff < self.config.mpre_tol

        total_output_grid = self._fill_unobserved_total_output(
            latest_summary["total_output_grid"],
            latest_summary["market_obs_count"],
            rival_output_guess,
        )
        market_price_grid = np.maximum(
            self.params.price_floor,
            self.base_price_grid - self.params.inverse_demand_slope * total_output_grid,
        )

        # For the outcome, expose unique-cost solvers and costs so visualisation
        # shows one panel per distinct cost level, not one per (cost×leverage) cell.
        unique_solvers = [solvers[i] for i, idx in enumerate(self.type_solver_idx)
                          if i == 0 or self.type_solver_idx[i] != self.type_solver_idx[i - 1]]

        return CournotMPREOutcome(
            converged=converged,
            iterations=it,
            max_diff=max_diff,
            rival_output_grid=rival_output_guess,
            total_output_grid=total_output_grid,
            market_price_grid=market_price_grid,
            type_costs=self.unique_costs.copy(),
            type_weights=np.full(len(self.unique_costs), 1.0 / len(self.unique_costs)),
            default_rate=float(latest_summary["default_rate"]),
            cumulative_default_rate=float(latest_summary["cumulative_default_rate"]),
            mean_stranded_share=float(latest_summary["mean_stranded_share"]),
            median_stranded_share=float(latest_summary["median_stranded_share"]),
            solvers=unique_solvers,
            sample_industry_paths=list(latest_summary["sample_industry_paths"]),
            sample_total_output_path=latest_summary["sample_total_output_path"].copy(),
            sample_price_path=latest_summary["sample_price_path"].copy(),
        )
