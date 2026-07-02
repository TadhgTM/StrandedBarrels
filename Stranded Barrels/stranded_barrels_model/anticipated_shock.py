"""
Anticipated Demand Shocks in a Cournot Model of Levered Oil Extraction

Extends the baseline Cournot MPRE with a countdown state
    tau ∈ {0, 1, ..., tau_bar}
representing periods until a publicly announced, permanent demand reduction
arrives at tau = 0.

Solution algorithm — backward induction over tau
-------------------------------------------------jj--
Step 0  (post-shock MPRE)
    Solve the infinite-horizon Cournot MPRE under post-shock demand parameters
    (mu_H_post, mu_L_post).  This is just the existing CournotMPRE model.
    Produces  V^post_type  and  Q^post_{-i}(s, z)  for each cost type.

Step 1  (terminal countdown value)
    Set  V(tau=0) = V^post  and  Q_{-i}(s,z,tau=0) = Q^post_{-i}(s,z).

Step 2  (backward induction)
    For tau = 1, 2, ..., tau_bar:
      (a) Initialise rivals' schedule Q_{-i}^{(0)}(s,z,tau) from tau-1 solution.
      (b) MPRE fixed-point loop (MPRE iterations indexed n):
            - For each cost type, apply ONE Bellman pass using
              V(tau-1) as the external continuation and rivals'
              Q_{-i}^{(n)}(s,z,tau) as the equilibrium guess.
              This is a single operator application, not iterative VFI,
              because V(tau-1) is already known.
            - Simulate the cross-section to get updated Q_{-i}^{new}.
            - Damp: Q_{-i}^{(n+1)} = gamma * Q_{-i}^{new} + (1-gamma) * Q_{-i}^{(n)}.
            - Check convergence.
      (c) Store V(tau) and Q^*_{-i}(s,z,tau).

Lender variants
---------------
Variant A — myopic lenders (default)
    Borrowing base uses the current spot market price P*(s,z,tau).

Variant B — forward-looking lenders
    Borrowing base uses the blended price

        P_tilde(s,z,tau) = P_bar_pre(s,z) * [1 - beta^tau * (1 - exp(-Delta))]

    which smoothly contracts toward P_bar_post as tau -> 0.  Implemented by
    passing a precomputed bb_price_grid to BellmanSolver.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from .bellman import BellmanSolver, SolverResult
    from .cournot_mpre import CournotMPRE, CournotMPREOutcome, IIDFirmConfig
    from .parameters import ModelParameters
    from .price_process import PriceProcess
    from .costs import CostFunction
except ImportError:
    from bellman import BellmanSolver, SolverResult
    from cournot_mpre import CournotMPRE, CournotMPREOutcome, IIDFirmConfig
    from parameters import ModelParameters
    from price_process import PriceProcess
    from costs import CostFunction


# ---------------------------------------------------------------------------
# Parameter dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnticipatedShockParams:
    """
    Parameters for the announced-demand-reduction extension.

    Attributes
    ----------
    tau_bar : int
        Maximum countdown horizon (number of periods the shock is announced
        in advance).  The state space expands by a factor of tau_bar + 1.
    Delta : float
        Magnitude of the log-price intercept reduction.
        P_bar_post(s,z) = P_bar_pre(s,z) * exp(-Delta).
    mu_H_post : float, optional
        Post-shock log-price intercept in the high regime.
        Defaults to params.mu_H - Delta.
    mu_L_post : float, optional
        Post-shock log-price intercept in the low regime.
        Defaults to params.mu_L - Delta.
    lender_type : str
        'myopic'         — Variant A: BB uses current spot price.
        'forward_looking'— Variant B: BB uses discounted-average blended price.
    """

    tau_bar: int = 10
    Delta: float = 1.0
    mu_H_post: Optional[float] = None
    mu_L_post: Optional[float] = None
    lender_type: str = 'myopic'   # 'myopic' | 'forward_looking'

    def __post_init__(self):
        assert self.tau_bar >= 1, "tau_bar must be at least 1"
        assert self.Delta >= 0,   "Delta (demand reduction) must be non-negative"
        assert self.lender_type in ('myopic', 'forward_looking'), (
            "lender_type must be 'myopic' or 'forward_looking'"
        )

    def get_post_shock_params(self, base_params: ModelParameters) -> ModelParameters:
        """Return ModelParameters with post-shock price intercepts."""
        mu_H_post = (self.mu_H_post if self.mu_H_post is not None
                     else base_params.mu_H - self.Delta)
        mu_L_post = (self.mu_L_post if self.mu_L_post is not None
                     else base_params.mu_L - self.Delta)
        return replace(base_params, mu_H=mu_H_post, mu_L=mu_L_post)

    def forward_looking_bb_price_grid(
        self,
        tau: int,
        base_price_grids_pre: np.ndarray,
        beta: float,
    ) -> np.ndarray:
        """
        Compute the forward-looking lender BB price for each (s, z) state.

        P_tilde(s,z,tau) = P_bar_pre(s,z) * (1 - beta^tau * (1 - exp(-Delta)))

        At tau=0 this equals P_bar_post; as tau -> inf it approaches P_bar_pre.

        Parameters
        ----------
        base_price_grids_pre : ndarray (2, n_z)
            Pre-shock price intercepts P_bar_pre[s, iz] = exp(mu_s_pre + z[iz]).
        """
        weight_post = (beta ** tau) * (1.0 - np.exp(-self.Delta))
        return base_price_grids_pre * (1.0 - weight_post)

    def demand_loss_statistic(
        self,
        P_bar_pre: float,
        beta: float,
    ) -> float:
        """
        Expected discounted demand loss L(tau, Delta).

            L = beta^tau / (1 - beta) * P_bar_pre * (1 - exp(-Delta))

        Two announcements (Delta1, tau1) and (Delta2, tau2) with the same L
        should produce similar equilibrium responses absent financial frictions.
        """
        return (beta ** self.tau_bar) / (1.0 - beta) * P_bar_pre * (1.0 - np.exp(-self.Delta))


# ---------------------------------------------------------------------------
# Outcome dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnticipatedShockOutcome:
    """
    Full results from the backward-induction Cournot MPRE with countdown.

    Lists are indexed by tau:  index 0 = post-shock (tau=0),
    index k = k periods before the shock (tau=k).

    Attributes
    ----------
    post_shock_outcome : CournotMPREOutcome
        The baseline Cournot MPRE under post-shock demand.
    pre_news_outcome : CournotMPREOutcome, optional
        The baseline no-announcement Cournot MPRE under pre-shock demand.
    rival_output_grids : list of ndarray (2, n_z)
        Equilibrium Q_{-i}(s,z,tau) at each countdown level.
    total_output_grids : list of ndarray (2, n_z)
        Equilibrium Q_total(s,z,tau) = n_firms / (n_firms-1) * Q_{-i}.
    market_price_grids : list of ndarray (2, n_z)
        Equilibrium P*(s,z,tau) = max(P_floor, P_bar(tau) - lambda*Q_total).
    default_rates : list of float
    mean_stranded_shares : list of float
    converged_by_tau : list of bool
    mpre_iters_by_tau : list of int
    solvers_by_tau : list of list of BellmanSolver
        solvers_by_tau[tau][type_idx].
    type_costs : ndarray
    type_weights : ndarray
    params : ModelParameters
    shock_params : AnticipatedShockParams
    elapsed_time : float
    """

    post_shock_outcome: CournotMPREOutcome
    rival_output_grids: List[np.ndarray]
    total_output_grids: List[np.ndarray]
    market_price_grids: List[np.ndarray]
    default_rates: List[float]
    mean_stranded_shares: List[float]
    converged_by_tau: List[bool]
    mpre_iters_by_tau: List[int]
    solvers_by_tau: List[List[BellmanSolver]]
    type_costs: np.ndarray
    type_weights: np.ndarray
    params: ModelParameters
    shock_params: AnticipatedShockParams
    elapsed_time: float
    pre_news_outcome: Optional[CournotMPREOutcome] = None

    @property
    def tau_bar(self) -> int:
        return self.shock_params.tau_bar

    def price_path(self, s: int = 0, iz: int = None) -> np.ndarray:
        """
        Equilibrium market-price intercept path from tau_bar down to tau=0.

        Returns array of length tau_bar+1, index k = tau=k.
        """
        if iz is None:
            iz = len(self.market_price_grids[0][s]) // 2
        return np.array([self.market_price_grids[tau][s, iz]
                         for tau in range(self.tau_bar + 1)])

    def output_path(self, s: int = 0, iz: int = None) -> np.ndarray:
        """Equilibrium total output path from tau_bar down to tau=0."""
        if iz is None:
            iz = len(self.total_output_grids[0][s]) // 2
        return np.array([self.total_output_grids[tau][s, iz]
                         for tau in range(self.tau_bar + 1)])

    def summary_table(self) -> str:
        """Print a compact summary table across tau values."""
        lines = [
            f"{'tau':>4}  {'Q_total':>9}  {'P_market':>9}  "
            f"{'def_rate':>8}  {'stranded':>8}  {'converged':>9}"
        ]
        if self.pre_news_outcome is not None:
            n_z_mid = self.pre_news_outcome.total_output_grid.shape[1] // 2
            Q = self.pre_news_outcome.total_output_grid[0, n_z_mid]
            P = self.pre_news_outcome.market_price_grid[0, n_z_mid]
            dr = self.pre_news_outcome.default_rate
            ss = self.pre_news_outcome.mean_stranded_share
            cv = 'yes' if self.pre_news_outcome.converged else 'no'
            lines.append(
                f"{'news-1':>4}  {Q:>9.3f}  {P:>9.3f}  "
                f"{dr:>8.2%}  {ss:>8.2%}  {cv:>9}"
            )
        for tau in range(self.tau_bar + 1):
            n_z_mid = self.total_output_grids[tau].shape[1] // 2
            Q = self.total_output_grids[tau][0, n_z_mid]
            P = self.market_price_grids[tau][0, n_z_mid]
            dr = self.default_rates[tau]
            ss = self.mean_stranded_shares[tau]
            cv = 'yes' if self.converged_by_tau[tau] else 'no'
            lines.append(
                f"{tau:>4}  {Q:>9.3f}  {P:>9.3f}  {dr:>8.2%}  {ss:>8.2%}  {cv:>9}"
            )
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class AnticipatedShockMPRE:
    """
    Backward-induction Cournot MPRE with countdown to announced demand shock.

    Parameters
    ----------
    params : ModelParameters
        Pre-shock model parameters.
    shock_params : AnticipatedShockParams
        Announcement / shock parameters.
    config : IIDFirmConfig, optional
        Industry simulation configuration (shared with CournotMPRE).
    """

    def __init__(
        self,
        params: ModelParameters,
        shock_params: AnticipatedShockParams,
        config: Optional[IIDFirmConfig] = None,
    ):
        self.params = params
        self.shock_params = shock_params
        self.config = config or IIDFirmConfig()

        self.price_proc = PriceProcess(params)
        self.base_price_grid_pre = self.price_proc.price_grids  # (2, n_z) pre-shock

        # Cost × leverage type grid (mirrors CournotMPRE._build_type_grid)
        (
            self.type_costs,
            self.type_weights,
            self.type_leverage_fracs,
            self.type_solver_idx,
            self.unique_costs,
        ) = self._build_type_grid()
        # Full type params indexed by full type (length n_cost × n_lev)
        self.type_params_pre = [
            replace(self.params, c1=float(c)) for c in self.type_costs
        ]
        self.type_cost_functions = [CostFunction(p) for p in self.type_params_pre]
        # Unique cost params for Bellman passes (length n_cost only)
        self.unique_type_params_pre = [
            replace(self.params, c1=float(c)) for c in self.unique_costs
        ]
        self.initial_debt_price = self._resolve_initial_debt_price()

    def _resolved_simulation_workers(self, n_tasks: int) -> int:
        """Resolve the worker count for path-level simulation."""
        if n_tasks <= 1:
            return 1
        configured = self.config.simulation_workers
        if configured is None:
            configured = os.cpu_count() or 1
        return max(1, min(int(configured), n_tasks))

    def _simulate_cross_section_path(
        self,
        path_idx: int,
        solvers: List[BellmanSolver],
        rng_seed: int,
    ) -> Dict[str, np.ndarray]:
        """Simulate one cross-section path and return local aggregates."""
        cfg = self.config
        rng = np.random.default_rng(rng_seed)
        n_s, n_z = self.base_price_grid_pre.shape

        rival_output_sum = np.zeros((n_s, n_z))
        firm_obs_count = np.zeros((n_s, n_z))
        total_output_sum = np.zeros((n_s, n_z))
        market_obs_count = np.zeros((n_s, n_z))

        price_seed = int(rng.integers(0, 2 ** 31 - 1))
        price_path = self.price_proc.simulate_path(
            cfg.horizon, s0=0, z0=0.0, seed=price_seed
        )
        type_idx, R, K, B, initial_R = self._draw_initial_states(rng)
        alive = np.ones(cfg.n_firms, dtype=bool)
        stranded_reserves = np.full(cfg.n_firms, np.nan)

        first_period_defaults = 0
        total_defaults = 0

        for t in range(cfg.horizon):
            alive_start = alive.copy()
            s = int(price_path["s"][t])
            iz = int(np.argmin(np.abs(self.price_proc.z_grid - price_path["z"][t])))
            base_price = float(self.price_proc.get_price(s, iz))

            q_arr = np.zeros(cfg.n_firms)
            I_arr = np.zeros(cfg.n_firms)

            active_idx = np.where(alive)[0]
            for j in active_idx:
                pol = solvers[type_idx[j]].get_policy(R[j], K[j], B[j], s, iz)
                if pol["default"]:
                    alive[j] = False
                    stranded_reserves[j] = R[j]
                else:
                    q_arr[j] = pol["q"]
                    I_arr[j] = pol["I"]

            active_idx = np.where(alive)[0]
            total_output = float(q_arr.sum())
            market_price = float(max(
                self.params.price_floor,
                base_price - self.params.inverse_demand_slope * total_output,
            ))

            if active_idx.size > 0:
                total_output_sum[s, iz] += total_output
                market_obs_count[s, iz] += 1.0
                rival_output_sum[s, iz] += np.sum(total_output - q_arr[active_idx])
                firm_obs_count[s, iz] += float(active_idx.size)

            for j in active_idx:
                cf_fn = self.type_cost_functions[type_idx[j]]
                cash_flow = (
                    market_price * q_arr[j]
                    - cf_fn.extraction_cost(q_arr[j], K[j])
                    - cf_fn.investment_cost(I_arr[j])
                )
                R_next = max(0.0, R[j] - q_arr[j])
                K_next = np.clip(
                    (1.0 - self.params.delta) * K[j] + I_arr[j],
                    self.params.K_min, self.params.K_max,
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
        }

    # ------------------------------------------------------------------
    # Public solve
    # ------------------------------------------------------------------

    def solve(
        self,
        verbose: bool = True,
        solve_pre_news: bool = False,
    ) -> AnticipatedShockOutcome:
        """
        Run the full backward-induction MPRE.

        Returns
        -------
        AnticipatedShockOutcome
        """
        t_start = time.time()

        # ---- Step 0: post-shock MPRE (tau = 0) -------------------------
        if verbose:
            print("=" * 60)
            print(f"Anticipated Shock MPRE  "
                  f"(tau_bar={self.shock_params.tau_bar}, "
                  f"Delta={self.shock_params.Delta:.2f}, "
                  f"lender={self.shock_params.lender_type})")
            print("=" * 60)

        pre_news_outcome = None
        debt_config = replace(
            self.config,
            initial_debt_price=self.initial_debt_price,
        )
        if solve_pre_news:
            if verbose:
                print("\n[pre-news] Solving no-announcement MPRE...")
            pre_news_mpre = CournotMPRE(self.params, debt_config)
            pre_news_outcome = pre_news_mpre.solve(verbose=verbose)

        if verbose:
            print("\n[tau=0] Solving post-shock MPRE...")

        post_shock_params = self.shock_params.get_post_shock_params(self.params)
        post_shock_mpre = CournotMPRE(post_shock_params, debt_config)
        post_shock_outcome = post_shock_mpre.solve(verbose=verbose)

        # ---- Initialise storage ----------------------------------------
        # tau index 0 = post-shock state (tau=0)
        # V_by_type tracks unique-cost value functions (length n_cost).
        # post_shock_outcome.solvers already stores unique solvers after the
        # CournotMPRE refactor.
        V_by_type: List[np.ndarray] = [
            solver.V for solver in post_shock_outcome.solvers
        ]

        # Seed tau=1 with the PRE-SHOCK static Cournot guess, not the
        # post-shock equilibrium Q.  The post-shock MPRE can collapse to a
        # near-zero all-default estimate, which makes tau>0 solve like a
        # monopoly and then overproduce in simulation.
        Q_minus_i: np.ndarray = self._initial_rival_output_guess()

        # Build total output and price grids from post-shock outcome
        total_grid_0 = post_shock_outcome.total_output_grid.copy()
        price_grid_0 = post_shock_outcome.market_price_grid.copy()

        rival_output_grids = [post_shock_outcome.rival_output_grid.copy()]
        total_output_grids = [total_grid_0]
        market_price_grids = [price_grid_0]
        default_rates      = [post_shock_outcome.default_rate]
        mean_stranded      = [post_shock_outcome.mean_stranded_share]
        converged_by_tau   = [post_shock_outcome.converged]
        mpre_iters_by_tau  = [post_shock_outcome.iterations]
        # Expand unique post-shock solvers to full type list for simulate_countdown_path
        _post_unique = list(post_shock_outcome.solvers)
        solvers_by_tau = [[_post_unique[i] for i in self.type_solver_idx]]

        # ---- Step 2: backward induction over tau = 1 … tau_bar ---------
        for tau in range(1, self.shock_params.tau_bar + 1):
            if verbose:
                print(f"\n[tau={tau}] Backward-induction MPRE step...")

            (V_tau, Q_tau,
             total_tau, price_tau,
             dr_tau, ss_tau,
             cvg_tau, n_iter_tau,
             slvs_tau) = self._solve_tau_step(
                tau=tau,
                V_prev_by_type=V_by_type,
                rival_output_init=Q_minus_i,
                verbose=verbose,
            )

            # Update rolling state for next tau level
            V_by_type = V_tau
            Q_minus_i = Q_tau

            rival_output_grids.append(Q_tau.copy())
            total_output_grids.append(total_tau.copy())
            market_price_grids.append(price_tau.copy())
            default_rates.append(dr_tau)
            mean_stranded.append(ss_tau)
            converged_by_tau.append(cvg_tau)
            mpre_iters_by_tau.append(n_iter_tau)
            solvers_by_tau.append(slvs_tau)

        elapsed = time.time() - t_start
        if verbose:
            print(f"\nCompleted backward induction in {elapsed:.1f}s")

        return AnticipatedShockOutcome(
            post_shock_outcome=post_shock_outcome,
            rival_output_grids=rival_output_grids,
            total_output_grids=total_output_grids,
            market_price_grids=market_price_grids,
            default_rates=default_rates,
            mean_stranded_shares=mean_stranded,
            converged_by_tau=converged_by_tau,
            mpre_iters_by_tau=mpre_iters_by_tau,
            solvers_by_tau=solvers_by_tau,
            type_costs=self.type_costs.copy(),
            type_weights=self.type_weights.copy(),
            params=self.params,
            shock_params=self.shock_params,
            elapsed_time=elapsed,
            pre_news_outcome=pre_news_outcome,
        )

    # ------------------------------------------------------------------
    # Per-tau MPRE fixed-point
    # ------------------------------------------------------------------

    def _solve_tau_step(
        self,
        tau: int,
        V_prev_by_type: List[np.ndarray],
        rival_output_init: np.ndarray,
        verbose: bool,
    ) -> Tuple:
        """
        MPRE fixed-point at a single tau level.

        At each MPRE iteration we apply the Bellman operator ONCE per cost type
        (using V(tau-1) as the fixed external continuation), simulate the
        cross-section to update rivals' output, then damp and check convergence.

        Returns
        -------
        (V_by_type, Q_star, total_output_grid, market_price_grid,
         default_rate, mean_stranded, converged, n_iter, solvers)
        """
        cfg = self.config
        Q_guess = rival_output_init.copy()

        # Precompute BB price grid for forward-looking lenders at this tau
        bb_price_grid = None
        if self.shock_params.lender_type == 'forward_looking':
            bb_price_grid = self.shock_params.forward_looking_bb_price_grid(
                tau=tau,
                base_price_grids_pre=self.base_price_grid_pre,
                beta=self.params.beta,
            )

        converged = False
        solvers_final: List[BellmanSolver] = []
        latest_sim: Dict = {}
        rng_seed = cfg.seed + tau * 1000  # deterministic per tau
        max_diff = np.inf
        # The simulation map has a sharp default discontinuity. Large moves
        # toward the new Monte Carlo estimate can jump across it and create a
        # high-output/all-default two-cycle, so cap the effective relaxation.
        relaxation = min(cfg.damping, 0.2)

        # Require at least 10 inner-MPRE iterations before declaring convergence.
        # With the warm start from the previous tau's equilibrium and the tight
        # relaxation cap (0.2), small step sizes can satisfy the tolerance after
        # 1-2 iterations even when the true tau-specific equilibrium is far away.
        # 10 iters is roughly enough to traverse 90% of the initial Q gap at this
        # relaxation, ensuring the per-tau fixed point is genuinely found.
        min_iter = 10

        for it in range(1, cfg.mpre_max_iter + 1):
            # ---- Apply one Bellman pass per *unique* cost type ----------
            unique_solvers: List[BellmanSolver] = []
            for type_params, V_cont in zip(self.unique_type_params_pre, V_prev_by_type):
                solver = BellmanSolver(
                    type_params,
                    rival_output_grid=Q_guess,
                    bb_price_grid=bb_price_grid,
                )
                solver.apply_bellman_once(V_cont)
                unique_solvers.append(solver)

            # Expand to full type list for simulation
            solvers_this = [unique_solvers[i] for i in self.type_solver_idx]

            # ---- Simulate cross-section --------------------------------
            latest_sim = self._simulate_cross_section(
                solvers_this, seed=rng_seed
            )
            Q_new = self._fill_unobserved_rival_output(
                latest_sim['rival_output_grid'],
                latest_sim['firm_obs_count'],
                Q_guess,
            )
            latest_sim['rival_output_grid'] = Q_new

            Q_next = relaxation * Q_new + (1.0 - relaxation) * Q_guess
            max_diff = float(np.max(np.abs(Q_next - Q_guess)))
            Q_guess = Q_next

            if verbose:
                dr = float(latest_sim['default_rate'])
                ss = float(latest_sim['mean_stranded_share'])
                print(
                    f"  MPRE iter {it}: |ΔQ_{{-i}}| = {max_diff:.3f} | "
                    f"default = {dr:.1%} | stranded = {ss:.1%}"
                )

            solvers_final = solvers_this
            if it >= min_iter and max_diff < cfg.mpre_tol:
                converged = True
                break

        # Refresh once at the returned rivals' schedule so V(tau), policies,
        # and reported diagnostics are computed from the same fixed-point guess.
        unique_solvers_final: List[BellmanSolver] = []
        for type_params, V_cont in zip(self.unique_type_params_pre, V_prev_by_type):
            solver = BellmanSolver(
                type_params,
                rival_output_grid=Q_guess,
                bb_price_grid=bb_price_grid,
            )
            solver.apply_bellman_once(V_cont)
            unique_solvers_final.append(solver)

        solvers_final = [unique_solvers_final[i] for i in self.type_solver_idx]
        latest_sim = self._simulate_cross_section(solvers_final, seed=rng_seed)
        Q_mapped = self._fill_unobserved_rival_output(
            latest_sim['rival_output_grid'],
            latest_sim['firm_obs_count'],
            Q_guess,
        )
        latest_sim['rival_output_grid'] = Q_mapped
        max_diff = float(relaxation * np.max(np.abs(Q_mapped - Q_guess)))
        # Only upgrade False → True; never override a loop-confirmed convergence
        # with a potentially-noisy single-shot refresh residual.
        if not converged:
            converged = max_diff < cfg.mpre_tol

        # Compute equilibrium market price from converged total output
        total_out = self._fill_unobserved_total_output(
            latest_sim.get('total_output_grid', Q_guess),
            latest_sim.get('market_obs_count', np.zeros_like(Q_guess)),
            Q_guess,
        )
        market_price = np.maximum(
            self.params.price_floor,
            self.base_price_grid_pre - self.params.inverse_demand_slope * total_out,
        )

        # V tracked per unique cost type; solvers_by_tau stores full expansion
        V_tau = [s.V for s in unique_solvers_final]

        return (
            V_tau,
            Q_guess,
            total_out,
            market_price,
            float(latest_sim.get('default_rate', 0.0)),
            float(latest_sim.get('mean_stranded_share', 0.0)),
            converged,
            it,
            solvers_final,   # full expansion — used in simulate_countdown_path
        )

    # ------------------------------------------------------------------
    # Cross-section simulation (mirrors CournotMPRE._simulate_industry)
    # ------------------------------------------------------------------

    def _simulate_cross_section(
        self,
        solvers: List[BellmanSolver],
        seed: int,
    ) -> Dict[str, np.ndarray]:
        """
        Simulate many iid firms under the current policy profile and aggregate
        rivals' output Q_{-i}(s,z) — used inside the MPRE fixed-point loop.

        Mirrors CournotMPRE._simulate_industry closely so the MPRE iteration
        behaves consistently with the baseline model.
        """
        n_s, n_z = self.base_price_grid_pre.shape
        cfg = self.config
        rng = np.random.default_rng(seed)
        path_seeds = [int(rng.integers(0, 2 ** 31 - 1)) for _ in range(cfg.simulation_paths)]

        n_workers = self._resolved_simulation_workers(cfg.simulation_paths)
        if n_workers == 1:
            path_results = [self._simulate_cross_section_path(i, solvers, path_seeds[i]) for i in range(cfg.simulation_paths)]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [
                    pool.submit(self._simulate_cross_section_path, i, solvers, path_seeds[i])
                    for i in range(cfg.simulation_paths)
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

        for result in path_results:
            rival_output_sum += result["rival_output_sum"]
            firm_obs_count += result["firm_obs_count"]
            total_output_sum += result["total_output_sum"]
            market_obs_count += result["market_obs_count"]
            first_period_defaults += float(result["first_period_defaults"])
            total_defaults += float(result["total_defaults"])
            all_stranded_shares.append(result["stranded_share"])

        rival_output_grid = np.divide(rival_output_sum, firm_obs_count, out=np.zeros_like(rival_output_sum), where=firm_obs_count > 0)
        total_output_grid = np.divide(total_output_sum, market_obs_count, out=np.zeros_like(total_output_sum), where=market_obs_count > 0)
        stranded_shares = np.concatenate(all_stranded_shares) if all_stranded_shares else np.array([0.0])

        return {
            'rival_output_grid':    rival_output_grid,
            'total_output_grid':    total_output_grid,
            'firm_obs_count':       firm_obs_count,
            'market_obs_count':     market_obs_count,
            'default_rate':         float(first_period_defaults / max(cfg.simulation_paths * cfg.n_firms, 1)),
            'cumulative_default_rate': float(total_defaults / max(cfg.simulation_paths * cfg.n_firms, 1)),
            'mean_stranded_share':  float(np.mean(stranded_shares)),
        }

    # ------------------------------------------------------------------
    # Full countdown path simulation (post-solve analysis)
    # ------------------------------------------------------------------

    def simulate_countdown_path(
        self,
        outcome: AnticipatedShockOutcome,
        n_paths: int = 50,
        seed: int = 0,
        post_horizon: int = None,
        pre_news_horizon: int = 0,
    ) -> Dict[str, np.ndarray]:
        """
        Simulate firms before news, through countdown, and after the shock.

        Pre-news periods use the no-announcement Cournot MPRE.  At period 0
        the news arrives and firms switch to q^*(R,K,B,s,z,tau_bar), then
        tau counts down to 0.  Post-shock periods use tau=0 policies.

        Parameters
        ----------
        outcome : AnticipatedShockOutcome
        n_paths : int
        seed : int
        post_horizon : int, optional
            Periods to simulate after shock (defaults to cfg.horizon).
        pre_news_horizon : int
            Periods before announcement (requires solve_pre_news=True).

        Returns
        -------
        dict with arrays of shape (n_paths, pre_news + tau_bar + post_horizon).
        """
        cfg   = self.config
        shock = self.shock_params
        tau_bar = shock.tau_bar
        pre_news_horizon = int(max(0, pre_news_horizon))
        if pre_news_horizon > 0 and outcome.pre_news_outcome is None:
            raise ValueError(
                "pre_news_horizon requires outcome.pre_news_outcome; "
                "call solve(..., solve_pre_news=True)"
            )
        if post_horizon is None:
            post_horizon = cfg.horizon
        total_T = pre_news_horizon + tau_bar + post_horizon

        rng = np.random.default_rng(seed)

        # Pre-shock base price process (use for tau > 0)
        price_proc_pre = self.price_proc
        price_proc_post = PriceProcess(shock.get_post_shock_params(self.params))

        # Arrays to accumulate
        total_output_paths = np.zeros((n_paths, total_T))
        market_price_paths = np.zeros((n_paths, total_T))
        active_share_paths = np.zeros((n_paths, total_T))
        cum_defaults_paths = np.zeros((n_paths, total_T))
        mean_reserves_paths= np.zeros((n_paths, total_T))
        mean_leverage_paths= np.zeros((n_paths, total_T))
        n_types = len(self.type_costs)
        output_by_type_paths = np.zeros((n_paths, total_T, n_types))

        for path_idx in range(n_paths):
            p_seed = int(rng.integers(0, 2 ** 31 - 1))
            price_path = price_proc_pre.simulate_path(
                total_T, s0=0, z0=0.0, seed=p_seed
            )

            type_idx, R, K, B, _ = self._draw_initial_states(rng)
            alive      = np.ones(cfg.n_firms, dtype=bool)
            cum_def    = 0

            for t in range(total_T):
                # Period is relative to the announcement: negative = pre-news,
                # zero = announcement, tau_bar = shock arrival.
                period_t = t - pre_news_horizon
                pre_news = period_t < 0
                tau_t = tau_bar if pre_news else max(0, tau_bar - period_t)

                s  = int(price_path['s'][t])
                iz = int(np.argmin(np.abs(
                    price_proc_pre.z_grid - price_path['z'][t]
                )))
                base_price = float(price_proc_pre.get_price(s, iz))

                if pre_news:
                    # outcome.pre_news_outcome.solvers contains UNIQUE cost
                    # solvers; expand to the full type list (cost × leverage)
                    # so type_idx[j] indexes correctly when n_leverage_types > 1.
                    _pn = list(outcome.pre_news_outcome.solvers)
                    solvers_tau = [_pn[i] for i in self.type_solver_idx]
                else:
                    # Adjust base price for post-shock periods (tau=0 uses post-shock mu)
                    if tau_t == 0:
                        base_price = float(price_proc_post.get_price(s, iz))
                    solvers_tau = outcome.solvers_by_tau[tau_t]

                q_arr = np.zeros(cfg.n_firms)
                I_arr = np.zeros(cfg.n_firms)
                q_by_type = np.zeros(n_types)
                type_count = np.zeros(n_types)

                active_idx = np.where(alive)[0]
                for j in active_idx:
                    ti = type_idx[j]
                    pol = solvers_tau[ti].get_policy(R[j], K[j], B[j], s, iz)
                    if pol['default']:
                        alive[j] = False
                        cum_def += 1
                    else:
                        q_arr[j] = pol['q']
                        I_arr[j] = pol['I']
                        q_by_type[ti] += pol['q']
                        type_count[ti] += 1.0

                active_idx  = np.where(alive)[0]
                total_q     = float(q_arr.sum())
                mkt_price   = float(max(
                    self.params.price_floor,
                    base_price - self.params.inverse_demand_slope * total_q,
                ))

                total_output_paths[path_idx, t]    = total_q
                market_price_paths[path_idx, t]    = mkt_price
                active_share_paths[path_idx, t]    = float(np.mean(alive))
                cum_defaults_paths[path_idx, t]    = float(cum_def) / cfg.n_firms
                mean_reserves_paths[path_idx, t]   = float(np.mean(R[active_idx])) if active_idx.size > 0 else 0.0
                output_by_type_paths[path_idx, t]  = (
                    q_by_type / np.maximum(type_count, 1.0)
                )

                if active_idx.size > 0:
                    lev = (B[active_idx]
                           / np.maximum(self.params.theta * mkt_price * R[active_idx], 1e-8))
                    mean_leverage_paths[path_idx, t] = float(np.mean(lev))

                # Update firm states
                for j in active_idx:
                    cf_fn = self.type_cost_functions[type_idx[j]]
                    cf = (
                        mkt_price * q_arr[j]
                        - cf_fn.extraction_cost(q_arr[j], K[j])
                        - cf_fn.investment_cost(I_arr[j])
                    )
                    R_next = max(0.0, R[j] - q_arr[j])
                    K_next = np.clip(
                        (1.0 - self.params.delta) * K[j] + I_arr[j],
                        self.params.K_min, self.params.K_max,
                    )
                    B_raw_next = (1.0 + self.params.r) * B[j] - cf
                    BB = self.params.theta * mkt_price * R_next
                    if (
                        B_raw_next > BB + 1e-8
                        or B_raw_next > self.params.B_max + 1e-8
                    ):
                        alive[j] = False
                        cum_def  += 1
                    else:
                        R[j] = R_next
                        K[j] = K_next
                        B[j] = max(self.params.B_min, B_raw_next)

        period_arr = np.arange(total_T) - pre_news_horizon
        tau_arr = np.array([
            tau_bar if period < 0 else max(0, tau_bar - period)
            for period in period_arr
        ])
        phase_arr = np.array([
            'pre_news' if period < 0
            else 'post_shock' if period >= tau_bar
            else 'announced'
            for period in period_arr
        ], dtype=object)

        return {
            't':               np.arange(total_T),
            'period':          period_arr,
            'tau':             tau_arr,
            'phase':           phase_arr,
            'tau_bar':         tau_bar,
            'pre_news_horizon': pre_news_horizon,
            'announcement_index': pre_news_horizon,
            'shock_index':     pre_news_horizon + tau_bar,
            'total_output':    total_output_paths,
            'market_price':    market_price_paths,
            'active_share':    active_share_paths,
            'cum_defaults':    cum_defaults_paths,
            'mean_reserves':   mean_reserves_paths,
            'mean_leverage':   mean_leverage_paths,
            'output_by_type':  output_by_type_paths,
            'type_costs':      self.type_costs.copy(),
        }

    def build_policy_wave_data(
        self,
        outcome: AnticipatedShockOutcome,
        post_horizon: int = None,
        pre_news_horizon: int = 0,
        s: int = 0,
        iz: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Equilibrium output wave using solved grids by tau.

        This directly uses the solved equilibrium output/price grids
        rather than re-evaluating policies at a single representative state,
        which avoids artificial collapse when firm states become infeasible
        at the news/shock dates.
        """
        cfg = self.config
        shock = self.shock_params
        tau_bar = shock.tau_bar

        if post_horizon is None:
            post_horizon = cfg.horizon
        pre_news_horizon = int(max(0, pre_news_horizon))
        if pre_news_horizon > 0 and outcome.pre_news_outcome is None:
            raise ValueError(
                "pre_news_horizon requires outcome.pre_news_outcome; "
                "call solve(..., solve_pre_news=True)"
            )

        if iz is None:
            iz = self.params.n_z // 2

        total_T = pre_news_horizon + tau_bar + post_horizon
        period_arr = np.arange(total_T) - pre_news_horizon
        tau_arr = np.array([
            tau_bar if period < 0 else max(0, tau_bar - period)
            for period in period_arr
        ])

        out_by_type = np.zeros((1, total_T, len(self.type_costs)))
        total_output = np.zeros((1, total_T))
        market_price = np.zeros((1, total_T))
        active_share = np.ones((1, total_T))
        cum_defaults = np.zeros((1, total_T))
        mean_reserves = np.zeros((1, total_T))
        mean_leverage = np.zeros((1, total_T))

        for t, period_t in enumerate(period_arr):
            tau_t = tau_arr[t]
            pre_news = period_t < 0

            if pre_news:
                Q_grid = outcome.pre_news_outcome.total_output_grid
                P_grid = outcome.pre_news_outcome.market_price_grid
            else:
                Q_grid = outcome.total_output_grids[tau_t]
                P_grid = outcome.market_price_grids[tau_t]

            Q_total = float(Q_grid[s, iz])
            total_output[0, t] = Q_total
            market_price[0, t] = float(P_grid[s, iz])
            # Distribute equilibrium total output across types by weight
            out_by_type[0, t, :] = self.type_weights * Q_total

        phase_arr = np.array([
            'pre_news' if period < 0
            else 'post_shock' if period >= tau_bar
            else 'announced'
            for period in period_arr
        ], dtype=object)

        return {
            't': np.arange(total_T),
            'period': period_arr,
            'tau': tau_arr,
            'phase': phase_arr,
            'tau_bar': tau_bar,
            'pre_news_horizon': pre_news_horizon,
            'announcement_index': pre_news_horizon,
            'shock_index': pre_news_horizon + tau_bar,
            'total_output': total_output,
            'market_price': market_price,
            'active_share': active_share,
            'cum_defaults': cum_defaults,
            'mean_reserves': mean_reserves,
            'mean_leverage': mean_leverage,
            'output_by_type': out_by_type,
            'type_costs': self.type_costs.copy(),
            'source': 'deterministic_policy_wave',
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _initial_rival_output_guess(self) -> np.ndarray:
        """
        Static Cournot guess for Q_{-i} based on PRE-SHOCK prices.

        Mirrors CournotMPRE._initial_rival_output_guess but uses the pre-shock
        price grid.  Used to seed the backward induction so each firm's Bellman
        starts with a realistic rivals'-output level rather than zero.
        """
        cfg   = self.config
        avg_k = max(self.params.K_min, cfg.capacity_mean_frac * self.params.K_max)
        per_firm_q = np.zeros_like(self.base_price_grid_pre)

        # Iterate over unique cost types only — leverage doesn't affect static output
        unique_weight = 1.0 / len(self.unique_costs)
        for c in self.unique_costs:
            costs  = CostFunction(replace(self.params, c1=float(c)))
            q_type = np.zeros_like(self.base_price_grid_pre)
            for s in range(q_type.shape[0]):
                for iz in range(q_type.shape[1]):
                    q_type[s, iz] = self._static_cournot_quantity(
                        costs,
                        float(self.base_price_grid_pre[s, iz]),
                        avg_k,
                    )
            per_firm_q += unique_weight * q_type

        # Multiply by (n_firms - 1): expected output from all rivals
        return max(cfg.n_firms - 1, 0) * per_firm_q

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
        Price used to scale debt inherited at the announcement date.

        Countdown and post-shock simulations carry loans written against the
        pre-news price deck; they are not reissued against the lower post-shock
        deck after the demand decline arrives.
        """
        if self.config.initial_debt_price is not None:
            return float(max(self.params.price_floor, self.config.initial_debt_price))

        z_mid = self.params.n_z // 2
        return float(max(self.params.price_floor, self.base_price_grid_pre[0, z_mid]))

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
        can create a spurious all-default/overproduce two-cycle.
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

    def _build_type_grid(self):
        """Build (cost × leverage) type grid — mirrors CournotMPRE._build_type_grid."""
        cfg = self.config
        n_c = max(1, cfg.n_cost_types)
        n_l = max(1, cfg.n_leverage_types)

        if n_c == 1:
            unique_costs = np.array([self.params.c1], dtype=float)
        else:
            centered = np.linspace(-1.0, 1.0, n_c)
            unique_costs = np.clip(
                self.params.c1 + cfg.c1_std * centered, 0.1, None
            )

        if n_l == 1:
            lev_fracs = [None]
        else:
            lev_fracs = list(np.linspace(cfg.leverage_low_frac, cfg.leverage_high_frac, n_l))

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

    def _draw_initial_states(
        self, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Draw iid firm types and initial states (mirrors CournotMPRE)."""
        cfg = self.config
        n   = cfg.n_firms
        type_idx = rng.choice(len(self.type_costs), size=n, p=self.type_weights)

        R0 = np.clip(
            rng.normal(
                cfg.reserve_mean_frac * self.params.R_max,
                cfg.reserve_std_frac  * self.params.R_max,
                size=n,
            ),
            self.params.R_min, self.params.R_max,
        )
        K0 = np.clip(
            rng.normal(
                cfg.capacity_mean_frac * self.params.K_max,
                cfg.capacity_std_frac  * self.params.K_max,
                size=n,
            ),
            self.params.K_min, self.params.K_max,
        )

        initial_BB = self.params.theta * self.initial_debt_price * R0

        if cfg.n_leverage_types == 1:
            debt_draw = rng.beta(cfg.debt_beta_a, cfg.debt_beta_b, size=n)
            B0 = np.clip(debt_draw * initial_BB, self.params.B_min, self.params.B_max)
        else:
            B0 = np.zeros(n)
            noise = rng.normal(0.0, cfg.leverage_spread, size=n)
            for j in range(n):
                lev_frac = self.type_leverage_fracs[type_idx[j]]
                B0[j] = np.clip(
                    (lev_frac + noise[j]) * initial_BB[j],
                    self.params.B_min, self.params.B_max,
                )
        return type_idx, R0.copy(), K0.copy(), B0.copy(), R0.copy()
