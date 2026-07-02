#!/usr/bin/env python3
"""
Runner for the Stranded Barrels Cournot model.

Modes
-----
  cournot     — Anonymous-firm Cournot MPRE (default)
  anticipated — Backward-induction MPRE with countdown to announced demand shock

Examples
--------
  python run_model.py
  python run_model.py --quick
  python run_model.py --mode anticipated --delta 0.3 --tau-bar 10 --post-horizon 15
  python run_model.py --hires --firms 8 --paths 20
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from stranded_barrels_model.bellman import BellmanSolver
from stranded_barrels_model.cournot_mpre import CournotMPRE, IIDFirmConfig
from stranded_barrels_model.parameters import ModelParameters
from stranded_barrels_model.price_process import PriceProcess
from stranded_barrels_model.visualization import Visualizer, CountdownVisualizer
from stranded_barrels_model.anticipated_shock import (
    AnticipatedShockParams,
    AnticipatedShockMPRE,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR  = PROJECT_ROOT / "figures"
RESULTS_DIR  = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Grid / solver profiles
# ---------------------------------------------------------------------------

PARAM_PROFILES = {
    "quick": {
        "n_R": 10, "n_K": 6, "n_B": 20, "n_z": 5,
        "max_iter": 50,  "tol": 1e-2,
    },
    "default": {
        "n_R": 14, "n_K": 8, "n_B": 28, "n_z": 7,
        "max_iter": 70,  "tol": 7.5e-3,
    },
    "hires": {
        "n_R": 20, "n_K": 10, "n_B": 40, "n_z": 9,
        "max_iter": 100, "tol": 5e-3,
    },
}

CONFIG_PROFILES = {
    "quick": {
        "n_firms": 6,  "simulation_paths": 4,  "horizon": 5,
        "n_cost_types": 2, "mpre_max_iter": 8,  "damping": 0.6, "mpre_tol": 1.5,
    },
    "default": {
        "n_firms": 6,  "simulation_paths": 8,  "horizon": 6,
        "n_cost_types": 2, "mpre_max_iter": 30, "damping": 0.6, "mpre_tol": 1.0,
    },
    "hires": {
        "n_firms": 8,  "simulation_paths": 15, "horizon": 8,
        "n_cost_types": 3, "mpre_max_iter": 45, "damping": 0.5, "mpre_tol": 0.5,
    },
}

ANTICIPATED_TAU_PROFILES = {"quick": 3, "default": 8, "hires": 12}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def create_output_dirs():
    for folder in (FIGURES_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR, RESULTS_DIR


def get_profile_name(args: argparse.Namespace) -> str:
    if args.quick:
        return "quick"
    if args.hires:
        return "hires"
    return "default"


def build_params(profile_name: str, args: argparse.Namespace = None) -> ModelParameters:
    params = replace(ModelParameters(), **PARAM_PROFILES[profile_name])
    overrides = {}
    if args is not None:
        if args.mu_H is not None:
            overrides["mu_H"] = args.mu_H
        if args.mu_L is not None:
            overrides["mu_L"] = args.mu_L
        if args.c1 is not None:
            overrides["c1"] = args.c1
    if overrides:
        params = replace(params, **overrides)
    return params


def build_config(args: argparse.Namespace, profile_name: str) -> IIDFirmConfig:
    defaults = CONFIG_PROFILES[profile_name]
    kwargs = dict(
        n_firms          = args.firms          if args.firms          is not None else defaults["n_firms"],
        n_cost_types     = args.cost_types     if args.cost_types     is not None else defaults["n_cost_types"],
        simulation_paths = args.paths          if args.paths          is not None else defaults["simulation_paths"],
        horizon          = args.horizon        if args.horizon        is not None else defaults["horizon"],
        mpre_max_iter    = args.mpre_iters     if args.mpre_iters     is not None else defaults["mpre_max_iter"],
        damping          = args.damping        if args.damping        is not None else defaults["damping"],
        mpre_tol         = args.mpre_tol       if args.mpre_tol       is not None else defaults["mpre_tol"],
        simulation_workers = args.workers,
        seed             = args.seed,
    )
    if args.leverage_types is not None:
        kwargs["n_leverage_types"] = args.leverage_types
    if args.lev_low is not None:
        kwargs["leverage_low_frac"] = args.lev_low
    if args.lev_high is not None:
        kwargs["leverage_high_frac"] = args.lev_high
    if args.c1_std is not None:
        kwargs["c1_std"] = args.c1_std
    return IIDFirmConfig(**kwargs)


# ---------------------------------------------------------------------------
# Cournot mode
# ---------------------------------------------------------------------------

def run_cournot(params: ModelParameters, config: IIDFirmConfig):
    print("\n" + "=" * 64)
    print("ANONYMOUS-FIRM COURNOT MPRE")
    print("=" * 64)
    print(f"\n{params}\n")
    print(
        f"Industry: firms={config.n_firms}, types={config.n_cost_types}, "
        f"paths={config.simulation_paths}, horizon={config.horizon}\n"
    )
    return CournotMPRE(params, config).solve(verbose=True)


def generate_cournot_figures(params: ModelParameters, outcome, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viz = Visualizer()

    fig = viz.plot_cournot_industry_paths(
        outcome.sample_industry_paths,
        save_path=output_dir / "cournot_fig1_sample_paths.pdf",
    )
    plt.close(fig)

    fig = viz.plot_cournot_state_summary(
        z_grid=PriceProcess(params).z_grid,
        total_output_grid=outcome.total_output_grid,
        market_price_grid=outcome.market_price_grid,
        save_path=output_dir / "cournot_fig2_state_summary.pdf",
    )
    plt.close(fig)

    fig = viz.plot_cournot_type_policies(
        solvers=outcome.solvers,
        type_costs=outcome.type_costs,
        s=0,
        save_path=output_dir / "cournot_fig3_type_policies.pdf",
    )
    plt.close(fig)


# ---------------------------------------------------------------------------
# Anticipated-shock mode
# ---------------------------------------------------------------------------

def run_anticipated(params: ModelParameters, config: IIDFirmConfig,
                    tau_bar: int, delta: float, lender: str,
                    pre_news_horizon: int = 0):
    shock = AnticipatedShockParams(tau_bar=tau_bar, Delta=delta, lender_type=lender)
    model = AnticipatedShockMPRE(params, shock, config)
    outcome = model.solve(verbose=True, solve_pre_news=pre_news_horizon > 0)

    print("\n" + "=" * 64)
    print("ANTICIPATED SHOCK SUMMARY")
    print("=" * 64)
    print(outcome.summary_table())
    return model, outcome


def generate_anticipated_figures(model, outcome, output_dir: Path,
                                  n_sim_paths: int = 30, seed: int = 42,
                                  post_horizon: int = None,
                                  pre_news_horizon: int = 0) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viz = CountdownVisualizer()

    print("\n  Simulating full state-transition path...")
    path_data = model.simulate_countdown_path(
        outcome, n_paths=n_sim_paths, seed=seed,
        post_horizon=post_horizon, pre_news_horizon=pre_news_horizon,
    )

    fig = viz.plot_simulation_paths(path_data)
    fig.savefig(output_dir / "anticipated_sim_paths.pdf", dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"  Figure saved to {output_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Stranded Barrels Cournot model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_model.py                                   Cournot MPRE (default profile)
  python run_model.py --quick                           Tiny smoke test
  python run_model.py --hires --firms 8 --paths 20     Heavier Cournot run
  python run_model.py --mode anticipated --delta 0.3 --tau-bar 10 --post-horizon 15
        """,
    )

    parser.add_argument("--mode", choices=["cournot", "anticipated"], default="cournot")

    profile_group = parser.add_mutually_exclusive_group()
    profile_group.add_argument("--quick", action="store_true",
                               help="Very small smoke-test profile")
    profile_group.add_argument("--hires", action="store_true",
                               help="Heavier research-style profile")

    parser.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    parser.add_argument("--seed", type=int, default=42)

    # Cournot / industry config
    parser.add_argument("--firms",          type=int,   default=None)
    parser.add_argument("--paths",          type=int,   default=None)
    parser.add_argument("--horizon",        type=int,   default=None)
    parser.add_argument("--cost-types",     type=int,   default=None)
    parser.add_argument("--leverage-types", type=int,   default=None,
                        help="Leverage buckets per cost type (1=off, 2=low/high debt grid)")
    parser.add_argument("--lev-low",        type=float, default=None,
                        help="Low-leverage target as fraction of borrowing base (default 0.15)")
    parser.add_argument("--lev-high",       type=float, default=None,
                        help="High-leverage target as fraction of borrowing base (default 0.50)")
    parser.add_argument("--mpre-iters",     type=int,   default=None)
    parser.add_argument("--damping",        type=float, default=None)
    parser.add_argument("--mpre-tol",       type=float, default=None)
    parser.add_argument("--workers",        type=int,   default=None,
                        help="Worker threads for path simulation (default: all available cores)")

    # Calibration overrides
    parser.add_argument("--mu-H",           type=float, default=None,
                        help="Log-price mean in high regime (e.g. log(55)=4.01)")
    parser.add_argument("--mu-L",           type=float, default=None,
                        help="Log-price mean in low regime (e.g. log(28)=3.33)")
    parser.add_argument("--c1",             type=float, default=None,
                        help="Mean per-barrel lifting cost across cost types")
    parser.add_argument("--c1-std",         type=float, default=None,
                        help="Half-spread of c1 across cost types (linspace(c1-std, c1+std))")

    # Anticipated-shock flags
    parser.add_argument("--tau-bar",          type=int,   default=None,
                        help="Countdown horizon (default: profile-dependent)")
    parser.add_argument("--delta",            type=float, default=1.0,
                        help="Log-price reduction Delta (default: 1.0)")
    parser.add_argument("--lender",           choices=["myopic", "forward_looking"],
                        default="myopic")
    parser.add_argument("--post-horizon",     type=int,   default=None,
                        help="Periods to simulate after shock")
    parser.add_argument("--pre-news-horizon", type=int,   default=0,
                        help="Periods to simulate before news")

    args = parser.parse_args()

    np.random.seed(args.seed)
    create_output_dirs()

    profile_name = get_profile_name(args)
    params       = build_params(profile_name, args)
    config       = build_config(args, profile_name)

    print(f"Runtime profile: {profile_name}  |  mode: {args.mode}")

    # ------------------------------------------------------------------ #
    # Anticipated-shock                                                    #
    # ------------------------------------------------------------------ #
    if args.mode == "anticipated":
        tau_bar = args.tau_bar if args.tau_bar is not None else ANTICIPATED_TAU_PROFILES[profile_name]
        model, outcome = run_anticipated(
            params, config,
            tau_bar=tau_bar, delta=args.delta, lender=args.lender,
            pre_news_horizon=args.pre_news_horizon,
        )
        if not args.no_figures:
            generate_anticipated_figures(
                model, outcome, FIGURES_DIR,
                post_horizon=args.post_horizon,
                pre_news_horizon=args.pre_news_horizon,
            )
            print(f"\nFigures saved to {FIGURES_DIR}/")
        return outcome

    # ------------------------------------------------------------------ #
    # Plain Cournot                                                        #
    # ------------------------------------------------------------------ #
    outcome = run_cournot(params, config)

    print("\n" + "=" * 64)
    print("MPRE SUMMARY")
    print("=" * 64)
    print(f"Converged:  {outcome.converged}")
    print(f"Iterations: {outcome.iterations}")
    print(f"Max |ΔQ|:   {outcome.max_diff:.3f}")
    print(f"Default rate:   {outcome.default_rate:.1%}")
    print(f"Mean stranded:  {outcome.mean_stranded_share:.1%}")
    print(f"Type costs c1:  {np.array2string(outcome.type_costs, precision=2)}")

    mid_z = params.n_z // 2
    print("\nState-conditional output (median z state):")
    for s, label in enumerate(["High", "Low"]):
        print(
            f"  {label} | Q={outcome.total_output_grid[s, mid_z]:.2f} | "
            f"Q_rivals={outcome.rival_output_grid[s, mid_z]:.2f} | "
            f"P={outcome.market_price_grid[s, mid_z]:.2f}"
        )

    if not args.no_figures:
        generate_cournot_figures(params, outcome, FIGURES_DIR)
        print(f"\nFigures saved to {FIGURES_DIR}/")

    return outcome


if __name__ == "__main__":
    main()
