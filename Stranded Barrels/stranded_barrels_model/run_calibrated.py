#!/usr/bin/env python3
"""
Calibrated production run for the Stranded Barrels model.

Uses the data-anchored price process (Hamilton ML on real WTI, annualized) and
produces the three headline results the paper reports:

  1. Cournot MPRE, business-as-usual   (data pi_LH ~ 0.84/yr: transient low regime)
  2. Cournot MPRE, energy-transition    (pi_LH -> small: near-absorbing low regime)
  3. Anticipated-shock backward induction (announced permanent demand reduction)

Results -> data/calibrated_results.json ; figures -> figures/.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace, asdict
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
sys.path.insert(0, str(ROOT))

from stranded_barrels_model.calibration import (
    make_calibrated_parameters, load_calibrated_overrides, CALIBRATED_FINANCING,
)
from stranded_barrels_model.cournot_mpre import CournotMPRE, IIDFirmConfig
from stranded_barrels_model.anticipated_shock import (
    AnticipatedShockParams, AnticipatedShockMPRE,
)
from stranded_barrels_model.price_process import PriceProcess

DATA = ROOT / "data"
FIGS = ROOT / "figures"


def midz_state(grid_2xz, s):
    return grid_2xz[s, grid_2xz.shape[1] // 2]


def cournot_record(out, params):
    mz = params.n_z // 2
    return {
        "default_rate": float(out.default_rate),
        "cumulative_default_rate": float(out.cumulative_default_rate),
        "mean_stranded_share": float(out.mean_stranded_share),
        "median_stranded_share": float(out.median_stranded_share),
        "iterations": int(out.iterations),
        "max_diff": float(out.max_diff),
        "converged": bool(out.converged),
        "type_costs": [float(c) for c in out.type_costs],
        "Q_H": float(out.total_output_grid[0, mz]),
        "Q_L": float(out.total_output_grid[1, mz]),
        "P_H": float(out.market_price_grid[0, mz]),
        "P_L": float(out.market_price_grid[1, mz]),
    }


def main():
    t0 = time.time()
    FIGS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)

    GRID = dict(n_R=14, n_K=8, n_B=28, n_z=7, max_iter=80, tol=6e-3)
    # Inverse demand slope on *aggregate* industry output: a single firm is small
    # relative to the market, so the slope that produces the literature's 10-30%
    # Cournot price depression at equilibrium Q (~50) is ~0.2, not the 0.5 used
    # in the single-firm residual-demand block.
    DEMAND = dict(inverse_demand_slope=0.2)
    params = make_calibrated_parameters(extra={**GRID, **DEMAND})
    over = load_calibrated_overrides(annual=True)
    print("=" * 70, flush=True)
    print("CALIBRATED RUN  (data-anchored price process)", flush=True)
    print("=" * 70, flush=True)
    print(f"  mu_H={params.mu_H:.4f} (P_H=${np.exp(params.mu_H):.0f})  "
          f"mu_L={params.mu_L:.4f} (P_L=${np.exp(params.mu_L):.0f})", flush=True)
    print(f"  rho={params.rho:.4f}  sigma={params.sigma:.4f}  "
          f"pi_HL={params.pi_HL:.4f}  pi_LH(data)={params.pi_LH:.4f}", flush=True)
    print(f"  theta={params.theta}  r={params.r}  beta={params.beta}  "
          f"grid={params.n_R}x{params.n_K}x{params.n_B}x2x{params.n_z}", flush=True)

    config = IIDFirmConfig(
        n_firms=8, n_cost_types=3, c1_std=7.0, n_leverage_types=2,
        leverage_low_frac=0.12, leverage_high_frac=0.35,
        simulation_paths=24, horizon=30,
        mpre_max_iter=18, damping=0.5, mpre_tol=0.5, seed=42,
    )

    results = {
        "calibration": over,
        "financing": CALIBRATED_FINANCING,
        "grid": GRID,
        "config": {k: getattr(config, k) for k in
                   ("n_firms", "n_cost_types", "c1_std", "n_leverage_types",
                    "simulation_paths", "horizon", "mpre_max_iter",
                    "damping", "mpre_tol", "seed")},
    }

    # ---- 1. Cournot business-as-usual (data pi_LH) -------------------------
    print("\n[1] Cournot MPRE - business as usual (transient low regime)", flush=True)
    out_bau = CournotMPRE(params, config).solve(verbose=True)
    results["cournot_bau"] = cournot_record(out_bau, params)
    print("    default(t0)=%.1f%% default(cum)=%.1f%% stranded=%.1f%%" %
          (100 * out_bau.default_rate, 100 * out_bau.cumulative_default_rate,
           100 * out_bau.mean_stranded_share), flush=True)

    # ---- 2. Cournot energy-transition (near-absorbing low regime) ----------
    print("\n[2] Cournot MPRE - energy transition (pi_LH -> 0.02, near-absorbing)",
          flush=True)
    params_trans = replace(params, pi_LH=0.02)
    out_trans = CournotMPRE(params_trans, config).solve(verbose=True)
    results["cournot_transition"] = cournot_record(out_trans, params_trans)
    print("    default=%.1f%% stranded=%.1f%%" %
          (100 * out_trans.default_rate, 100 * out_trans.mean_stranded_share),
          flush=True)

    # ---- 3. Anticipated shock backward induction ---------------------------
    print("\n[3] Anticipated-shock backward induction (forward-looking lender)",
          flush=True)
    shock = AnticipatedShockParams(tau_bar=6, Delta=0.5, lender_type="forward_looking")
    asm = AnticipatedShockMPRE(params, shock, config)
    out_as = asm.solve(verbose=True, solve_pre_news=True)
    print("\n" + out_as.summary_table(), flush=True)

    as_rows = []
    if out_as.pre_news_outcome is not None:
        pn = out_as.pre_news_outcome
        mz = params.n_z // 2
        as_rows.append({
            "tau": "news-1",
            "Q": float(pn.total_output_grid[0, mz]),
            "P": float(pn.market_price_grid[0, mz]),
            "default_rate": float(pn.default_rate),
            "stranded": float(pn.mean_stranded_share),
        })
    for tau in range(out_as.tau_bar + 1):
        mz = out_as.total_output_grids[tau].shape[1] // 2
        as_rows.append({
            "tau": tau,
            "Q": float(out_as.total_output_grids[tau][0, mz]),
            "P": float(out_as.market_price_grids[tau][0, mz]),
            "default_rate": float(out_as.default_rates[tau]),
            "stranded": float(out_as.mean_stranded_shares[tau]),
        })
    results["anticipated_shock"] = {
        "tau_bar": shock.tau_bar, "Delta": shock.Delta,
        "lender": shock.lender_type, "rows": as_rows,
    }

    # ---- Figures ----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from stranded_barrels_model.visualization import Visualizer, CountdownVisualizer
        viz = Visualizer()
        fig = viz.plot_cournot_state_summary(
            z_grid=PriceProcess(params).z_grid,
            total_output_grid=out_bau.total_output_grid,
            market_price_grid=out_bau.market_price_grid,
            save_path=FIGS / "calibrated_cournot_state_summary.pdf")
        plt.close(fig)
        cviz = CountdownVisualizer()
        path_data = asm.simulate_countdown_path(
            out_as, n_paths=40, seed=7, post_horizon=12, pre_news_horizon=4)
        fig = cviz.plot_simulation_paths(path_data)
        fig.savefig(FIGS / "calibrated_anticipated_paths.pdf",
                    dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("\nFigures saved.", flush=True)
    except Exception as e:  # pragma: no cover
        print(f"\n[warn] figure generation failed: {e}", flush=True)

    results["elapsed_sec"] = time.time() - t0
    with open(DATA / "calibrated_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nTotal wall time: {results['elapsed_sec']:.0f}s", flush=True)
    print(f"Results -> {DATA/'calibrated_results.json'}", flush=True)
    print("RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
