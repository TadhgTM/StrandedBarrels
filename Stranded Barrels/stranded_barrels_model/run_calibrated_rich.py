#!/usr/bin/env python3
"""
Rich, high-compute calibrated run for the Stranded Barrels model.

Produces, on top of the three headline experiments:
  * high-resolution core (BAU / transition Cournot, anticipated shock)
  * lender-variant comparison (myopic vs forward-looking) for the shock
  * a permanence sweep over pi_LH (transient -> absorbing low regime)
  * an RBL-haircut sweep over theta

Results are written incrementally to data/calibrated_results_rich.json and the
sweep figures to figures/, so partial output survives an early stop.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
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
OUT = DATA / "calibrated_results_rich.json"

# ----------------------------------------------------------------------
# Resolution / compute knobs.  Simulation (not the Bellman solve) dominates
# at high path counts, and the anticipated-shock backward induction re-
# simulates inside every tau-step, so the core/sweeps get a finer grid and
# more paths while the (inherently expensive) backward induction stays at a
# moderate grid.  Results are saved after each stage (see _save).
# ----------------------------------------------------------------------
RICH_GRID  = dict(n_R=18, n_K=10, n_B=36, n_z=9, max_iter=200, tol=3e-3)
ANTIC_GRID = dict(n_R=16, n_K=9,  n_B=32, n_z=7, max_iter=200, tol=4e-3)
SWEEP_GRID = dict(n_R=14, n_K=8,  n_B=28, n_z=7, max_iter=150, tol=5e-3)

CORE_CFG = dict(n_firms=12, n_cost_types=3, c1_std=7.0, n_leverage_types=2,
                leverage_low_frac=0.12, leverage_high_frac=0.35,
                simulation_paths=120, horizon=30,
                mpre_max_iter=18, damping=0.5, mpre_tol=0.3, seed=42)
ANTIC_CFG = dict(n_firms=12, n_cost_types=3, c1_std=7.0, n_leverage_types=2,
                 leverage_low_frac=0.12, leverage_high_frac=0.35,
                 simulation_paths=60, horizon=30,
                 mpre_max_iter=14, damping=0.5, mpre_tol=0.4, seed=42)
SWEEP_CFG = dict(n_firms=12, n_cost_types=3, c1_std=7.0, n_leverage_types=2,
                 leverage_low_frac=0.12, leverage_high_frac=0.35,
                 simulation_paths=100, horizon=30,
                 mpre_max_iter=14, damping=0.5, mpre_tol=0.4, seed=42)

PI_LH_SWEEP = [0.84, 0.40, 0.20, 0.10, 0.05, 0.02, 0.005]
THETA_SWEEP = [0.45, 0.55, 0.65, 0.75]
SHOCK_TAU_BAR = 6
SHOCK_DELTA = 0.5

_RESULTS: dict = {}


def _save():
    OUT.write_text(json.dumps(_RESULTS, indent=2))


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cournot_record(out):
    mz = out.total_output_grid.shape[1] // 2
    return {
        "default_rate": float(out.default_rate),
        "cumulative_default_rate": float(out.cumulative_default_rate),
        "mean_stranded_share": float(out.mean_stranded_share),
        "median_stranded_share": float(out.median_stranded_share),
        "iterations": int(out.iterations), "converged": bool(out.converged),
        "max_diff": float(out.max_diff),
        "type_costs": [float(c) for c in out.type_costs],
        "Q_H": float(out.total_output_grid[0, mz]),
        "Q_L": float(out.total_output_grid[1, mz]),
        "P_H": float(out.market_price_grid[0, mz]),
        "P_L": float(out.market_price_grid[1, mz]),
    }


def shock_record(out, params):
    rows = []
    if out.pre_news_outcome is not None:
        pn, mz = out.pre_news_outcome, params.n_z // 2
        rows.append({"tau": "news-1", "Q": float(pn.total_output_grid[0, mz]),
                     "P": float(pn.market_price_grid[0, mz]),
                     "default_rate": float(pn.default_rate),
                     "stranded": float(pn.mean_stranded_share)})
    for tau in range(out.tau_bar + 1):
        mz = out.total_output_grids[tau].shape[1] // 2
        rows.append({"tau": tau, "Q": float(out.total_output_grids[tau][0, mz]),
                     "P": float(out.market_price_grids[tau][0, mz]),
                     "default_rate": float(out.default_rates[tau]),
                     "stranded": float(out.mean_stranded_shares[tau])})
    return {"tau_bar": out.tau_bar, "rows": rows}


def main():
    global RICH_GRID, ANTIC_GRID, SWEEP_GRID, CORE_CFG, ANTIC_CFG, SWEEP_CFG
    global PI_LH_SWEEP, THETA_SWEEP, SHOCK_TAU_BAR, OUT
    if "--smoke" in sys.argv:
        # Tiny end-to-end validation of every stage/figure/save path.
        RICH_GRID = ANTIC_GRID = SWEEP_GRID = dict(
            n_R=8, n_K=5, n_B=12, n_z=5, max_iter=40, tol=1e-2)
        for c in (CORE_CFG, ANTIC_CFG, SWEEP_CFG):
            c.update(n_firms=4, simulation_paths=3, horizon=5,
                     mpre_max_iter=3, n_cost_types=2)
        PI_LH_SWEEP = [0.84, 0.02]
        THETA_SWEEP = [0.55, 0.65]
        SHOCK_TAU_BAR = 2
        OUT = DATA / "calibrated_results_rich_smoke.json"

    t0 = time.time()
    FIGS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    base = make_calibrated_parameters(extra=RICH_GRID)
    _RESULTS["meta"] = {
        "calibration": load_calibrated_overrides(annual=True),
        "financing": CALIBRATED_FINANCING,
        "rich_grid": RICH_GRID, "sweep_grid": SWEEP_GRID,
        "core_cfg": CORE_CFG, "sweep_cfg": SWEEP_CFG,
        "pi_LH_sweep": PI_LH_SWEEP, "theta_sweep": THETA_SWEEP,
        "shock": {"tau_bar": SHOCK_TAU_BAR, "Delta": SHOCK_DELTA},
    }
    _save()
    _log(f"RICH RUN start. grid={base.n_R}x{base.n_K}x{base.n_B}x2x{base.n_z}"
         f"={base.n_R*base.n_K*base.n_B*2*base.n_z:,} states, "
         f"paths={CORE_CFG['simulation_paths']}")

    core_cfg = IIDFirmConfig(**CORE_CFG)
    antic_cfg = IIDFirmConfig(**ANTIC_CFG)
    sweep_cfg = IIDFirmConfig(**SWEEP_CFG)
    base_antic = make_calibrated_parameters(extra=ANTIC_GRID)
    base_sw = make_calibrated_parameters(extra=SWEEP_GRID)

    # Stages are ordered by value; results save after each so an early stop
    # still yields the most important outputs.

    # ---- 1. Core Cournot: BAU + transition (fine grid, 120 paths) --------
    _log("[1] Core Cournot BAU (pi_LH=0.84)")
    out_bau = CournotMPRE(base, core_cfg).solve(verbose=True)
    _RESULTS["cournot_bau"] = cournot_record(out_bau); _save()
    _log(f"    stranded={out_bau.mean_stranded_share:.1%} "
         f"cum_default={out_bau.cumulative_default_rate:.1%}")

    _log("[2] Core Cournot transition (pi_LH=0.02)")
    out_tr = CournotMPRE(replace(base, pi_LH=0.02), core_cfg).solve(verbose=True)
    _RESULTS["cournot_transition"] = cournot_record(out_tr); _save()
    _log(f"    stranded={out_tr.mean_stranded_share:.1%} "
         f"cum_default={out_tr.cumulative_default_rate:.1%}")

    # ---- 2. Permanence sweep over pi_LH (the key new figure) ------------
    _RESULTS["permanence_sweep"] = []
    for pl in PI_LH_SWEEP:
        _log(f"[3] Permanence sweep pi_LH={pl}")
        o = CournotMPRE(replace(base_sw, pi_LH=pl), sweep_cfg).solve(verbose=False)
        _RESULTS["permanence_sweep"].append({
            "pi_LH": pl, "mean_stranded_share": float(o.mean_stranded_share),
            "cumulative_default_rate": float(o.cumulative_default_rate),
            "P_L": float(o.market_price_grid[1, base_sw.n_z // 2])})
        _save()
        _log(f"    stranded={o.mean_stranded_share:.1%} "
             f"cum_default={o.cumulative_default_rate:.1%}")

    # ---- 3. Anticipated shock, forward-looking (headline dynamic) -------
    _log("[4] Anticipated shock (forward_looking, with pre-news)")
    shock_fl = AnticipatedShockParams(tau_bar=SHOCK_TAU_BAR, Delta=SHOCK_DELTA,
                                      lender_type="forward_looking")
    asm_fl = AnticipatedShockMPRE(base_antic, shock_fl, antic_cfg)
    out_fl = asm_fl.solve(verbose=True, solve_pre_news=True)
    _RESULTS["anticipated_forward_looking"] = shock_record(out_fl, base_antic); _save()
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from stranded_barrels_model.visualization import CountdownVisualizer
        pd = asm_fl.simulate_countdown_path(out_fl, n_paths=120, seed=7,
                                            post_horizon=12, pre_news_horizon=4)
        fig = CountdownVisualizer().plot_simulation_paths(pd)
        fig.savefig(FIGS / "rich_anticipated_paths.pdf", dpi=200,
                    bbox_inches="tight"); plt.close(fig)
        _log("    saved rich_anticipated_paths.pdf")
    except Exception as e:
        _log(f"    [warn] figure failed: {e}")
    _log(f"    post-shock stranded={out_fl.mean_stranded_shares[0]:.1%} "
         f"default={out_fl.default_rates[0]:.1%}")

    # ---- 4. RBL-haircut sweep over theta --------------------------------
    _RESULTS["theta_sweep"] = []
    for th in THETA_SWEEP:
        _log(f"[5] Theta sweep theta={th}")
        o_bau = CournotMPRE(replace(base_sw, theta=th), sweep_cfg).solve(verbose=False)
        o_tr = CournotMPRE(replace(base_sw, theta=th, pi_LH=0.02), sweep_cfg).solve(verbose=False)
        _RESULTS["theta_sweep"].append({
            "theta": th,
            "bau_stranded": float(o_bau.mean_stranded_share),
            "bau_default": float(o_bau.cumulative_default_rate),
            "transition_stranded": float(o_tr.mean_stranded_share),
            "transition_default": float(o_tr.cumulative_default_rate)})
        _save()
        _log(f"    bau_stranded={o_bau.mean_stranded_share:.1%} "
             f"trans_stranded={o_tr.mean_stranded_share:.1%}")

    # ---- 5. Anticipated shock, myopic lender (comparison; no pre-news) --
    _log("[6] Anticipated shock (myopic, reuse FL pre-news baseline)")
    shock_my = AnticipatedShockParams(tau_bar=SHOCK_TAU_BAR, Delta=SHOCK_DELTA,
                                      lender_type="myopic")
    out_my = AnticipatedShockMPRE(base_antic, shock_my, antic_cfg).solve(
        verbose=True, solve_pre_news=False)
    rec_my = shock_record(out_my, base_antic)
    # prepend the (lender-independent) pre-news baseline from the FL run
    fl_news = next((r for r in _RESULTS["anticipated_forward_looking"]["rows"]
                    if str(r["tau"]).startswith("news")), None)
    if fl_news is not None:
        rec_my["rows"].insert(0, fl_news)
    _RESULTS["anticipated_myopic"] = rec_my; _save()
    _log(f"    post-shock stranded={out_my.mean_stranded_shares[0]:.1%} "
         f"default={out_my.default_rates[0]:.1%}")

    # ---- 5. Sweep figures ----------------------------------------------
    try:
        _make_sweep_figures()
        _log("saved sweep figures")
    except Exception as e:
        _log(f"[warn] sweep figures failed: {e}")

    _RESULTS["elapsed_sec"] = time.time() - t0
    _save()
    _log(f"RICH RUN complete in {_RESULTS['elapsed_sec']/60:.1f} min")
    print("RICH_RUN_COMPLETE", flush=True)


def _make_sweep_figures():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Permanence sweep
    ps = _RESULTS["permanence_sweep"]
    x = [r["pi_LH"] for r in ps]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, [100*r["mean_stranded_share"] for r in ps], "o-",
            color="#1b3a5b", label="Mean stranded share")
    ax.plot(x, [100*r["cumulative_default_rate"] for r in ps], "s--",
            color="#c62828", label="Cumulative default rate")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel(r"Low-regime exit hazard $\pi_{LH}$  (transient $\to$ absorbing)")
    ax.set_ylabel("Percent")
    ax.set_title("Stranding and default vs. transition permanence")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "rich_permanence_sweep.pdf", dpi=200)
    plt.close(fig)

    # Theta sweep
    ts = _RESULTS["theta_sweep"]
    th = [r["theta"] for r in ts]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(th, [100*r["bau_stranded"] for r in ts], "o-",
            color="#2e7d32", label="Stranded (business-as-usual)")
    ax.plot(th, [100*r["transition_stranded"] for r in ts], "s-",
            color="#1b3a5b", label="Stranded (transition)")
    ax.set_xlabel(r"RBL advance rate $\theta$")
    ax.set_ylabel("Mean stranded share (%)")
    ax.set_title("Stranding vs. borrowing-base haircut")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "rich_theta_sweep.pdf", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
