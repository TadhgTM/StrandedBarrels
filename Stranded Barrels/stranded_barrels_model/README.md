# Stranded Barrels Model

Dynamic oil-extraction model with debt, default, reserve depletion, and two solution layers:

- `run_model.py --mode single`: single-firm baseline with capacity-constrained extraction and realized-price effects.
- `run_model.py --mode cournot`: anonymous-firm Cournot / MPRE version with iid firm heterogeneity.

## Folder Layout

- `parameters.py`, `price_process.py`, `costs.py`: primitives and calibration inputs.
- `calibration.py`: estimates the regime-switching price process by maximum likelihood (Hamilton 1989) on real monthly WTI from FRED, and exposes data-anchored `ModelParameters` via `make_calibrated_parameters()`.
- `bellman.py`, `cournot_mpre.py`, `anticipated_shock.py`: dynamic-programming (vectorised VFI with a precomputed-coordinate `map_coordinates` interpolation), industry-equilibrium, and announced-transition logic.
- `visualization.py`: figure generation.
- `run_model.py`: unified runner for Cournot and anticipated-shock modes.
- `run_calibrated.py`: production run with the data-anchored calibration (writes `../data/calibrated_results.json` and figures).
- `requirements.txt`: Python dependencies.

## Calibration

```bash
# Fetch FRED WTI + CPI into ../data, then estimate the price process:
python3 -m stranded_barrels_model.calibration

# Run the calibrated model (business-as-usual, transition, anticipated shock):
python3 stranded_barrels_model/run_calibrated.py
```

## Outputs

This package now keeps code only. Generated figures and results are written one level up:

- `../figures/`
- `../results/`

Any stale package-local `figures/`, `results/`, `__pycache__/`, or `tmp_*.png` files are safe to remove.

## Quick Start

From this directory:

```bash
python3 test_model.py
python3 minimal_test.py
python3 run_model.py
python3 run_model.py --mode cournot
```

Profiles:

```bash
python3 run_model.py --quick
python3 run_model.py --mode cournot --quick
python3 run_model.py --hires
```
