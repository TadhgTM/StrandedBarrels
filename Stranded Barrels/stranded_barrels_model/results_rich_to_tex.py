#!/usr/bin/env python3
"""Summarise data/calibrated_results_rich.json + emit LaTeX for the paper."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = json.load(open(ROOT / "data" / "calibrated_results_rich.json"))


def p(x):  # fraction -> percent string
    return f"{100 * x:.1f}"


m = J["meta"]
g = m["rich_grid"]
print("=" * 66)
print("RICH RESULTS SUMMARY")
print("=" * 66)
print(f"core grid {g['n_R']}x{g['n_K']}x{g['n_B']}x2x{g['n_z']}"
      f"={g['n_R']*g['n_K']*g['n_B']*2*g['n_z']:,}  paths={m['core_cfg']['simulation_paths']}"
      f"  N={m['core_cfg']['n_firms']}  elapsed={J.get('elapsed_sec',0)/60:.1f} min")

if "cournot_bau" in J and "cournot_transition" in J:
    b, t = J["cournot_bau"], J["cournot_transition"]
    print(f"\nCournot BAU:        stranded {p(b['mean_stranded_share'])}%  "
          f"cum default {p(b['cumulative_default_rate'])}%  P_H={b['P_H']:.1f} P_L={b['P_L']:.1f}")
    print(f"Cournot transition: stranded {p(t['mean_stranded_share'])}%  "
          f"cum default {p(t['cumulative_default_rate'])}%  P_H={t['P_H']:.1f} P_L={t['P_L']:.1f}")
    print("\n--- LaTeX: core Cournot table ---")
    print(rf"""\begin{{tabular}}{{lcc}}
    \toprule
     & \textbf{{Business-as-usual}} & \textbf{{Energy transition}} \\
    \textbf{{Statistic}} & ($\pi_{{LH}}=0.84$) & ($\pi_{{LH}}=0.02$) \\
    \midrule
    Cumulative default rate & {p(b['cumulative_default_rate'])}\% & {p(t['cumulative_default_rate'])}\% \\
    Mean stranded share & {p(b['mean_stranded_share'])}\% & {p(t['mean_stranded_share'])}\% \\
    Median stranded share & {p(b['median_stranded_share'])}\% & {p(t['median_stranded_share'])}\% \\
    High-regime price $P_H$ & \${b['P_H']:.0f} & \${t['P_H']:.0f} \\
    Low-regime price $P_L$ & \${b['P_L']:.0f} & \${t['P_L']:.0f} \\
    \bottomrule
\end{{tabular}}""")

if "permanence_sweep" in J:
    print("\n--- Permanence sweep (pi_LH : stranded%, default%) ---")
    for r in J["permanence_sweep"]:
        print(f"   pi_LH={r['pi_LH']:<6}  stranded={p(r['mean_stranded_share'])}%  "
              f"default={p(r['cumulative_default_rate'])}%  P_L={r['P_L']:.1f}")

if "theta_sweep" in J:
    print("\n--- Theta sweep (theta : BAU stranded%, transition stranded%) ---")
    for r in J["theta_sweep"]:
        print(f"   theta={r['theta']}  bau_strand={p(r['bau_stranded'])}%  "
              f"trans_strand={p(r['transition_stranded'])}%  "
              f"bau_def={p(r['bau_default'])}% trans_def={p(r['transition_default'])}%")

def shock_tab(key, title):
    if key not in J:
        return
    print(f"\n--- {title} ---")
    print(r"\begin{tabular}{lcccc}")
    print(r"    \toprule")
    print(r"    $\tau$ & Industry $Q$ & Market $P$ & Default (\%) & Stranded (\%) \\")
    print(r"    \midrule")
    for r in J[key]["rows"]:
        tau = r["tau"]
        lab = "news$-1$" if str(tau).startswith("news") else str(tau)
        print(rf"    {lab} & {r['Q']:.2f} & {r['P']:.2f} & "
              rf"{100*r['default_rate']:.1f} & {100*r['stranded']:.1f} \\")
    print(r"    \bottomrule"); print(r"\end{tabular}")

shock_tab("anticipated_forward_looking", "LaTeX: anticipated shock (forward-looking)")
shock_tab("anticipated_myopic", "LaTeX: anticipated shock (myopic)")

# Lender comparison at the shock (tau=0)
if "anticipated_forward_looking" in J and "anticipated_myopic" in J:
    def tau0(key):
        return next(r for r in J[key]["rows"] if str(r["tau"]) == "0")
    fl, my = tau0("anticipated_forward_looking"), tau0("anticipated_myopic")
    print("\n--- Lender comparison at the demand wall (tau=0) ---")
    print(f"   forward-looking: stranded {100*fl['stranded']:.1f}%  default {100*fl['default_rate']:.1f}%")
    print(f"   myopic:          stranded {100*my['stranded']:.1f}%  default {100*my['default_rate']:.1f}%")
