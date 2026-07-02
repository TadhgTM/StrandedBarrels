#!/usr/bin/env python3
"""Render data/calibrated_results.json into LaTeX snippets + a console summary."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = json.load(open(ROOT / "data" / "calibrated_results.json"))


def pct(x):
    return f"{100 * x:.1f}"


bau = J["cournot_bau"]
tr = J["cournot_transition"]
ash = J["anticipated_shock"]

print("=" * 64)
print("CALIBRATED RESULTS SUMMARY")
print("=" * 64)
print(f"grid={J['grid']}  config N={J['config']['n_firms']} "
      f"types={J['config']['n_cost_types']}x{J['config']['n_leverage_types']}lev "
      f"paths={J['config']['simulation_paths']} horizon={J['config']['horizon']}")
print(f"elapsed={J.get('elapsed_sec',0):.0f}s")
print()
print("-- Cournot business-as-usual (data pi_LH=0.84) --")
print(f"   default(cum)={pct(bau['cumulative_default_rate'])}%  "
      f"stranded={pct(bau['mean_stranded_share'])}%  "
      f"P_H={bau['P_H']:.1f} P_L={bau['P_L']:.1f}  Q_H={bau['Q_H']:.1f} Q_L={bau['Q_L']:.1f}")
print("-- Cournot energy-transition (pi_LH=0.02) --")
print(f"   default(cum)={pct(tr['cumulative_default_rate'])}%  "
      f"stranded={pct(tr['mean_stranded_share'])}%  "
      f"P_H={tr['P_H']:.1f} P_L={tr['P_L']:.1f}")
print(f"   --> stranding {pct(bau['mean_stranded_share'])}% -> {pct(tr['mean_stranded_share'])}%, "
      f"cum default {pct(bau['cumulative_default_rate'])}% -> {pct(tr['cumulative_default_rate'])}%")
print()
print("-- Anticipated shock (forward-looking lender) --")
print(f"   tau_bar={ash['tau_bar']} Delta={ash['Delta']}")
print(f"   {'tau':>7} {'Q':>8} {'P':>8} {'def%':>7} {'strand%':>8}")
for r in ash["rows"]:
    print(f"   {str(r['tau']):>7} {r['Q']:>8.2f} {r['P']:>8.2f} "
          f"{100*r['default_rate']:>7.1f} {100*r['stranded']:>8.1f}")

# ----- LaTeX: calibrated Monte Carlo table -----
print("\n" + "=" * 64)
print("LATEX: calibrated Cournot table")
print("=" * 64)
print(rf"""\begin{{tabular}}{{lcc}}
    \toprule
    \textbf{{Statistic}} & \textbf{{Business-as-usual}} & \textbf{{Energy transition}} \\
     & ($\pi_{{LH}}=0.84$) & ($\pi_{{LH}}\!\to\!0$) \\
    \midrule
    Cumulative default rate & {pct(bau['cumulative_default_rate'])}\% & {pct(tr['cumulative_default_rate'])}\% \\
    Mean stranded share & {pct(bau['mean_stranded_share'])}\% & {pct(tr['mean_stranded_share'])}\% \\
    Median stranded share & {pct(bau['median_stranded_share'])}\% & {pct(tr['median_stranded_share'])}\% \\
    High-regime price $P_H$ & \${bau['P_H']:.0f} & \${tr['P_H']:.0f} \\
    Low-regime price $P_L$ & \${bau['P_L']:.0f} & \${tr['P_L']:.0f} \\
    \bottomrule
\end{{tabular}}""")

# ----- LaTeX: anticipated-shock countdown table -----
print("\n" + "=" * 64)
print("LATEX: anticipated-shock table")
print("=" * 64)
print(r"\begin{tabular}{lccccc}")
print(r"    \toprule")
print(r"    $\tau$ & Industry $Q$ & Market $P$ & Default (\%) & Stranded (\%) \\")
print(r"    \midrule")
for r in ash["rows"]:
    tau = r["tau"]
    label = "news$-1$" if str(tau).startswith("news") else str(tau)
    print(rf"    {label} & {r['Q']:.2f} & {r['P']:.2f} & "
          rf"{100*r['default_rate']:.1f} & {100*r['stranded']:.1f} \\")
print(r"    \bottomrule")
print(r"\end{tabular}")
