"""
Visualization for the Stranded Barrels Cournot model.

Two classes:
  Visualizer          — baseline Cournot MPRE figures.
  CountdownVisualizer — anticipated-shock event-study figures.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.interpolate import make_interp_spline
from typing import Dict, List, Optional, Tuple


def _smooth(x: np.ndarray, y: np.ndarray, n: int = 400):
    """
    Cubic-spline interpolation of (x, y) onto an n-point dense grid.
    Returns (x_dense, y_smooth).  Falls back to the original arrays when
    there are fewer than 4 points (spline requires k+1 control points).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 4:
        return x, y
    x_dense = np.linspace(x[0], x[-1], n)
    return x_dense, make_interp_spline(x, y, k=3)(x_dense)

plt.rcParams.update({
    'font.family':        'serif',
    'font.size':          11,
    'axes.labelsize':     12,
    'axes.titlesize':     12,
    'xtick.labelsize':    10,
    'ytick.labelsize':    10,
    'legend.fontsize':    9,
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          True,
    'grid.alpha':         0.2,
    'grid.linewidth':     0.5,
    'grid.linestyle':     '-',
})

# Wong (2011) colorblind-safe palette
C = {
    'blue':   '#0072B2',
    'orange': '#E69F00',
    'green':  '#009E73',
    'red':    '#D55E00',
    'purple': '#CC79A7',
    'cyan':   '#56B4E9',
    'yellow': '#F0E442',
    'black':  '#000000',
    'gray':   '#888888',
}

# Soft background fills for the three narrative phases
_PHASE_BG = {
    'pre_news':   '#EFF3FF',
    'announced':  '#FFF3E0',
    'post_shock': '#FDECEA',
}


def _style(ax, title: str = None, xlabel: str = None, ylabel: str = None):
    if title:
        ax.set_title(title, fontweight='semibold', pad=8)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _shade_phases(ax, tau_bar: int, x_lo: float, x_hi: float,
                  has_pre: bool = False):
    """Fill phase regions and draw event lines.  Call after ax.set_xlim()."""
    alpha = 0.13
    if has_pre:
        ax.axvspan(x_lo, 0,        color=_PHASE_BG['pre_news'],   alpha=alpha, zorder=0)
    ax.axvspan(0,        tau_bar,  color=_PHASE_BG['announced'],  alpha=alpha, zorder=0)
    ax.axvspan(tau_bar,  x_hi,     color=_PHASE_BG['post_shock'], alpha=alpha, zorder=0)
    ax.axvline(0,        color=C['blue'], linestyle=':',  linewidth=1.5, alpha=0.75, zorder=1)
    ax.axvline(tau_bar,  color=C['red'],  linestyle='--', linewidth=1.5, alpha=0.75, zorder=1)


# =============================================================================
# Baseline Cournot visualizer
# =============================================================================

class Visualizer:
    """Publication-quality figures for the baseline Cournot MPRE."""

    COLORS = C

    # ------------------------------------------------------------------
    # 1.  Q* and P* as functions of z, by regime
    # ------------------------------------------------------------------

    def plot_cournot_state_summary(self,
                                   z_grid: np.ndarray,
                                   total_output_grid: np.ndarray,
                                   market_price_grid: np.ndarray,
                                   save_path=None) -> plt.Figure:
        """Equilibrium Q and P over the z-grid for high and low regimes."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

        for s, label, ls, c_q, c_p in [
            (0, 'High regime', '-',  C['green'],  C['blue']),
            (1, 'Low regime',  '--', C['orange'], C['cyan']),
        ]:
            ax1.plot(z_grid, total_output_grid[s], ls, color=c_q, linewidth=2.2, label=label)
            ax2.plot(z_grid, market_price_grid[s], ls, color=c_p, linewidth=2.2, label=label)

        _style(ax1, 'Equilibrium Industry Output', 'Transitory shock  z', 'Q')
        _style(ax2, 'Equilibrium Market Price',    'Transitory shock  z', 'P')
        ax1.legend(); ax2.legend()

        if save_path:
            fig.savefig(save_path)
        return fig

    # ------------------------------------------------------------------
    # 2.  Extraction policy heatmaps q(R, B) per cost type
    # ------------------------------------------------------------------

    def plot_cournot_type_policies(self,
                                   solvers: List,
                                   type_costs: np.ndarray,
                                   s: int = 0,
                                   iz: Optional[int] = None,
                                   save_path=None) -> plt.Figure:
        """q(R, B) heatmaps for each cost type at the median z-state."""
        n_types = len(solvers)
        if n_types == 0:
            return plt.figure()
        if iz is None:
            iz = solvers[0].n_z // 2

        fig, axs = plt.subplots(1, n_types, figsize=(4.8 * n_types, 4.5),
                                constrained_layout=True)
        axs = np.atleast_1d(axs)

        maps = [sv.extraction_policy_heatmap(s=s, iz=iz) for sv in solvers]
        vmax = max(float(np.max(m['q'])) for m in maps) if maps else 1.0

        im = None
        for ax, m, c1 in zip(axs, maps, type_costs):
            im = ax.imshow(
                m['q'].T, origin='lower', aspect='auto', cmap='viridis',
                vmin=0.0, vmax=vmax,
                extent=[m['R_grid'].min(), m['R_grid'].max(),
                        m['B_grid'].min(), m['B_grid'].max()],
            )
            _style(ax, f'Cost type  c₁ = {c1:.2f}', 'Reserves  R', 'Debt  B')

        if im is not None:
            fig.colorbar(im, ax=axs.tolist(), shrink=0.8, pad=0.02,
                         label='Extraction  q')
        fig.suptitle('Extraction Policies by Cost Type',
                     fontsize=13, fontweight='bold')
        if save_path:
            fig.savefig(save_path)
        return fig

    # ------------------------------------------------------------------
    # 3.  Sample industry paths
    # ------------------------------------------------------------------

    def plot_cournot_industry_paths(self,
                                    paths: List[Dict],
                                    n_show: int = 4,
                                    save_path=None) -> plt.Figure:
        """Simulated industry-path time series: output, price, reserves, active share."""
        fig, axs = plt.subplots(2, 2, figsize=(11, 7),
                                constrained_layout=True, sharex=True)
        series = [
            ('output',        'Industry Output',   C['green'],  'Q'),
            ('price',         'Market Price',       C['blue'],   'P'),
            ('mean_reserves', 'Mean Reserves',      C['purple'], 'R̄'),
            ('active_share',  'Active Firm Share',  C['orange'], 'share'),
        ]
        selected = paths[:min(n_show, len(paths))]
        for ax, (key, title, color, ylabel) in zip(axs.ravel(), series):
            for i, path in enumerate(selected):
                ax.plot(path['t'], path[key], color=color,
                        linewidth=1.6, alpha=max(0.4, 0.9 - 0.15 * i))
            _style(ax, title, ylabel=ylabel)
        for ax in axs[1]:
            ax.set_xlabel('Period  t')
        fig.suptitle('Cournot MPRE — Sample Industry Paths',
                     fontsize=13, fontweight='bold')
        if save_path:
            fig.savefig(save_path)
        return fig


# =============================================================================
# Anticipated-shock visualizer
# =============================================================================

class CountdownVisualizer(Visualizer):
    """Figures for AnticipatedShockMPRE results."""

    # ------------------------------------------------------------------
    # 1.  Main event-study panel (equilibrium grids)
    # ------------------------------------------------------------------

    def plot_event_study(self, outcome, s: int = 0, iz: int = None,
                         save_path=None) -> plt.Figure:
        """
        2×2 event-study panel built from equilibrium grids.

        Rows: output & price (top) / default rate & stranded share (bottom).
        X-axis: periods relative to news arrival (0 = announcement,
                tau_bar = shock lands).  Pre-news shown at period -1 if
                solve_pre_news was used.  Grey dotted line = pre-news
                baseline; red dashed line = post-shock steady state.
        """
        tau_bar = outcome.tau_bar
        if iz is None:
            iz = outcome.total_output_grids[0].shape[1] // 2

        # --- periods: 0 … tau_bar (indexed from announcement) --------
        periods = list(range(tau_bar + 1))
        Q_eq = [outcome.total_output_grids[tau_bar - p][s, iz] for p in periods]
        P_eq = [outcome.market_price_grids[tau_bar - p][s, iz]  for p in periods]
        D_eq = [outcome.default_rates[tau_bar - p]               for p in periods]
        S_eq = [outcome.mean_stranded_shares[tau_bar - p]        for p in periods]

        has_pre = getattr(outcome, 'pre_news_outcome', None) is not None
        if has_pre:
            periods = [-1] + periods
            Q_eq = [outcome.pre_news_outcome.total_output_grid[s, iz]] + Q_eq
            P_eq = [outcome.pre_news_outcome.market_price_grid[s, iz]] + P_eq
            D_eq = [outcome.pre_news_outcome.default_rate]              + D_eq
            S_eq = [outcome.pre_news_outcome.mean_stranded_share]       + S_eq

        periods = np.array(periods)
        Q_eq    = np.array(Q_eq)
        P_eq    = np.array(P_eq)
        D_eq    = np.array(D_eq) * 100
        S_eq    = np.array(S_eq) * 100

        # Horizontal reference baselines
        Q_pre  = float(outcome.pre_news_outcome.total_output_grid[s, iz]) if has_pre else None
        P_pre  = float(outcome.pre_news_outcome.market_price_grid[s, iz])  if has_pre else None
        Q_post = float(outcome.total_output_grids[0][s, iz])
        P_post = float(outcome.market_price_grids[0][s, iz])

        fig, axs = plt.subplots(2, 2, figsize=(12, 8),
                                constrained_layout=True, sharex=True)
        axs = axs.ravel()

        panels = [
            (axs[0], Q_eq, Q_pre, Q_post, 'Total Output',       'Q*(τ)',       C['green']),
            (axs[1], P_eq, P_pre, P_post, 'Market Price',        'P*(τ)',       C['blue']),
            (axs[2], D_eq, None,  None,   'Period Default Rate', 'default (%)', C['red']),
            (axs[3], S_eq, None,  None,   'Mean Stranded Share', 'stranded (%)',C['purple']),
        ]
        for ax, y, y_pre, y_post, title, ylabel, color in panels:
            ax.plot(periods, y, color=color, linewidth=2.2,
                    marker='o', markersize=5, zorder=3)
            if y_pre is not None:
                ax.axhline(y_pre,  color=C['gray'], linestyle=':',  linewidth=1.2,
                           label='Pre-news baseline', zorder=2)
            if y_post is not None:
                ax.axhline(y_post, color=C['red'],  linestyle='--', linewidth=1.2,
                           alpha=0.6, label='Post-shock steady state', zorder=2)
            _style(ax, title, ylabel=ylabel)
            if y_pre is not None or y_post is not None:
                ax.legend(fontsize=8, framealpha=0.9)

        x_lo = float(periods[0]) - 0.6
        x_hi = float(periods[-1]) + 0.6
        for ax in axs:
            ax.set_xlim(x_lo, x_hi)
            _shade_phases(ax, tau_bar, x_lo, x_hi, has_pre=has_pre)

        for ax in axs[2:]:
            ax.set_xlabel('Periods relative to announcement')

        # Phase legend at figure bottom
        patches = [
            mpatches.Patch(facecolor=_PHASE_BG['announced'],  alpha=0.6,
                           edgecolor='#aaa', label='Announcement window'),
            mpatches.Patch(facecolor=_PHASE_BG['post_shock'], alpha=0.6,
                           edgecolor='#aaa', label='Post-shock'),
        ]
        if has_pre:
            patches.insert(0, mpatches.Patch(
                facecolor=_PHASE_BG['pre_news'], alpha=0.6,
                edgecolor='#aaa', label='Pre-news'))
        fig.legend(handles=patches, loc='lower center', ncol=len(patches),
                   fontsize=9, bbox_to_anchor=(0.5, -0.02), framealpha=0.9)

        fig.suptitle(
            f'Anticipated Demand Shock — '
            f'Δ = {outcome.shock_params.Delta:.2f},  '
            f'τ̄ = {tau_bar},  '
            f'lender = {outcome.shock_params.lender_type}',
            fontsize=13, fontweight='bold',
        )
        if save_path:
            fig.savefig(save_path)
        return fig

    # ------------------------------------------------------------------
    # 2.  Default rate and stranded share bar charts
    # ------------------------------------------------------------------

    def plot_default_and_stranding(self, outcome, save_path=None) -> plt.Figure:
        """
        Paired bar charts of period default rate and stranded share by event period.
        Bars run left-to-right from pre-news through post-shock.
        Colour gradient darkens as the shock approaches.
        """
        tau_bar = outcome.tau_bar
        has_pre = getattr(outcome, 'pre_news_outcome', None) is not None

        periods = list(range(tau_bar + 1))
        d_vals  = [outcome.default_rates[tau_bar - p] * 100 for p in periods]
        s_vals  = [outcome.mean_stranded_shares[tau_bar - p] * 100 for p in periods]
        labels  = [str(p) for p in periods]

        if has_pre:
            periods = [-1] + periods
            d_vals  = [outcome.pre_news_outcome.default_rate * 100] + d_vals
            s_vals  = [outcome.pre_news_outcome.mean_stranded_share * 100] + s_vals
            labels  = ['pre'] + labels

        # Bar colours: cyan = pre-news, gradient amber → red through window, red = post-shock
        bar_colors = []
        for p in periods:
            if p < 0:
                bar_colors.append(C['cyan'])
            elif p == tau_bar:
                bar_colors.append(C['red'])
            else:
                frac = p / max(tau_bar, 1)
                bar_colors.append(plt.cm.YlOrRd(0.25 + 0.65 * frac))  # type: ignore[call-arg]

        x = np.arange(len(periods))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

        for ax, vals, title, ylabel in [
            (ax1, d_vals, 'Period Default Rate',        'Default rate (%)'),
            (ax2, s_vals, 'Mean Stranded Reserve Share', 'Stranded (%)'),
        ]:
            ax.bar(x, vals, color=bar_colors, edgecolor='white', linewidth=0.6, zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_xlabel('Period relative to announcement')
            # Shade announcement and post-shock columns
            n_pre = 1 if has_pre else 0
            ax.axvspan(n_pre - 0.5,          n_pre + tau_bar - 1.5,
                       color=_PHASE_BG['announced'],  alpha=0.18, zorder=0)
            ax.axvspan(n_pre + tau_bar - 0.5, x[-1] + 0.5,
                       color=_PHASE_BG['post_shock'], alpha=0.18, zorder=0)
            _style(ax, title, ylabel=ylabel)

        fig.suptitle('Default and Stranding Across the Announcement Event',
                     fontsize=13, fontweight='bold')
        if save_path:
            fig.savefig(save_path)
        return fig

    # ------------------------------------------------------------------
    # 3.  Extraction wave heatmap by cost type
    # ------------------------------------------------------------------

    def plot_extraction_wave(self, path_data: dict, save_path=None) -> plt.Figure:
        """
        Heatmap of mean extraction per firm by marginal cost and event period.
        Works with output from build_policy_wave_data() or simulate_countdown_path().
        """
        type_costs  = path_data['type_costs']
        out_by_type = path_data['output_by_type']      # (n_paths, T, n_types)
        tau_bar     = int(path_data.get('tau_bar', 1))
        periods     = path_data.get('period', np.arange(out_by_type.shape[1]))

        mean_out = out_by_type.mean(axis=0)             # (T, n_types)

        if len(type_costs) > 1:
            dense_c   = np.linspace(float(type_costs.min()), float(type_costs.max()), 80)
            dense_out = np.vstack([
                np.interp(dense_c, type_costs, mean_out[t, :])
                for t in range(mean_out.shape[0])
            ])
        else:
            dense_c   = type_costs.copy()
            dense_out = mean_out

        fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        extent = [float(periods[0]), float(periods[-1]),
                  float(dense_c.min()), float(dense_c.max())]
        im = ax.imshow(dense_out.T, origin='lower', aspect='auto',
                       extent=extent, cmap='magma', interpolation='bilinear')
        if dense_out.shape[1] > 1:
            X, Y = np.meshgrid(periods, dense_c)
            ax.contour(X, Y, dense_out.T, levels=8,
                       colors='white', linewidths=0.4, alpha=0.35)

        ax.axvline(x=0,       color='white', linestyle=':',  linewidth=2.0, alpha=0.85,
                   label='News arrives')
        ax.axvline(x=tau_bar, color='white', linestyle='--', linewidth=2.0, alpha=0.85,
                   label='Shock arrives')
        ax.legend(fontsize=9, loc='upper right',
                  facecolor='#333', labelcolor='white', framealpha=0.7)

        _style(ax, 'Extraction Wave by Cost Type and Period',
               'Periods relative to announcement', 'Marginal cost  c₁')
        fig.colorbar(im, ax=ax, pad=0.01, label='Mean extraction per firm')
        if save_path:
            fig.savefig(save_path)
        return fig

    # ------------------------------------------------------------------
    # 4.  Simulated firm paths through the event (4-panel)
    # ------------------------------------------------------------------

    def plot_simulation_paths(self, path_data: dict, save_path=None) -> plt.Figure:
        """
        Four-panel figure: market price, total output, firm survival, and leverage
        along simulated paths through the announcement event.
        Mean ± 1 std band shown across paths.
        """
        tau_bar = int(path_data.get('tau_bar', 1))
        periods = path_data.get('period', np.arange(path_data['market_price'].shape[1]))
        has_pre = int(path_data.get('pre_news_horizon', 0)) > 0

        def _stats(key):
            arr = path_data[key]
            return arr.mean(axis=0), arr.std(axis=0)

        P_m, P_s = _stats('market_price')
        Q_m, Q_s = _stats('total_output')
        A_m, _   = _stats('active_share')
        D_m, _   = _stats('cum_defaults')
        L_m, L_s = _stats('mean_leverage')

        fig, axs = plt.subplots(2, 2, figsize=(12, 8),
                                constrained_layout=True, sharex=True)
        axs = axs.ravel()

        # Top row: price and output with smooth curves and uncertainty bands
        for ax, m, s, title, ylabel, color in [
            (axs[0], P_m, P_s, 'Market Price',  'P(t)', C['blue']),
            (axs[1], Q_m, Q_s, 'Total Output',  'Q(t)', C['green']),
        ]:
            xs, ms  = _smooth(periods, m)
            _,  los = _smooth(periods, m - s)
            _,  his = _smooth(periods, m + s)
            ax.fill_between(xs, los, his, color=color, alpha=0.18, zorder=2)
            ax.plot(xs, ms, color=color, linewidth=2.0, zorder=3)
            _style(ax, title, ylabel=ylabel)

        # Bottom-left: active share and cumulative defaults
        xs, A_s  = _smooth(periods, A_m * 100)
        _,  D_s  = _smooth(periods, D_m * 100)
        axs[2].plot(xs, A_s, color=C['green'], linewidth=2.0, label='Active (%)')
        axs[2].plot(xs, D_s, color=C['red'],   linewidth=2.0,
                    linestyle='--', label='Cum. defaults (%)')
        axs[2].legend(fontsize=9)
        _style(axs[2], 'Firm Survival', ylabel='%')

        # Bottom-right: leverage
        xs, Ls  = _smooth(periods, L_m)
        _,  los = _smooth(periods, L_m - L_s)
        _,  his = _smooth(periods, L_m + L_s)
        axs[3].fill_between(xs, los, his, color=C['purple'], alpha=0.18)
        axs[3].plot(xs, Ls, color=C['purple'], linewidth=2.0)
        _style(axs[3], 'Mean Leverage  B/(θPR)', ylabel='leverage ratio')

        x_lo = float(periods[0]) - 0.4
        x_hi = float(periods[-1]) + 0.4
        for ax in axs:
            ax.set_xlim(x_lo, x_hi)
            _shade_phases(ax, tau_bar, x_lo, x_hi, has_pre=has_pre)
        for ax in axs[2:]:
            ax.set_xlabel('Periods relative to announcement')

        fig.suptitle('Simulated Firm Paths — Pre-News → Announcement → Shock',
                     fontsize=13, fontweight='bold')
        if save_path:
            fig.savefig(save_path)
        return fig

    # ------------------------------------------------------------------
    # 5.  Myopic vs. forward-looking lender comparison
    # ------------------------------------------------------------------

    def plot_lender_comparison(self, outcome_myopic, outcome_fl,
                               s: int = 0, iz: int = None,
                               save_path=None) -> plt.Figure:
        """
        2×2 comparison of Variant A (myopic) and Variant B (forward-looking) lenders.
        Panels: output, price, default rate, stranded share — all plotted against tau.
        """
        tau_bar = outcome_myopic.tau_bar
        if iz is None:
            iz = outcome_myopic.total_output_grids[0].shape[1] // 2

        tau_vals = np.arange(tau_bar + 1)

        def _extract(oc):
            return (
                oc.output_path(s=s, iz=iz),
                oc.price_path(s=s, iz=iz),
                np.array(oc.default_rates)        * 100,
                np.array(oc.mean_stranded_shares) * 100,
            )

        Q_m, P_m, D_m, S_m = _extract(outcome_myopic)
        Q_f, P_f, D_f, S_f = _extract(outcome_fl)

        kw_m = dict(color=C['blue'],   linewidth=2.2, marker='o', markersize=4,
                    label='Myopic lenders (A)')
        kw_f = dict(color=C['orange'], linewidth=2.2, marker='s', markersize=4,
                    linestyle='--', label='Forward-looking lenders (B)')

        fig, axs = plt.subplots(2, 2, figsize=(12, 8),
                                constrained_layout=True, sharex=True)
        axs = axs.ravel()

        for ax, ym, yf, title, ylabel in [
            (axs[0], Q_m, Q_f, 'Total Output',     'Q*(τ)'),
            (axs[1], P_m, P_f, 'Market Price',      'P*(τ)'),
            (axs[2], D_m, D_f, 'Default Rate',      'default (%)'),
            (axs[3], S_m, S_f, 'Stranded Reserves', 'stranded (%)'),
        ]:
            ax.plot(tau_vals, ym, **kw_m)
            ax.plot(tau_vals, yf, **kw_f)
            ax.axvline(x=0, color=C['red'], linestyle='--', linewidth=1.4,
                       alpha=0.7, label='Shock')
            ax.invert_xaxis()
            ax.legend(fontsize=8)
            _style(ax, title, ylabel=ylabel)

        for ax in axs[2:]:
            ax.set_xlabel('Countdown  τ  (right → shock hits)')

        fig.suptitle('Myopic vs. Forward-Looking Lenders',
                     fontsize=13, fontweight='bold')
        if save_path:
            fig.savefig(save_path)
        return fig

    # ------------------------------------------------------------------
    # Back-compatibility shims (called by existing run_model.py code)
    # ------------------------------------------------------------------

    def plot_price_output_path(self, outcome, **kw):
        return self.plot_event_study(outcome, **kw)

    def plot_default_timeline(self, outcome, **kw):
        return self.plot_default_and_stranding(outcome, **kw)

    def plot_extraction_by_type(self, outcome, path_data, **kw):
        return self.plot_extraction_wave(path_data, **kw)

    def plot_countdown_simulation(self, path_data, **kw):
        return self.plot_simulation_paths(path_data, **kw)

    def plot_3d_dynamics(self, outcome, path_data=None, **kw):
        # 3D surface dropped; forward to the event-study panel instead
        return self.plot_event_study(outcome, **kw)

    def plot_lender_variant_comparison(self, outcome_myopic, outcome_fl, **kw):
        return self.plot_lender_comparison(outcome_myopic, outcome_fl, **kw)
