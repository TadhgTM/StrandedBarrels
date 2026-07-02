"""
Price-process calibration for the Stranded Barrels model.

Implements the estimation promised in the paper (Methodology Section 4.2):

    log P_bar_t = mu_{s_t} + z_t,   z_t = rho * z_{t-1} + eps_t,  eps_t ~ N(0, sigma^2)

with s_t a two-state Markov chain.  This is exactly Hamilton's (1989)
Markov-switching-in-mean autoregression: the regime shifts the *mean* mu and the
deviation z = log P - mu follows a common AR(1).  We estimate it by maximum
likelihood (EM + quasi-Newton via the Hamilton filter) on monthly *real* WTI.

Data (FRED, fetched into ../data):
    MCOILWTICO : nominal WTI spot, monthly, $/bbl   (1986-01 .. )
    CPIAUCSL   : CPI-U, monthly, SA, 1982-84=100    (1947-01 .. )

Real WTI is nominal deflated by CPI to the dollars of `deflate_to`
(default: last month of the estimation window).

Outputs a CalibrationResult that maps directly onto ModelParameters fields
(mu_H, mu_L, rho, sigma, pi_HL, pi_LH).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.regime_switching.markov_autoregression import (
        MarkovAutoregression,
    )
    _HAVE_SM = True
except Exception:  # pragma: no cover
    _HAVE_SM = False


PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    """Estimated price-process parameters and supporting statistics."""

    # Model-mapped parameters
    mu_H: float
    mu_L: float
    rho: float
    sigma: float
    pi_HL: float          # Pr(s_t = L | s_{t-1} = H)
    pi_LH: float          # Pr(s_t = H | s_{t-1} = L)

    # Derived / diagnostic
    P_H: float            # exp(mu_H), real $/bbl high-regime mean
    P_L: float            # exp(mu_L), real $/bbl low-regime mean
    duration_H: float     # expected months in H = 1 / pi_HL
    duration_L: float     # expected months in L = 1 / pi_LH
    stationary_H: float
    stationary_L: float

    # Estimation metadata
    sample_start: str
    sample_end: str
    n_obs: int
    deflate_to: str
    log_likelihood: float
    aic: float
    bic: float
    sigma2: float
    converged: bool
    estimator: str

    def to_param_overrides(self) -> dict:
        """Return the dict of ModelParameters fields to override."""
        return {
            "mu_H": float(self.mu_H),
            "mu_L": float(self.mu_L),
            "rho": float(self.rho),
            "sigma": float(self.sigma),
            "pi_HL": float(self.pi_HL),
            "pi_LH": float(self.pi_LH),
        }

    def to_annual(self, months_per_period: int = 12) -> "CalibrationResult":
        """
        Exact time-aggregation of the monthly process to an annual model period.

        The model's discount/depreciation/interest (beta=0.95, r=0.05,
        delta=0.10) are annual, so the price process is sampled once per
        `months_per_period` months.  Because the regime chain and the AR(1)
        transitory block are independent, the m-step-sampled process is exactly:

            rho_a   = rho_m ** m
            sigma_a = sqrt( Var(z) * (1 - rho_a**2) ),  Var(z)=sigma_m^2/(1-rho_m^2)
            P_a     = P_m ** m         (m-step regime transition matrix)
            mu      unchanged (level means)
        """
        m = int(months_per_period)
        rho_a = self.rho ** m
        var_z = self.sigma ** 2 / (1.0 - self.rho ** 2)
        sigma_a = float(np.sqrt(var_z * (1.0 - rho_a ** 2)))

        # Annual regime transition = monthly matrix to the m-th power.
        # Rows index s_{t-1}, cols index s_t;  [H, L] ordering.
        Pm = np.array([[1.0 - self.pi_HL, self.pi_HL],
                       [self.pi_LH, 1.0 - self.pi_LH]])
        Pa = np.linalg.matrix_power(Pm, m)
        pi_HL_a = float(Pa[0, 1])
        pi_LH_a = float(Pa[1, 0])
        denom = pi_HL_a + pi_LH_a

        return CalibrationResult(
            mu_H=self.mu_H, mu_L=self.mu_L, rho=rho_a, sigma=sigma_a,
            pi_HL=pi_HL_a, pi_LH=pi_LH_a,
            P_H=self.P_H, P_L=self.P_L,
            duration_H=1.0 / pi_HL_a if pi_HL_a > 0 else np.inf,
            duration_L=1.0 / pi_LH_a if pi_LH_a > 0 else np.inf,
            stationary_H=pi_LH_a / denom, stationary_L=pi_HL_a / denom,
            sample_start=self.sample_start, sample_end=self.sample_end,
            n_obs=self.n_obs, deflate_to=self.deflate_to,
            log_likelihood=self.log_likelihood, aic=self.aic, bic=self.bic,
            sigma2=sigma_a ** 2, converged=self.converged,
            estimator=self.estimator + f" [annualized x{m}]",
        )

    def summary(self) -> str:
        lines = [
            "Regime-switching AR(1) calibration  (Hamilton 1989 ML on real WTI)",
            "-" * 64,
            f"  Sample        : {self.sample_start} .. {self.sample_end} "
            f"({self.n_obs} monthly obs, real {self.deflate_to} $)",
            f"  Estimator     : {self.estimator}  (converged={self.converged})",
            f"  log L = {self.log_likelihood:.2f}   AIC = {self.aic:.1f}   "
            f"BIC = {self.bic:.1f}",
            "",
            f"  mu_H = {self.mu_H:.4f}   ->  P_H = ${self.P_H:5.1f}/bbl (real)",
            f"  mu_L = {self.mu_L:.4f}   ->  P_L = ${self.P_L:5.1f}/bbl (real)",
            f"  rho  = {self.rho:.4f}    sigma = {self.sigma:.4f}",
            f"  pi_HL = {self.pi_HL:.4f}  (E[dur H] = {self.duration_H:5.1f} months)",
            f"  pi_LH = {self.pi_LH:.4f}  (E[dur L] = {self.duration_L:5.1f} months)",
            f"  stationary P(H) = {self.stationary_H:.3f}, "
            f"P(L) = {self.stationary_L:.3f}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_real_wti(
    data_dir: Path = DATA_DIR,
    start: str = "1990-01-01",
    end: str = "2025-12-01",
    deflate_to: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load nominal WTI and CPI, build the monthly real-WTI series.

    Returns a DataFrame indexed by month with columns
    ['wti_nominal', 'cpi', 'wti_real', 'log_real'].
    """
    wti = pd.read_csv(data_dir / "wti_monthly.csv")
    cpi = pd.read_csv(data_dir / "cpi_monthly.csv")
    for df, col in ((wti, "MCOILWTICO"), (cpi, "CPIAUCSL")):
        df["date"] = pd.to_datetime(df["observation_date"])
        df.rename(columns={col: "value"}, inplace=True)

    wti = wti[["date", "value"]].rename(columns={"value": "wti_nominal"})
    cpi = cpi[["date", "value"]].rename(columns={"value": "cpi"})
    df = wti.merge(cpi, on="date", how="inner").set_index("date").sort_index()
    df = df.loc[start:end].copy()
    df = df.dropna()

    base_label = deflate_to if deflate_to is not None else str(df.index[-1].date())
    base_cpi = float(df["cpi"].asof(pd.to_datetime(base_label)))
    df["wti_real"] = df["wti_nominal"] * (base_cpi / df["cpi"])
    df["log_real"] = np.log(df["wti_real"])
    df.attrs["deflate_to"] = base_label
    df.attrs["base_cpi"] = base_cpi
    return df


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def _extract_transition(res, hi: int, lo: int) -> Tuple[float, float]:
    """
    Pull (pi_HL, pi_LH) from a fitted statsmodels Markov-switching result.

    statsmodels stores regime_transition[i, j] = Pr(s_t = i | s_{t-1} = j).
    """
    T = np.asarray(res.regime_transition)
    if T.ndim == 3:                      # (k, k, nobs) for time-varying; take first
        T = T[:, :, 0]
    # pi_HL = Pr(L | H) = T[lo, hi];  pi_LH = Pr(H | L) = T[hi, lo]
    pi_HL = float(T[lo, hi])
    pi_LH = float(T[hi, lo])
    return pi_HL, pi_LH


def estimate_regime_switching_ar1(
    log_real: np.ndarray,
    seed: int = 0,
    search_reps: int = 25,
) -> dict:
    """
    Fit the two-regime, switching-mean, common-AR(1), common-variance model.

    y_t = mu_{s_t} + rho * (y_{t-1} - mu_{s_{t-1}}) + eps_t,  eps ~ N(0, sigma^2)

    Returns a dict of estimated primitives plus the fitted result object.
    """
    if not _HAVE_SM:
        raise RuntimeError("statsmodels is required for ML estimation.")

    y = np.asarray(log_real, dtype=float)
    mod = MarkovAutoregression(
        y, k_regimes=2, order=1, trend="c",
        switching_ar=False, switching_variance=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.random.seed(seed)
        res = mod.fit(search_reps=search_reps, maxiter=500, disp=False)

    p = dict(zip(res.model.param_names, np.asarray(res.params, dtype=float)))
    mu0 = float(p["const[0]"])
    mu1 = float(p["const[1]"])
    rho = float(p["ar.L1"])
    sigma2 = float(p["sigma2"])

    # Label the higher-mean regime as High.
    if mu0 >= mu1:
        hi, lo, mu_H, mu_L = 0, 1, mu0, mu1
    else:
        hi, lo, mu_H, mu_L = 1, 0, mu1, mu0

    pi_HL, pi_LH = _extract_transition(res, hi, lo)

    return {
        "mu_H": mu_H, "mu_L": mu_L, "rho": rho,
        "sigma": float(np.sqrt(sigma2)), "sigma2": sigma2,
        "pi_HL": pi_HL, "pi_LH": pi_LH,
        "hi_regime": hi, "lo_regime": lo,
        "log_likelihood": float(res.llf),
        "aic": float(res.aic), "bic": float(res.bic),
        "converged": bool(res.mle_retvals.get("converged", True))
        if hasattr(res, "mle_retvals") else True,
        "result": res,
    }


def calibrate(
    data_dir: Path = DATA_DIR,
    start: str = "1990-01-01",
    end: str = "2025-12-01",
    deflate_to: Optional[str] = None,
    seed: int = 0,
    save: bool = True,
) -> Tuple[CalibrationResult, pd.DataFrame, object]:
    """
    End-to-end calibration: load real WTI, estimate, package the result.

    Returns (CalibrationResult, real-WTI DataFrame, fitted statsmodels result).
    """
    df = load_real_wti(data_dir, start, end, deflate_to)
    est = estimate_regime_switching_ar1(df["log_real"].to_numpy(), seed=seed)

    pi_HL = max(est["pi_HL"], 1e-6)
    pi_LH = max(est["pi_LH"], 1e-6)
    denom = pi_HL + pi_LH
    stationary_H = pi_LH / denom
    stationary_L = pi_HL / denom

    result = CalibrationResult(
        mu_H=est["mu_H"], mu_L=est["mu_L"], rho=est["rho"], sigma=est["sigma"],
        pi_HL=pi_HL, pi_LH=pi_LH,
        P_H=float(np.exp(est["mu_H"])), P_L=float(np.exp(est["mu_L"])),
        duration_H=1.0 / pi_HL, duration_L=1.0 / pi_LH,
        stationary_H=stationary_H, stationary_L=stationary_L,
        sample_start=str(df.index[0].date()), sample_end=str(df.index[-1].date()),
        n_obs=int(len(df)), deflate_to=str(df.attrs["deflate_to"]),
        log_likelihood=est["log_likelihood"], aic=est["aic"], bic=est["bic"],
        sigma2=est["sigma2"], converged=est["converged"],
        estimator="MarkovAutoregression(k=2, order=1, switching mean)",
    )

    if save:
        data_dir.mkdir(parents=True, exist_ok=True)
        out = {k: v for k, v in asdict(result).items()}
        with open(data_dir / "calibration_price_process.json", "w") as fh:
            json.dump(out, fh, indent=2)
        df.to_csv(data_dir / "real_wti_monthly.csv")

    return result, df, est["result"]


def load_calibrated_overrides(
    data_dir: Path = DATA_DIR, annual: bool = True
) -> dict:
    """
    Load the saved calibration JSON and return ModelParameters overrides.

    Falls back to re-running `calibrate()` if no JSON is present.
    """
    fname = ("calibration_price_process_annual.json" if annual
             else "calibration_price_process.json")
    path = data_dir / fname
    if not path.exists():
        res, _, _ = calibrate(data_dir=data_dir, save=True)
        res = res.to_annual(12) if annual else res
        return res.to_param_overrides()
    with open(path) as fh:
        d = json.load(fh)
    return {k: float(d[k]) for k in
            ("mu_H", "mu_L", "rho", "sigma", "pi_HL", "pi_LH")}


# Documented non-price calibration (model is in *real* dollars).
#   r      : real cost of debt = real risk-free (~1.5%) + energy HY spread (~3.5%)
#   theta  : RBL advance rate against PV of proved reserves (industry 50-65%)
CALIBRATED_FINANCING = {"r": 0.05, "theta": 0.65}


def make_calibrated_parameters(
    base=None,
    annual: bool = True,
    pi_LH: Optional[float] = None,
    extra: Optional[dict] = None,
):
    """
    Build a ModelParameters with data-anchored price + documented financing.

    Parameters
    ----------
    pi_LH : float, optional
        Override the (empirically transient) low-regime exit rate.  The energy-
        transition counterfactual is pi_LH -> 0 (near-absorbing low regime);
        the data-estimated value (~0.84/yr) is "business as usual".
    extra : dict, optional
        Any further ModelParameters overrides (grid sizes, scenario shifts).
    """
    from dataclasses import replace
    try:
        from .parameters import ModelParameters
    except ImportError:
        from parameters import ModelParameters

    base = base or ModelParameters()
    over = load_calibrated_overrides(annual=annual)
    over.update(CALIBRATED_FINANCING)
    if pi_LH is not None:
        over["pi_LH"] = float(pi_LH)
    if extra:
        over.update(extra)
    return replace(base, **over)


def plot_calibration(df: pd.DataFrame, fitted, result: CalibrationResult,
                     lo_regime: int, save_path: Optional[Path] = None):
    """Real WTI with the smoothed low-regime probability shaded underneath."""
    import matplotlib.pyplot as plt

    smp = np.asarray(fitted.smoothed_marginal_probabilities)
    if smp.shape[0] == 2:           # (k, nobs) -> (nobs, k)
        smp = smp.T
    p_low = smp[:, lo_regime]
    dates = df.index[-len(p_low):]
    real = df["wti_real"].to_numpy()[-len(p_low):]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 5.2), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax1.plot(dates, real, color="#1b3a5b", lw=1.3, label="Real WTI (2025 $/bbl)")
    ax1.axhline(result.P_H, color="#2e7d32", ls="--", lw=1,
                label=f"$\\mu_H$: ${result.P_H:.0f}")
    ax1.axhline(result.P_L, color="#c62828", ls="--", lw=1,
                label=f"$\\mu_L$: ${result.P_L:.0f}")
    ax1.fill_between(dates, real.min(), real.max(), where=p_low > 0.5,
                     color="#c62828", alpha=0.10, step="mid",
                     label="Low-regime (P>0.5)")
    ax1.set_ylabel("Real WTI ($/bbl)")
    ax1.legend(loc="upper left", fontsize=8, ncol=2)
    ax1.set_title("Markov-switching AR(1) calibration of real WTI "
                  f"({result.sample_start[:4]}–{result.sample_end[:4]})")

    ax2.fill_between(dates, 0, p_low, color="#c62828", alpha=0.6)
    ax2.set_ylabel("P(low\nregime)", fontsize=8)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Year")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    res, df, fitted = calibrate()
    print(res.summary())
    print()
    ann = res.to_annual(12)
    # Persist the annual (model-frequency) parameterization too.
    with open(DATA_DIR / "calibration_price_process_annual.json", "w") as fh:
        json.dump({k: v for k, v in asdict(ann).items()}, fh, indent=2)
    print("Annual (model-frequency) parameterization:")
    print(ann.summary())

    # Recover which statsmodels regime is the low one for the figure.
    _est = estimate_regime_switching_ar1(df["log_real"].to_numpy())
    fig = plot_calibration(df, fitted, res, lo_regime=_est["lo_regime"],
                           save_path=PROJECT_ROOT / "figures" / "calibration_wti_regimes.pdf")
    print(f"\nFigure saved to figures/calibration_wti_regimes.pdf")
