"""Model C: Hierarchical detection-sensitivity & look-elsewhere false-alarm model.

Engine 1: Calibrates spatial look-elsewhere false-alarm probabilities on circular
limb search grids with correlated Gaussian or heavy-tailed Student-t noise.
Engine 2: Computes exact marginal likelihoods & Bayes factors for an intermittent
physical plume population (duty cycle p_active, log-normal mass distribution) vs
pure look-elsewhere false alarms across heterogeneous instrument thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp, ndtr, gammaln


@dataclass(frozen=True)
class ModelCResult:
    n_obs: int
    n_det: int
    log_z0_fa_only: float
    log_z1_plume: float
    bf_plume_vs_fa: float
    post_p_active_mean: float
    post_p_active_ci95: tuple[float, float]
    post_mu_log10_mass_mean: float
    post_mu_log10_mass_ci95: tuple[float, float]


def circular_corr_matrix(n_ang: int, corr_len_deg: float) -> np.ndarray:
    """Circular Gaussian-kernel correlation matrix on [0, 360) deg."""
    angles = np.linspace(0.0, 360.0, n_ang, endpoint=False)
    diff = np.abs(angles[:, None] - angles[None, :])
    cdiff = np.minimum(diff, 360.0 - diff)
    if corr_len_deg <= 0.0:
        return np.eye(n_ang, dtype=float)
    cov = np.exp(-0.5 * (cdiff / corr_len_deg) ** 2)
    # Tiny jitter for positive-definiteness
    cov += 1e-8 * np.eye(n_ang)
    return cov


def simulate_limb_max_z(
    n_trials: int,
    n_ang: int = 72,
    corr_len_deg: float = 10.0,
    df_t: float | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate max limb excursion Z and its peak angle (deg) under correlated Gaussian or Student-t noise."""
    rng = np.random.default_rng(seed)
    cov = circular_corr_matrix(n_ang, corr_len_deg)
    L = np.linalg.cholesky(cov)
    g = rng.standard_normal((n_trials, n_ang)) @ L.T

    if df_t is not None:
        # Scale by chi-square to produce multivariate Student-t with variance normalized to 1 (for df > 2)
        chi2_draws = rng.chisquare(df_t, size=(n_trials, 1))
        scale = np.sqrt(df_t / chi2_draws)
        # Normalize marginal variance to 1.0 when df_t > 2 so Z is in units of marginal sigma
        if df_t > 2.0:
            scale *= np.sqrt((df_t - 2.0) / df_t)
        fields = g * scale
    else:
        fields = g

    idx_max = np.argmax(fields, axis=1)
    max_z = fields[np.arange(n_trials), idx_max]
    peak_deg = idx_max * (360.0 / n_ang)
    return max_z, peak_deg


def calibrate_limb_lee(
    z_thr: float,
    n_ang: int = 72,
    corr_len_deg: float = 10.0,
    df_t: float | None = None,
    n_mc: int = 20000,
    seed: int = 123,
) -> dict[str, float]:
    """Compute LEE-calibrated global false-alarm probability and effective trial factor."""
    max_z, _ = simulate_limb_max_z(n_mc, n_ang=n_ang, corr_len_deg=corr_len_deg, df_t=df_t, seed=seed)
    p_local = float(1.0 - ndtr(z_thr))
    p_global = float(np.mean(max_z >= z_thr))
    z_crit_05 = float(np.quantile(max_z, 0.95))
    z_crit_01 = float(np.quantile(max_z, 0.99))
    n_eff = (p_global / p_local) if p_local > 1e-12 else float("nan")
    return {
        "z_thr": float(z_thr),
        "p_local": p_local,
        "p_global": p_global,
        "z_crit_05": z_crit_05,
        "z_crit_01": z_crit_01,
        "n_eff_approx": float(n_eff),
    }


def spatial_coincidence_probability(
    n_detections: int,
    max_arc_deg: float,
    n_mc: int = 50000,
    seed: int = 99,
) -> float:
    """Probability that n_detections uniform random limb angles all fall within an arc of width max_arc_deg."""
    if n_detections <= 1:
        return 1.0
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0.0, 360.0, size=(n_mc, n_detections))
    ang.sort(axis=1)
    # Circular span = 360 - max gap between adjacent sorted angles
    gaps = np.diff(ang, axis=1)
    wrap_gap = (360.0 - ang[:, -1]) + ang[:, 0]
    max_gap = np.maximum(np.max(gaps, axis=1), wrap_gap)
    span = 360.0 - max_gap
    return float(np.mean(span <= max_arc_deg))


def _gauss_legendre_grid(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * nodes + 0.5 * (a + b), 0.5 * (b - a) * weights


def _log_beta_pdf(x: np.ndarray, a: float, b: float) -> np.ndarray:
    x_c = np.clip(x, 1e-12, 1.0 - 1e-12)
    log_norm = gammaln(a + b) - gammaln(a) - gammaln(b)
    return log_norm + (a - 1.0) * np.log(x_c) + (b - 1.0) * np.log(1.0 - x_c)


def fit_hierarchical_plume_model(
    detected: np.ndarray,
    mass_thr_tonnes: np.ndarray,
    p_fa: np.ndarray,
    sigma_log10_mass: float = 0.4,
    beta_prior: tuple[float, float] = (1.0, 3.0),
    mu_bounds: tuple[float, float] = (2.5, 4.0),
    n_p: int = 61,
    n_mu: int = 61,
) -> ModelCResult:
    """Exact quadrature Bayes factor for intermittent physical plume population vs pure false alarms."""
    y = np.asarray(detected, dtype=float)
    log_thr = np.log10(np.asarray(mass_thr_tonnes, dtype=float))
    fa = np.clip(np.asarray(p_fa, dtype=float), 1e-9, 1.0 - 1e-9)

    if not (y.shape == log_thr.shape == fa.shape) or y.ndim != 1 or len(y) == 0:
        raise ValueError("detected, mass_thr_tonnes, and p_fa must be non-empty 1D arrays of equal length")

    # H0: p_active = 0 (pure false alarms)
    log_z0 = float(np.sum(y * np.log(fa) + (1.0 - y) * np.log(1.0 - fa)))

    # H1: integrate over p_active in (0, 1) and mu_M in mu_bounds (Gauss-Legendre nodes are strictly interior)
    p_grid, p_w = _gauss_legendre_grid(0.0, 1.0, n_p)
    mu_grid, mu_w = _gauss_legendre_grid(mu_bounds[0], mu_bounds[1], n_mu)

    log_prior_p = _log_beta_pdf(p_grid, beta_prior[0], beta_prior[1]) + np.log(p_w)
    log_prior_mu = -np.log(mu_bounds[1] - mu_bounds[0]) + np.log(mu_w)

    # Detection probability given active: 1 - Phi((log_thr - mu)/sigma) = Phi((mu - log_thr)/sigma)
    # Shape: (n_mu, N)
    p_det_given_active = ndtr((mu_grid[:, None] - log_thr[None, :]) / sigma_log10_mass)

    # Exact independent union detection probability: p_phys + (1 - p_phys) * fa
    # Ensures an active sub-threshold plume never suppresses background false alarms.
    p_phys = p_grid[:, None, None] * p_det_given_active[None, :, :]
    p_comb = p_phys + (1.0 - p_phys) * fa[None, None, :]
    p_comb = np.clip(p_comb, 1e-12, 1.0 - 1e-12)

    ll1 = np.sum(y[None, None, :] * np.log(p_comb) + (1.0 - y[None, None, :]) * np.log(1.0 - p_comb), axis=-1)
    log_joint = ll1 + log_prior_p[:, None] + log_prior_mu[None, :]
    log_z1 = float(logsumexp(log_joint))

    # Marginal posteriors
    log_post_p = logsumexp(log_joint, axis=1) - log_z1
    w_p = np.exp(log_post_p)
    w_p /= np.sum(w_p)
    p_mean = float(np.sum(w_p * p_grid))
    cdf_p = np.cumsum(w_p)
    p_ci = (float(np.interp(0.025, cdf_p, p_grid)), float(np.interp(0.975, cdf_p, p_grid)))

    log_post_mu = logsumexp(log_joint, axis=0) - log_z1
    w_mu = np.exp(log_post_mu)
    w_mu /= np.sum(w_mu)
    mu_mean = float(np.sum(w_mu * mu_grid))
    cdf_mu = np.cumsum(w_mu)
    mu_ci = (float(np.interp(0.025, cdf_mu, mu_grid)), float(np.interp(0.975, cdf_mu, mu_grid)))

    return ModelCResult(
        n_obs=len(y),
        n_det=int(np.sum(y)),
        log_z0_fa_only=log_z0,
        log_z1_plume=log_z1,
        bf_plume_vs_fa=float(np.exp(np.clip(log_z1 - log_z0, -500.0, 500.0))),
        post_p_active_mean=p_mean,
        post_p_active_ci95=p_ci,
        post_mu_log10_mass_mean=mu_mean,
        post_mu_log10_mass_ci95=mu_ci,
    )
