"""Model A: Sampling-conditioned tidal-phase & repeatability detector.

Tests whether Europa plume detections cluster near orbital apocenter (f = 180 deg)
or any orbital phase f0 once observational targeting bias is conditioned out.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import expit, logsumexp, betaincinv


@dataclass(frozen=True)
class ModelAResult:
    n_obs: int
    n_det: int
    duty_mean: float
    duty_ci95: tuple[float, float]
    log_z0: float
    log_z1_apo: float
    log_z1_free: float
    bf_apo_0: float
    bf_free_0: float
    llr_apo: float
    perm_p_llr_unstrat: float
    perm_p_llr_strat: float
    naive_rayleigh_z: float
    naive_rayleigh_p: float
    cond_r_diff: float
    perm_p_r_unstrat: float
    perm_p_r_strat: float
    posterior_kappa_apo_mean: float


def _log_binom_lik_vec(y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Stable Bernoulli log-likelihood for binary y (N,) and logit eta (..., N)."""
    # log p = y * eta - log(1 + exp(eta)) = y * eta - logaddexp(0, eta)
    return np.sum(y * eta - np.logaddexp(0.0, eta), axis=-1)


def _gauss_legendre_grid(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    x = 0.5 * (b - a) * nodes + 0.5 * (a + b)
    w = 0.5 * (b - a) * weights
    return x, w


def _log_normal_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return -0.5 * np.log(2.0 * np.pi * sigma**2) - 0.5 * ((x - mu) / sigma) ** 2


def _log_halfnormal_pdf(x: np.ndarray, sigma: float) -> np.ndarray:
    return 0.5 * np.log(2.0 / (np.pi * sigma**2)) - 0.5 * (x / sigma) ** 2


def compute_exact_marginal_likelihoods(
    true_anomaly_deg: np.ndarray,
    detected: np.ndarray,
    alpha_mu: float = -1.5,
    alpha_sigma: float = 2.0,
    kappa_sigma: float = 2.0,
    n_alpha: int = 81,
    n_kappa: int = 51,
    n_phi: int = 36,
) -> dict[str, float]:
    """Deterministic Gauss-Legendre marginal likelihoods for H0, H1_apo, H1_free."""
    f_rad = np.deg2rad(np.asarray(true_anomaly_deg, dtype=float))
    y = np.asarray(detected, dtype=float)
    if f_rad.shape != y.shape or f_rad.ndim != 1 or len(y) == 0:
        raise ValueError("true_anomaly_deg and detected must be non-empty 1D arrays of equal length")

    # Alpha grid: [mu - 5*sigma, mu + 5*sigma]
    a_grid, a_w = _gauss_legendre_grid(alpha_mu - 5.0 * alpha_sigma, alpha_mu + 5.0 * alpha_sigma, n_alpha)
    log_pa = _log_normal_pdf(a_grid, alpha_mu, alpha_sigma) + np.log(a_w)

    # H0: eta = alpha
    ll0 = _log_binom_lik_vec(y, a_grid[:, None] * np.ones((1, len(y))))
    log_z0 = float(logsumexp(ll0 + log_pa))

    # Kappa grid: [0, 5*kappa_sigma]
    k_grid, k_w = _gauss_legendre_grid(0.0, 5.0 * kappa_sigma, n_kappa)
    log_pk = _log_halfnormal_pdf(k_grid, kappa_sigma) + np.log(k_w)

    # H1_apo: eta = alpha + kappa * cos(f - pi)
    cos_apo = np.cos(f_rad - np.pi)
    eta_apo = a_grid[:, None, None] + k_grid[None, :, None] * cos_apo[None, None, :]
    ll1_apo = _log_binom_lik_vec(y, eta_apo)
    log_joint_apo = ll1_apo + log_pa[:, None] + log_pk[None, :]
    log_z1_apo = float(logsumexp(log_joint_apo))

    # Posterior mean of kappa under H1_apo
    log_post_k = logsumexp(log_joint_apo, axis=0) - log_z1_apo
    post_kappa_mean = float(np.sum(np.exp(log_post_k) * k_grid))

    # Max log-likelihood ratio for H1_apo vs H0 on grid (fast & exact enough for permutation test)
    llr_apo = float(np.max(ll1_apo) - np.max(ll0))

    # H1_free: eta = alpha + kappa * cos(f - f0), f0 uniform on [0, 2*pi)
    phi_grid = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    log_pphi = -np.log(n_phi)  # midpoint rule on periodic [0, 2pi) is spectrally accurate
    log_z1_free_per_phi = np.empty(n_phi, dtype=float)
    for j, f0 in enumerate(phi_grid):
        cos_f0 = np.cos(f_rad - f0)
        eta_f0 = a_grid[:, None, None] + k_grid[None, :, None] * cos_f0[None, None, :]
        ll_f0 = _log_binom_lik_vec(y, eta_f0)
        log_z1_free_per_phi[j] = float(logsumexp(ll_f0 + log_pa[:, None] + log_pk[None, :]))
    log_z1_free = float(logsumexp(log_z1_free_per_phi + log_pphi))

    return {
        "log_z0": log_z0,
        "log_z1_apo": log_z1_apo,
        "log_z1_free": log_z1_free,
        "bf_apo_0": float(np.exp(np.clip(log_z1_apo - log_z0, -500.0, 500.0))),
        "bf_free_0": float(np.exp(np.clip(log_z1_free - log_z0, -500.0, 500.0))),
        "llr_apo": llr_apo,
        "posterior_kappa_apo_mean": post_kappa_mean,
    }


def _fast_apocenter_score(cos_apo: np.ndarray, y: np.ndarray) -> float:
    """Sufficient statistic for apocenter-locked logistic regression: sum(y * cos(f - pi)).

    Because sum(y) is invariant under permutations of y, the score statistic
    T = sum(y_i * cos(f_i - pi)) is strictly monotone with the one-sided apocenter
    logistic MLE for fixed (f_i, sum(y_i)).
    """
    return float(np.dot(y, cos_apo))


def _circular_r(f_rad: np.ndarray) -> float:
    if len(f_rad) == 0:
        return 0.0
    c = float(np.mean(np.cos(f_rad)))
    s = float(np.mean(np.sin(f_rad)))
    return float(np.hypot(c, s))


def naive_rayleigh_test(f_det_deg: np.ndarray) -> tuple[float, float]:
    """Standard unconditioned Rayleigh test on detection phases only (known to fail under biased sampling)."""
    n = len(f_det_deg)
    if n == 0:
        return 0.0, 1.0
    r = _circular_r(np.deg2rad(f_det_deg))
    z = n * (r**2)
    # Standard Berens / Mardia small-sample approximation
    p = np.exp(-z) * (1.0 + (2.0 * z - z**2) / (4.0 * n) - (24.0 * z - 132.0 * z**2 + 76.0 * z**3 - 9.0 * z**4) / (288.0 * n**2))
    return float(z), float(np.clip(p, 0.0, 1.0))


def analyze_tidal_epochs(
    true_anomaly_deg: np.ndarray,
    detected: np.ndarray,
    campaigns: np.ndarray | None = None,
    n_perm: int = 5000,
    seed: int = 42,
) -> ModelAResult:
    """Full Model A analysis on a set of observation epochs."""
    f_deg = np.asarray(true_anomaly_deg, dtype=float)
    y = np.asarray(detected, dtype=int)
    n_obs = len(y)
    n_det = int(np.sum(y))

    if campaigns is None:
        camp = np.zeros(n_obs, dtype=int)
    else:
        _, camp = np.unique(np.asarray(campaigns), return_inverse=True)

    # Beta(1,1) uniform prior posterior for duty cycle
    a_post = 1.0 + n_det
    b_post = 1.0 + (n_obs - n_det)
    duty_mean = a_post / (a_post + b_post)
    duty_ci95 = (float(betaincinv(a_post, b_post, 0.025)), float(betaincinv(a_post, b_post, 0.975)))

    ml = compute_exact_marginal_likelihoods(f_deg, y)

    f_rad = np.deg2rad(f_deg)
    cos_apo = np.cos(f_rad - np.pi)
    t_obs = _fast_apocenter_score(cos_apo, y)

    r_all = _circular_r(f_rad)
    r_det = _circular_r(f_rad[y == 1]) if n_det > 0 else 0.0
    r_diff_obs = r_det - r_all
    ray_z, ray_p = naive_rayleigh_test(f_deg[y == 1])

    rng = np.random.default_rng(seed)

    # Unstratified permutations
    cnt_t_un = 0
    cnt_r_un = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        if _fast_apocenter_score(cos_apo, yp) >= t_obs - 1e-12:
            cnt_t_un += 1
        rp = (_circular_r(f_rad[yp == 1]) - r_all) if n_det > 0 else 0.0
        if rp >= r_diff_obs - 1e-12:
            cnt_r_un += 1
    p_t_un = (cnt_t_un + 1.0) / (n_perm + 1.0)
    p_r_un = (cnt_r_un + 1.0) / (n_perm + 1.0)

    # Campaign-stratified permutations
    unique_camps = np.unique(camp)
    camp_idx = [np.where(camp == c)[0] for c in unique_camps]
    cnt_t_st = 0
    cnt_r_st = 0
    for _ in range(n_perm):
        yp = np.empty_like(y)
        for idx in camp_idx:
            yp[idx] = rng.permutation(y[idx])
        if _fast_apocenter_score(cos_apo, yp) >= t_obs - 1e-12:
            cnt_t_st += 1
        rp = (_circular_r(f_rad[yp == 1]) - r_all) if n_det > 0 else 0.0
        if rp >= r_diff_obs - 1e-12:
            cnt_r_st += 1
    p_t_st = (cnt_t_st + 1.0) / (n_perm + 1.0)
    p_r_st = (cnt_r_st + 1.0) / (n_perm + 1.0)

    return ModelAResult(
        n_obs=n_obs,
        n_det=n_det,
        duty_mean=duty_mean,
        duty_ci95=duty_ci95,
        log_z0=ml["log_z0"],
        log_z1_apo=ml["log_z1_apo"],
        log_z1_free=ml["log_z1_free"],
        bf_apo_0=ml["bf_apo_0"],
        bf_free_0=ml["bf_free_0"],
        llr_apo=ml["llr_apo"],
        perm_p_llr_unstrat=float(p_t_un),
        perm_p_llr_strat=float(p_t_st),
        naive_rayleigh_z=ray_z,
        naive_rayleigh_p=ray_p,
        cond_r_diff=float(r_diff_obs),
        perm_p_r_unstrat=float(p_r_un),
        perm_p_r_strat=float(p_r_st),
        posterior_kappa_apo_mean=ml["posterior_kappa_apo_mean"],
    )


def simulate_tidal_epochs(
    n_obs: int,
    alpha: float,
    kappa: float,
    f0_deg: float = 180.0,
    sampling_kappa: float = 2.0,
    sampling_mu_deg: float = 180.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic epochs with configurable apocenter targeting bias and tidal lock."""
    if rng is None:
        rng = np.random.default_rng(0)
    if sampling_kappa > 0.0:
        f_rad = rng.vonmises(np.deg2rad(sampling_mu_deg), sampling_kappa, size=n_obs) % (2.0 * np.pi)
    else:
        f_rad = rng.uniform(0.0, 2.0 * np.pi, size=n_obs)
    f_deg = np.rad2deg(f_rad)
    eta = alpha + kappa * np.cos(f_rad - np.deg2rad(f0_deg))
    probs = expit(eta)
    y = rng.binomial(1, probs).astype(int)
    return f_deg, y
