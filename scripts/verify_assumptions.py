"""Executable numerical proofs and counterexamples for ASSUMPTIONS.md (A1-A8)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr

from europa_plume.model_a_tidal import (
    analyze_tidal_epochs,
    compute_exact_marginal_likelihoods,
    naive_rayleigh_test,
    simulate_tidal_epochs,
)
from europa_plume.model_b_galileo_mag import (
    analyze_galileo_flyby,
    fit_ambient_and_dipole_huber,
    resample_and_smooth,
    simulate_synthetic_flyby,
)
from europa_plume.model_c_look_elsewhere import (
    calibrate_limb_lee,
    fit_hierarchical_plume_model,
    spatial_coincidence_probability,
)


def main() -> None:
    out: dict[str, dict] = {}

    # A1: Observational targeting bias (naive Rayleigh vs sampling-conditioned Model A)
    rng = np.random.default_rng(1001)
    naive_fp = 0
    cond_bf10_fp = 0
    n_a1 = 300
    for _ in range(n_a1):
        f_deg, y = simulate_tidal_epochs(35, np.log(0.2 / 0.8), 0.0, sampling_kappa=2.0, sampling_mu_deg=180.0, rng=rng)
        if np.sum(y) >= 3:
            _, rp = naive_rayleigh_test(f_deg[y == 1])
            if rp < 0.05:
                naive_fp += 1
        ml = compute_exact_marginal_likelihoods(f_deg, y, n_alpha=41, n_kappa=25, n_phi=18)
        if ml["bf_apo_0"] > 10.0:
            cond_bf10_fp += 1
    out["A1_targeting_bias"] = {
        "n_trials": n_a1,
        "naive_rayleigh_fpr_05": naive_fp / n_a1,
        "conditioned_bf10_fpr": cond_bf10_fp / n_a1,
    }

    # A2: Campaign confounding / Simpson's paradox (unstratified vs campaign-stratified permutation)
    rng = np.random.default_rng(1002)
    unstrat_fp = 0
    strat_fp = 0
    n_a2 = 200
    for _ in range(n_a2):
        # Camp 1: 15 targeted apocenter HST epochs, flat 40% rate (kappa=0)
        f1, y1 = simulate_tidal_epochs(15, np.log(0.40 / 0.60), 0.0, sampling_kappa=3.0, sampling_mu_deg=180.0, rng=rng)
        # Camp 2: 20 blind uniform Keck epochs, flat 5% rate (kappa=0)
        f2, y2 = simulate_tidal_epochs(20, np.log(0.05 / 0.95), 0.0, sampling_kappa=0.0, rng=rng)
        f_all = np.concatenate([f1, f2])
        y_all = np.concatenate([y1, y2])
        camps = np.array(["HST"] * 15 + ["Keck"] * 20)
        res = analyze_tidal_epochs(f_all, y_all, campaigns=camps, n_perm=300, seed=int(rng.integers(1e6)))
        if res.perm_p_llr_unstrat < 0.05:
            unstrat_fp += 1
        if res.perm_p_llr_strat < 0.05:
            strat_fp += 1
    out["A2_simpson_campaign_confounding"] = {
        "n_trials": n_a2,
        "unstratified_perm_fpr_05": unstrat_fp / n_a2,
        "campaign_stratified_perm_fpr_05": strat_fp / n_a2,
    }

    # A3 & A4: Red-noise inflation & Gaussian-smoothing AR(1) singularity
    rng = np.random.default_rng(1003)
    z_wh, z_naive, z_gauss = [], [], []
    for _ in range(100):
        fb = simulate_synthetic_flyby(amp_nt=0.0, ar1_phi=0.90, sigma_eta=3.0, rng=rng)
        r_fix = analyze_galileo_flyby(fb, dt_sec=10.0, smooth_sigma_sec=0.0, n_surrogates=0)
        r_bug = analyze_galileo_flyby(fb, dt_sec=4.0, smooth_sigma_sec=10.0, n_surrogates=0)
        z_wh.append(r_fix.peak_z_whitened)
        z_naive.append(r_fix.peak_z_naive)
        z_gauss.append(r_bug.peak_z_whitened)
    out["A3_A4_red_noise_and_smoothing"] = {
        "n_trials": 100,
        "whitened_boxcar10s_median": float(np.median(z_wh)),
        "whitened_boxcar10s_99": float(np.quantile(z_wh, 0.99)),
        "naive_unwhitened_median": float(np.median(z_naive)),
        "naive_unwhitened_99": float(np.quantile(z_naive, 0.99)),
        "buggy_gaussian_ar1_median": float(np.median(z_gauss)),
        "buggy_gaussian_ar1_99": float(np.quantile(z_gauss, 0.99)),
    }

    # A5: OLS vs Huber-IRLS induced dipole subtraction under 100 nT plume
    rng = np.random.default_rng(1005)
    err_huber, err_ols = [], []
    m_true = np.array([20.0, 95.0, -35.0])
    for _ in range(100):
        fb = simulate_synthetic_flyby(amp_nt=100.0, tau_sec=60.0, t0_sec=0.0, shape="monopolar", ar1_phi=0.85, sigma_eta=2.0, rng=rng)
        tg, bg, pg, _ = resample_and_smooth(fb, dt_sec=10.0, smooth_sigma_sec=0.0)
        _, _, m_h = fit_ambient_and_dipole_huber(tg, bg, pg, huber_c=1.345)
        _, _, m_o = fit_ambient_and_dipole_huber(tg, bg, pg, huber_c=1e9, max_iter=1)
        err_huber.append(float(np.linalg.norm(m_h - m_true)))
        err_ols.append(float(np.linalg.norm(m_o - m_true)))
    out["A5_huber_vs_ols_dipole"] = {
        "n_trials": 100,
        "huber_median_dipole_err_nt_re3": float(np.median(err_huber)),
        "ols_median_dipole_err_nt_re3": float(np.median(err_ols)),
        "huber_wins_fraction": float(np.mean(np.array(err_huber) < np.array(err_ols))),
    }

    # A6 & A7: Look-elsewhere over limb angles & Heavy-tailed Student-t aurora/limb systematics
    cal_g3 = calibrate_limb_lee(3.0, n_ang=72, corr_len_deg=10.0, df_t=None, n_mc=30000, seed=1006)
    cal_t5_at_g05 = calibrate_limb_lee(cal_g3["z_crit_05"], n_ang=72, corr_len_deg=10.0, df_t=5.0, n_mc=30000, seed=1007)
    cal_t5_at_3 = calibrate_limb_lee(3.0, n_ang=72, corr_len_deg=10.0, df_t=5.0, n_mc=30000, seed=1008)
    out["A6_A7_limb_lee_and_heavy_tails"] = {
        "gaussian_p_local_3sig": cal_g3["p_local"],
        "gaussian_p_global_3sig": cal_g3["p_global"],
        "gaussian_n_eff": cal_g3["n_eff_approx"],
        "gaussian_z_crit_05": cal_g3["z_crit_05"],
        "student_t5_fpr_at_gaussian_z05": cal_t5_at_g05["p_global"],
        "student_t5_fpr_at_3sig": cal_t5_at_3["p_global"],
        "spatial_coinc_2_within_20deg": spatial_coincidence_probability(2, 20.0, n_mc=50000, seed=1009),
        "spatial_coinc_3_within_20deg": spatial_coincidence_probability(3, 20.0, n_mc=50000, seed=1010),
    }

    # A8: Detection-threshold inhomogeneity bias
    # True plume: p_active = 0.40, mu_M = 3.1 (~1260 t), sigma = 0.4
    # Camp 1 (20 epochs, thr=2500 t) vs Camp 2 (20 epochs, thr=800 t)
    thr_hi = np.full(20, 2500.0)
    thr_lo = np.full(20, 800.0)
    p_det_hi = 0.40 * float(ndtr((3.1 - np.log10(2500.0)) / 0.4))
    p_det_lo = 0.40 * float(ndtr((3.1 - np.log10(800.0)) / 0.4))
    # Naive pooled rate vs hierarchical recovery on expected counts
    y_exp = np.array([1] * round(20 * p_det_hi) + [0] * (20 - round(20 * p_det_hi)) + [1] * round(20 * p_det_lo) + [0] * (20 - round(20 * p_det_lo)))
    res_h = fit_hierarchical_plume_model(y_exp, np.concatenate([thr_hi, thr_lo]), np.full(40, 0.02))
    out["A8_threshold_inhomogeneity"] = {
        "true_p_active": 0.40,
        "true_mu_log10_mass": 3.1,
        "expected_rate_high_thr_2500t": p_det_hi,
        "expected_rate_low_thr_800t": p_det_lo,
        "naive_pooled_duty_estimate": float(np.mean(y_exp)),
        "hierarchical_post_p_active_mean": res_h.post_p_active_mean,
        "hierarchical_post_mu_mean": res_h.post_mu_log10_mass_mean,
    }

    p = Path("results/assumptions_proofs.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
