"""Permanent unit & bug-regression tests for Models A, B, and C."""

from __future__ import annotations

import numpy as np
import pytest

from europa_plume.model_a_tidal import (
    analyze_tidal_epochs,
    compute_exact_marginal_likelihoods,
    naive_rayleigh_test,
    simulate_tidal_epochs,
)
from europa_plume.model_b_galileo_mag import (
    FlybyData,
    analyze_galileo_flyby,
    fit_ambient_and_dipole_huber,
    parse_pds_ephio_tab,
    resample_and_smooth,
    simulate_synthetic_flyby,
)
from europa_plume.model_c_look_elsewhere import (
    calibrate_limb_lee,
    fit_hierarchical_plume_model,
    spatial_coincidence_probability,
)


def test_model_a_deterministic_and_recovers_strong_lock():
    rng = np.random.default_rng(101)
    f_deg, y = simulate_tidal_epochs(n_obs=50, alpha=-1.0, kappa=3.0, f0_deg=180.0, sampling_kappa=0.5, rng=rng)
    r1 = analyze_tidal_epochs(f_deg, y, n_perm=500, seed=7)
    r2 = analyze_tidal_epochs(f_deg, y, n_perm=500, seed=7)
    assert r1 == r2
    assert r1.bf_apo_0 > 10.0
    assert r1.perm_p_llr_unstrat < 0.05


def test_model_a_naive_rayleigh_fails_under_apocenter_bias_regression():
    """Regression proof: naive Rayleigh produces massive false positives under apocenter targeting bias, while Model A stays calibrated."""
    rng = np.random.default_rng(202)
    naive_fps = 0
    bf10_fps = 0
    n_trials = 60
    for _ in range(n_trials):
        f_deg, y = simulate_tidal_epochs(
            n_obs=40, alpha=np.log(0.25 / 0.75), kappa=0.0, sampling_kappa=2.5, sampling_mu_deg=180.0, rng=rng
        )
        if np.sum(y) >= 3:
            _, rp = naive_rayleigh_test(f_deg[y == 1])
            if rp < 0.05:
                naive_fps += 1
        ml = compute_exact_marginal_likelihoods(f_deg, y, n_alpha=41, n_kappa=25, n_phi=18)
        if ml["bf_apo_0"] > 10.0:
            bf10_fps += 1
    assert naive_fps / n_trials > 0.40
    assert bf10_fps / n_trials < 0.05


def test_model_b_bug1_regression_no_gaussian_ar1_singularity():
    """Bug #1 regression test: 10s boxcar bin-averaging preserves calibrated AR(1) null Z_wh (~3.8),
    whereas Gaussian smoothing (sigma=10s on dt=4s) caused AR(1) singularity inflating null Z_wh > 8."""
    rng = np.random.default_rng(303)
    z_fixed = []
    z_buggy = []
    for _ in range(15):
        fb = simulate_synthetic_flyby(amp_nt=0.0, ar1_phi=0.90, sigma_eta=3.0, rng=rng)
        r_fixed = analyze_galileo_flyby(fb, dt_sec=10.0, smooth_sigma_sec=0.0, n_surrogates=0)
        r_buggy = analyze_galileo_flyby(fb, dt_sec=4.0, smooth_sigma_sec=10.0, n_surrogates=0)
        z_fixed.append(r_fixed.peak_z_whitened)
        z_buggy.append(r_buggy.peak_z_whitened)
    assert float(np.median(z_fixed)) < 5.5
    assert float(np.median(z_buggy)) > 8.0


def test_model_b_bug2_regression_boxcar_suppresses_high_freq_harmonics():
    """Bug #2 regression test: true boxcar bin-averaging at dt=10s suppresses high-frequency 5s harmonics."""
    t_sec = np.arange(-200.0, 200.0, 0.333)
    # 5 s sinusoid (exact 2nd harmonic of dt=10s) of amplitude 20 nT
    ripple = 20.0 * np.sin(2.0 * np.pi * t_sec / 5.0)
    b_xyz = np.column_stack([ripple, ripple, ripple])
    pos = np.column_stack([0.0035 * t_sec, np.full_like(t_sec, 1.5), np.zeros_like(t_sec)])
    fb = FlybyData("SPIN_TEST", t_sec, b_xyz, pos, np.linalg.norm(pos, axis=1), 1.5, "2000-01-01T00:00:00")
    _, b_grid, _, _ = resample_and_smooth(fb, dt_sec=10.0, smooth_sigma_sec=0.0)
    assert float(np.max(np.abs(b_grid))) < 2.0


def test_model_b_minor1_regression_exact_spin_period_boxcar_nulls_19_2s():
    """MINOR-1 regression test: exact Galileo spin-period boxcar (dt=19.2s) nulls 19.2s ripple in interior,
    whereas dt=10.0s passes >50% of a 19.2s sinusoid."""
    t_sec = np.arange(-300.0, 300.0, 0.333)
    ripple = 20.0 * np.sin(2.0 * np.pi * t_sec / 19.2)
    b_xyz = np.column_stack([ripple, ripple, ripple])
    pos = np.column_stack([0.0035 * t_sec, np.full_like(t_sec, 1.5), np.zeros_like(t_sec)])
    fb = FlybyData("SPIN_19P2", t_sec, b_xyz, pos, np.linalg.norm(pos, axis=1), 1.5, "2000-01-01T00:00:00")
    _, b_10, _, _ = resample_and_smooth(fb, dt_sec=10.0, smooth_sigma_sec=0.0)
    _, b_19, _, _ = resample_and_smooth(fb, dt_sec=19.2, smooth_sigma_sec=0.0)
    # Interior bins (excluding partial boundary bins)
    assert float(np.max(np.abs(b_10[2:-2]))) > 10.0
    assert float(np.max(np.abs(b_19[2:-2]))) < 0.5


def test_model_b_fatal1_regression_symmetric_ca_window_for_high_altitude_flyby():
    """FATAL-1 regression test: high-altitude flybys (ca_r > 2.0 R_E) must scan a symmetric |t| <= 300s
    window (~61 samples) and compute non-zero max_b_rotation_deg, never collapsing to 1 point."""
    rng = np.random.default_rng(606)
    fb = simulate_synthetic_flyby(amp_nt=0.0, ca_r_re=2.5, ar1_phi=0.85, sigma_eta=2.5, rng=rng)
    res = analyze_galileo_flyby(fb, dt_sec=10.0, smooth_sigma_sec=0.0, n_surrogates=0)
    assert res.ca_r_re > 2.4
    assert res.n_search_samples >= 55
    assert res.max_b_rotation_deg > 0.0


def test_model_b_minor4_regression_dedup_pds_timestamps(tmp_path):
    """MINOR-4 regression test: PDS parser deduplicates consecutive dt=0 duplicate rows."""
    tab = tmp_path / "DUP.TAB"
    lines = []
    for i in range(25):
        lines.append(f"1997-12-16T12:00:{i:02d}.000   10.0  -20.0  -400.0  400.6   0.1   1.5   0.0\n")
    # Duplicate final row (dt=0)
    lines.append(lines[-1])
    tab.write_text("".join(lines), encoding="utf-8")
    fb = parse_pds_ephio_tab(tab)
    assert len(fb.t_sec) == 25
    assert np.all(np.diff(fb.t_sec) > 0.0)


def test_model_b_recovers_dipole_and_injected_plume():
    rng = np.random.default_rng(404)
    fb = simulate_synthetic_flyby(amp_nt=60.0, tau_sec=60.0, t0_sec=20.0, shape="bipolar", ar1_phi=0.85, sigma_eta=2.5, rng=rng)
    res = analyze_galileo_flyby(fb, dt_sec=10.0, smooth_sigma_sec=0.0, n_surrogates=0)
    assert res.peak_z_whitened > 8.0
    assert abs(res.peak_t_sec - 20.0) <= 20.0
    # Dipole recovery within ~15 nT R_E^3 of true [20, 95, -35]
    assert np.allclose(res.dipole_m_nt_re3, [20.0, 95.0, -35.0], atol=20.0)


def test_model_b_huber_beats_ols_on_dipole_with_strong_plume():
    """Verify Huber-IRLS dipole fit is less corrupted by a localized 100 nT plume than OLS."""
    rng = np.random.default_rng(505)
    fb = simulate_synthetic_flyby(amp_nt=100.0, tau_sec=50.0, t0_sec=0.0, shape="monopolar", ar1_phi=0.80, sigma_eta=1.5, rng=rng)
    t_g, b_g, p_g, _ = resample_and_smooth(fb, dt_sec=10.0, smooth_sigma_sec=0.0)
    _, _, m_huber = fit_ambient_and_dipole_huber(t_g, b_g, p_g, huber_c=1.345)
    _, _, m_ols = fit_ambient_and_dipole_huber(t_g, b_g, p_g, huber_c=1e9, max_iter=1)
    m_true = np.array([20.0, 95.0, -35.0])
    assert np.linalg.norm(m_huber - m_true) < np.linalg.norm(m_ols - m_true)


def test_model_c_lee_inflation_and_hierarchical_recovery():
    cal_g = calibrate_limb_lee(z_thr=3.0, n_ang=72, corr_len_deg=10.0, df_t=None, n_mc=10000, seed=11)
    cal_t = calibrate_limb_lee(z_thr=cal_g["z_crit_05"], n_ang=72, corr_len_deg=10.0, df_t=5.0, n_mc=10000, seed=12)
    assert cal_g["p_global"] > 0.03
    assert cal_t["p_global"] > 2.0 * 0.05  # heavy-tailed Student-t breaks Gaussian LEE calibration

    # Spatial coincidence check: 2 angles within 20 deg on a 360 deg circle -> exact prob = 40/360 = 0.1111
    p_coinc2 = spatial_coincidence_probability(2, 20.0, n_mc=40000, seed=13)
    assert abs(p_coinc2 - (40.0 / 360.0)) < 0.01

    # Hierarchical model distinguishes strong plume signal from pure FA
    thr = np.full(30, 1500.0)
    fa = np.full(30, 0.05)
    y_null = np.zeros(30, dtype=int)
    y_null[:1] = 1
    y_sig = np.zeros(30, dtype=int)
    y_sig[:10] = 1
    r_null = fit_hierarchical_plume_model(y_null, thr, fa)
    r_sig = fit_hierarchical_plume_model(y_sig, thr, fa)
    assert r_null.bf_plume_vs_fa < 1.0
    assert r_sig.bf_plume_vs_fa > 100.0


def test_model_c_minor3_regression_subthreshold_active_plume_preserves_fa():
    """MINOR-3 regression test: exact independent union p_phys + (1 - p_phys)*fa ensures an active
    sub-threshold plume (p_det_given_active -> 0) never suppresses background false alarms."""
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=int)
    # Arbitrarily high threshold (1e12 tonnes) -> p_det_given_active == 0 identically
    thr = np.full(10, 1e12)
    fa = np.full(10, 0.10)
    res = fit_hierarchical_plume_model(y, thr, fa)
    assert np.isclose(res.log_z1_plume, res.log_z0_fa_only, atol=1e-4)
    assert np.isclose(res.bf_plume_vs_fa, 1.0, atol=1e-3)
