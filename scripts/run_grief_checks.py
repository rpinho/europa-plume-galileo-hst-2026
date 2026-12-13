"""Quantitative stress tests for GRIEF.md attacking our own unblinded results."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from europa_plume.model_a_tidal import analyze_tidal_epochs
from europa_plume.model_b_galileo_mag import (
    analyze_galileo_flyby,
    estimate_flank_ar1,
    fit_ambient_and_dipole_huber,
    parse_pds_ephio_tab,
    resample_and_smooth,
    scan_alfven_templates,
)
from europa_plume.model_c_look_elsewhere import fit_hierarchical_plume_model


def main() -> None:
    unb = json.loads(Path("results/unblinded_summary.json").read_text(encoding="utf-8"))
    cat = json.loads(Path("data/europa_uv_ir_epochs.json").read_text(encoding="utf-8"))
    epochs = cat["epochs"]

    grief: dict[str, dict] = {}

    # Grief 1: Altitude confounding power-law fit across control flybys (E04, E19, E14, E11, E15)
    mb = unb["model_b_galileo_mag"]
    ctrl_keys = ["E04_CTRL", "E19_CTRL", "E14_CTRL", "E11_CTRL", "E15_CTRL"]
    r_ctrl = np.array([mb[k]["ca_r_re"] for k in ctrl_keys])
    db_ctrl = np.array([mb[k]["peak_delta_b_nt"] for k in ctrl_keys])
    # Fit log(db) = a + b * log(r)
    slope, intercept = np.polyfit(np.log(r_ctrl), np.log(db_ctrl), 1)
    pred_e12 = float(np.exp(intercept + slope * np.log(mb["E12_TARGET"]["ca_r_re"])))
    pred_e26 = float(np.exp(intercept + slope * np.log(mb["E26_TARGET"]["ca_r_re"])))
    grief["G1_altitude_confounding"] = {
        "control_powerlaw_slope_r": float(slope),
        "e12_ca_r_re": mb["E12_TARGET"]["ca_r_re"],
        "e12_extrapolated_ionosphere_delta_b_nt": pred_e12,
        "e12_observed_delta_b_nt": mb["E12_TARGET"]["peak_delta_b_nt"],
        "e12_excess_ratio": float(mb["E12_TARGET"]["peak_delta_b_nt"] / pred_e12),
        "e26_ca_r_re": mb["E26_TARGET"]["ca_r_re"],
        "e26_extrapolated_ionosphere_delta_b_nt": pred_e26,
        "e26_observed_delta_b_nt": mb["E26_TARGET"]["peak_delta_b_nt"],
        "e26_excess_ratio": float(mb["E26_TARGET"]["peak_delta_b_nt"] / pred_e26),
    }

    # Grief 2: E12 & E26 spin-period saturation robustness (exact dt=19.2s spin-period binning + tau >= 48s / 96s)
    sat_check = {}
    for label, fname in [("E12_TARGET", "ORB12_EUR_EPHIO.TAB"), ("E26_TARGET", "ORB26_EUR_EPHIO.TAB")]:
        fb = parse_pds_ephio_tab(Path("data/raw/galileo_mag") / fname, name=label)
        tg, bg, pg, rg = resample_and_smooth(fb, dt_sec=10.0, smooth_sigma_sec=0.0)
        _, res_xyz, _ = fit_ambient_and_dipole_huber(tg, bg, pg)
        phis, sigs, rms = estimate_flank_ar1(res_xyz, rg)
        s48 = scan_alfven_templates(tg, res_xyz, rg, phis, sigs, rms, taus_sec=(48.0, 96.0, 144.0))
        s96 = scan_alfven_templates(tg, res_xyz, rg, phis, sigs, rms, taus_sec=(96.0, 144.0))
        r19 = analyze_galileo_flyby(fb, dt_sec=19.2, smooth_sigma_sec=0.0, n_surrogates=0)
        sat_check[label] = {
            "exact_spin_bin_19p2s_z_wh": r19.peak_z_whitened,
            "exact_spin_bin_19p2s_delta_b_nt": r19.peak_delta_b_nt,
            "tau_ge_48s_z_wh": s48["peak_z_whitened"],
            "tau_ge_48s_delta_b_nt": s48["peak_delta_b_nt"],
            "tau_ge_96s_z_wh": s96["peak_z_whitened"],
            "tau_ge_96s_delta_b_nt": s96["peak_delta_b_nt"],
        }
    grief["G2_e12_saturation_lowfreq_only"] = sat_check

    # Grief 3: Model A sensitivity to adding Paganini M-band (2017-03-15, TA=34.5) and Galileo E12 (TA~196) & E26 (TA~235)
    ta = np.array([e["ta_deg"] for e in epochs], dtype=float)
    det = np.array([e["detected"] for e in epochs], dtype=int)
    camp = np.array([e["campaign"] for e in epochs], dtype=str)

    # + Paganini M-band
    r_mband = analyze_tidal_epochs(
        np.append(ta, 34.5), np.append(det, 0), campaigns=np.append(camp, "Paganini_Keck_IR"), n_perm=5000, seed=5001
    )
    # + Galileo E12 (det, TA=196) & E26 (det, TA=235)
    r_plus_gal = analyze_tidal_epochs(
        np.concatenate([ta, [196.0, 235.0]]),
        np.concatenate([det, [1, 1]]),
        campaigns=np.concatenate([camp, ["Galileo", "Galileo"]]),
        n_perm=5000,
        seed=5002,
    )
    grief["G3_model_a_sensitivity"] = {
        "plus_paganini_mband_bf_apo_0": r_mband.bf_apo_0,
        "plus_paganini_mband_perm_p_strat": r_mband.perm_p_llr_strat,
        "plus_galileo_e12_e26_bf_apo_0": r_plus_gal.bf_apo_0,
        "plus_galileo_e12_e26_perm_p_strat": r_plus_gal.perm_p_llr_strat,
    }

    # Grief 4: Model C file-drawer effect (+15 unpublished non-detections) & excluding Sparks transits (Giono et al. 2020 critique)
    thr = np.array([e["mass_thr_tonnes"] for e in epochs], dtype=float)
    stype = np.array([e["search_type"] for e in epochs], dtype=str)
    p_fa_t5 = np.where(stype == "limb_uv", unb["model_c_hierarchical"]["lee_student_t5_3sig_p_global"], 0.005)
    p_fa_g = np.where(stype == "limb_uv", unb["model_c_hierarchical"]["lee_gaussian_3sig_p_global"], 0.00135)

    # File drawer: +15 unpublished UV non-detections at thr=2000 t
    r_fd_g = fit_hierarchical_plume_model(
        np.concatenate([det, np.zeros(15)]),
        np.concatenate([thr, np.full(15, 2000.0)]),
        np.concatenate([p_fa_g, np.full(15, unb["model_c_hierarchical"]["lee_gaussian_3sig_p_global"])]),
    )
    r_fd_t5 = fit_hierarchical_plume_model(
        np.concatenate([det, np.zeros(15)]),
        np.concatenate([thr, np.full(15, 2000.0)]),
        np.concatenate([p_fa_t5, np.full(15, unb["model_c_hierarchical"]["lee_student_t5_3sig_p_global"])]),
    )

    # Excluding Sparks transits (Roth + Paganini only: 22 epochs, 2 detections)
    no_sparks = camp != "Sparks_STIS_Transit"
    r_nosparks_g = fit_hierarchical_plume_model(det[no_sparks], thr[no_sparks], p_fa_g[no_sparks])
    r_nosparks_t5 = fit_hierarchical_plume_model(det[no_sparks], thr[no_sparks], p_fa_t5[no_sparks])

    grief["G4_file_drawer_and_no_sparks"] = {
        "file_drawer_plus15_gaussian_bf": r_fd_g.bf_plume_vs_fa,
        "file_drawer_plus15_heavy_t5_bf": r_fd_t5.bf_plume_vs_fa,
        "file_drawer_plus15_post_p_active_t5": r_fd_t5.post_p_active_mean,
        "no_sparks_roth_paganini_gaussian_bf": r_nosparks_g.bf_plume_vs_fa,
        "no_sparks_roth_paganini_heavy_t5_bf": r_nosparks_t5.bf_plume_vs_fa,
    }

    out_path = Path("results/grief_checks.json")
    out_path.write_text(json.dumps(grief, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(grief, indent=2))


if __name__ == "__main__":
    main()
