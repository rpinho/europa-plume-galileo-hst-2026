"""Unblinded 3-model reanalysis on public HST/STIS, Keck/NIRSPEC, and NASA PDS Galileo MAG Europa data."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from europa_plume.model_a_tidal import analyze_tidal_epochs
from europa_plume.model_b_galileo_mag import analyze_galileo_flyby, parse_pds_ephio_tab
from europa_plume.model_c_look_elsewhere import (
    calibrate_limb_lee,
    fit_hierarchical_plume_model,
    spatial_coincidence_probability,
)


def main() -> None:
    # --- Load verified UV/IR epoch catalog ---
    cat = json.loads(Path("data/europa_uv_ir_epochs.json").read_text(encoding="utf-8"))
    epochs = cat["epochs"]
    ta = np.array([e["ta_deg"] for e in epochs], dtype=float)
    det = np.array([e["detected"] for e in epochs], dtype=int)
    camp = np.array([e["campaign"] for e in epochs], dtype=str)
    thr = np.array([e["mass_thr_tonnes"] for e in epochs], dtype=float)
    stype = np.array([e["search_type"] for e in epochs], dtype=str)

    # === MODEL A: Sampling-Conditioned Tidal-Phase & Repeatability ===
    res_a_all = analyze_tidal_epochs(ta, det, campaigns=camp, n_perm=10000, seed=2026)

    # Per-campaign duty cycles & tidal BFs
    per_campaign = {}
    for c in sorted(set(camp)):
        m = camp == c
        r_c = analyze_tidal_epochs(ta[m], det[m], n_perm=5000, seed=2027)
        per_campaign[c] = {
            "n_obs": r_c.n_obs,
            "n_det": r_c.n_det,
            "duty_mean": r_c.duty_mean,
            "duty_ci95": r_c.duty_ci95,
            "bf_apo_0": r_c.bf_apo_0,
            "bf_free_0": r_c.bf_free_0,
            "perm_p_llr": r_c.perm_p_llr_unstrat,
        }

    # Sensitivity check: HST-only (Roth + Sparks) vs All UV/IR
    hst_mask = stype == "limb_uv"
    res_a_hst = analyze_tidal_epochs(ta[hst_mask], det[hst_mask], campaigns=camp[hst_mask], n_perm=10000, seed=2028)

    # === MODEL B: NASA PDS Galileo MAG Europa Flybys ===
    mag_dir = Path("data/raw/galileo_mag")
    flyby_specs = [
        ("E04_CTRL", "ORB04_EUR_EPHIO.TAB"),
        ("E11_CTRL", "ORB11_EUR_EPHIO.TAB"),
        ("E12_TARGET", "ORB12_EUR_EPHIO.TAB"),
        ("E14_CTRL", "ORB14_EUR_EPHIO.TAB"),
        ("E15_CTRL", "ORB15_EUR_EPHIO.TAB"),
        ("E19_CTRL", "ORB19_EUR_EPHIO.TAB"),
        ("E26_TARGET", "ORB26_EUR_EPHIO.TAB"),
    ]
    model_b_results = {}
    for label, fname in flyby_specs:
        fb = parse_pds_ephio_tab(mag_dir / fname, name=label)
        rb = analyze_galileo_flyby(fb, dt_sec=10.0, smooth_sigma_sec=0.0, n_surrogates=1000, seed=3000)
        model_b_results[label] = asdict(rb)

    # === MODEL C: Look-Elsewhere & Hierarchical Population Model ===
    # Calibrate HST limb LEE under Gaussian (df=None) and heavy-tailed Student-t5 (df=5)
    lee_g = calibrate_limb_lee(z_thr=3.0, n_ang=72, corr_len_deg=10.0, df_t=None, n_mc=30000, seed=4001)
    lee_t5 = calibrate_limb_lee(z_thr=3.0, n_ang=72, corr_len_deg=10.0, df_t=5.0, n_mc=30000, seed=4002)

    p_fa_gauss = np.where(stype == "limb_uv", lee_g["p_global"], 0.00135)
    p_fa_heavy = np.where(stype == "limb_uv", lee_t5["p_global"], 0.005)
    p_fa_naive = np.full(len(det), 0.00135)

    res_c_gauss = fit_hierarchical_plume_model(det, thr, p_fa_gauss)
    res_c_heavy = fit_hierarchical_plume_model(det, thr, p_fa_heavy)
    res_c_naive = fit_hierarchical_plume_model(det, thr, p_fa_naive)

    # Also HST-only under Gaussian vs heavy-tailed LEE (removes Keck IR detection)
    res_c_hst_gauss = fit_hierarchical_plume_model(det[hst_mask], thr[hst_mask], p_fa_gauss[hst_mask])
    res_c_hst_heavy = fit_hierarchical_plume_model(det[hst_mask], thr[hst_mask], p_fa_heavy[hst_mask])

    # Spatial coincidence of Sparks 2016 (2014-03-17) & 2017 (2016-02-22) within ~15 deg near Pwyll
    p_sparks_coinc = spatial_coincidence_probability(2, 15.0, n_mc=50000, seed=4003)

    summary = {
        "model_a_all_uv_ir": asdict(res_a_all),
        "model_a_hst_only": asdict(res_a_hst),
        "model_a_per_campaign": per_campaign,
        "model_b_galileo_mag": model_b_results,
        "model_c_hierarchical": {
            "lee_gaussian_3sig_p_global": lee_g["p_global"],
            "lee_student_t5_3sig_p_global": lee_t5["p_global"],
            "all_uv_ir_naive_fa": asdict(res_c_naive),
            "all_uv_ir_gaussian_lee": asdict(res_c_gauss),
            "all_uv_ir_heavy_t5_lee": asdict(res_c_heavy),
            "hst_only_gaussian_lee": asdict(res_c_hst_gauss),
            "hst_only_heavy_t5_lee": asdict(res_c_hst_heavy),
            "sparks_2_events_within_15deg_prob": p_sparks_coinc,
        },
    }

    out_path = Path("results/unblinded_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
