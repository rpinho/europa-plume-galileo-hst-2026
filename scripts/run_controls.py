"""Pre-unblinding control suite: >=2,000 nulls and >=2,000 injections across Models A, B, C."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import ndtr

from europa_plume.model_a_tidal import (
    compute_exact_marginal_likelihoods,
    naive_rayleigh_test,
    simulate_tidal_epochs,
    _fast_apocenter_score,
)
from europa_plume.model_b_galileo_mag import (
    analyze_galileo_flyby,
    simulate_synthetic_flyby,
)
from europa_plume.model_c_look_elsewhere import (
    calibrate_limb_lee,
    fit_hierarchical_plume_model,
    simulate_limb_max_z,
)


def _model_a_null_chunk(args: tuple[int, int, int]) -> dict[str, list[float]]:
    start_idx, n_trials, base_seed = args
    rng = np.random.default_rng(base_seed + start_idx)
    bfs = []
    perm_ps = []
    naive_ray_ps = []
    for _ in range(n_trials):
        # Strongly apocenter-biased sampling, uniform detection probability p0 = 0.20
        f_deg, y = simulate_tidal_epochs(
            n_obs=35, alpha=np.log(0.20 / 0.80), kappa=0.0, sampling_kappa=2.0, sampling_mu_deg=180.0, rng=rng
        )
        ml = compute_exact_marginal_likelihoods(f_deg, y, n_alpha=51, n_kappa=35, n_phi=24)
        bfs.append(ml["bf_apo_0"])
        # Fast permutation p-value (200 perms per null trial is unbiased for FPR calibration)
        cos_apo = np.cos(np.deg2rad(f_deg) - np.pi)
        t_obs = _fast_apocenter_score(cos_apo, y)
        cnt = 0
        for _ in range(200):
            if _fast_apocenter_score(cos_apo, rng.permutation(y)) >= t_obs - 1e-12:
                cnt += 1
        perm_ps.append((cnt + 1.0) / 201.0)
        if np.sum(y) >= 3:
            _, rp = naive_rayleigh_test(f_deg[y == 1])
            naive_ray_ps.append(rp)
    return {"bf": bfs, "perm_p": perm_ps, "naive_ray_p": naive_ray_ps}


def _model_a_inj_chunk(args: tuple[int, int, int, float]) -> list[float]:
    start_idx, n_trials, base_seed, kappa_true = args
    rng = np.random.default_rng(base_seed + start_idx)
    bfs = []
    for _ in range(n_trials):
        f_deg, y = simulate_tidal_epochs(
            n_obs=35, alpha=-1.5, kappa=kappa_true, f0_deg=180.0, sampling_kappa=1.0, sampling_mu_deg=180.0, rng=rng
        )
        ml = compute_exact_marginal_likelihoods(f_deg, y, n_alpha=51, n_kappa=35, n_phi=24)
        bfs.append(ml["bf_apo_0"])
    return bfs


def _model_b_null_chunk(args: tuple[int, int, int]) -> dict[str, list[float]]:
    start_idx, n_trials, base_seed = args
    rng = np.random.default_rng(base_seed + start_idx)
    z_wh = []
    z_naive = []
    for _ in range(n_trials):
        fb = simulate_synthetic_flyby(amp_nt=0.0, ar1_phi=0.90, sigma_eta=3.0, rng=rng)
        res = analyze_galileo_flyby(fb, n_surrogates=0)
        z_wh.append(res.peak_z_whitened)
        z_naive.append(res.peak_z_naive)
    return {"z_wh": z_wh, "z_naive": z_naive}


def _model_b_inj_chunk(args: tuple[int, int, int]) -> dict[str, list[float]]:
    start_idx, n_trials, base_seed = args
    rng = np.random.default_rng(base_seed + start_idx)
    z_wh = []
    amp_list = []
    dt_err = []
    for _ in range(n_trials):
        amp = float(rng.uniform(15.0, 100.0))
        tau = float(rng.uniform(30.0, 120.0))
        t0 = float(rng.uniform(-180.0, 180.0))
        shape = "bipolar" if rng.random() < 0.5 else "monopolar"
        fb = simulate_synthetic_flyby(amp_nt=amp, tau_sec=tau, t0_sec=t0, shape=shape, ar1_phi=0.90, sigma_eta=3.0, rng=rng)
        res = analyze_galileo_flyby(fb, n_surrogates=0)
        z_wh.append(res.peak_z_whitened)
        amp_list.append(amp)
        dt_err.append(abs(res.peak_t_sec - t0))
    return {"z_wh": z_wh, "amp": amp_list, "dt_err": dt_err}


def _model_c_hier_chunk(args: tuple[int, int, int, float, float]) -> list[float]:
    start_idx, n_trials, base_seed, p_active, mu_m = args
    rng = np.random.default_rng(base_seed + start_idx)
    n_ep = 35
    # Heterogeneous thresholds mimicking HST/STIS (~1500-2500 t) & Keck (~700-2500 t)
    thr = rng.uniform(700.0, 2600.0, size=n_ep)
    p_fa = np.full(n_ep, 0.05)
    bfs = []
    for _ in range(n_trials):
        if p_active > 0.0:
            p_det_act = ndtr((mu_m - np.log10(thr)) / 0.4)
            p = p_active * p_det_act + (1.0 - p_active) * p_fa
        else:
            p = p_fa
        y = rng.binomial(1, p)
        res = fit_hierarchical_plume_model(y, thr, p_fa, n_p=41, n_mu=41)
        bfs.append(res.bf_plume_vs_fa)
    return bfs


def _chunk_specs(total: int, workers: int) -> list[tuple[int, int]]:
    base = total // workers
    rem = total % workers
    out = []
    idx = 0
    for w in range(workers):
        sz = base + (1 if w < rem else 0)
        if sz > 0:
            out.append((idx, sz))
            idx += sz
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default="results/controls_summary.json")
    args = parser.parse_args()

    t_start = time.time()
    n = args.n_trials
    w = max(1, min(args.workers, 4))
    chunks = _chunk_specs(n, w)

    print(f"Running pre-unblinding controls: N={n} nulls & N={n} injections per model, workers={w}")

    with ProcessPoolExecutor(max_workers=w) as ex:
        # --- Model A ---
        a_null_res = list(ex.map(_model_a_null_chunk, [(i, sz, 10000) for i, sz in chunks]))
        a_null_bf = np.concatenate([r["bf"] for r in a_null_res])
        a_null_perm_p = np.concatenate([r["perm_p"] for r in a_null_res])
        a_null_naive_ray_p = np.concatenate([r["naive_ray_p"] for r in a_null_res])

        a_inj2_bf = np.concatenate(list(ex.map(_model_a_inj_chunk, [(i, sz, 20000, 2.0) for i, sz in chunks])))
        a_inj3_bf = np.concatenate(list(ex.map(_model_a_inj_chunk, [(i, sz, 30000, 3.0) for i, sz in chunks])))

        # --- Model B ---
        b_null_res = list(ex.map(_model_b_null_chunk, [(i, sz, 40000) for i, sz in chunks]))
        b_null_z_wh = np.concatenate([r["z_wh"] for r in b_null_res])
        b_null_z_naive = np.concatenate([r["z_naive"] for r in b_null_res])

        b_inj_res = list(ex.map(_model_b_inj_chunk, [(i, sz, 50000) for i, sz in chunks]))
        b_inj_z_wh = np.concatenate([r["z_wh"] for r in b_inj_res])
        b_inj_amp = np.concatenate([r["amp"] for r in b_inj_res])
        b_inj_dt = np.concatenate([r["dt_err"] for r in b_inj_res])

        # --- Model C ---
        c_null_bf = np.concatenate(list(ex.map(_model_c_hier_chunk, [(i, sz, 60000, 0.0, 3.3) for i, sz in chunks])))
        c_inj_bf = np.concatenate(list(ex.map(_model_c_hier_chunk, [(i, sz, 70000, 0.30, 3.3) for i, sz in chunks])))

    # Model C Engine 1: Limb LEE calibration
    lee_cal = calibrate_limb_lee(z_thr=3.0, n_ang=72, corr_len_deg=10.0, df_t=None, n_mc=20000, seed=80000)
    lee_verify_max_z, _ = simulate_limb_max_z(n, n_ang=72, corr_len_deg=10.0, df_t=None, seed=80001)
    lee_fpr_at_local_3sig = float(np.mean(lee_verify_max_z >= 3.0))
    lee_fpr_at_cal_05 = float(np.mean(lee_verify_max_z >= lee_cal["z_crit_05"]))

    # Model B split-half calibration check (first half sets 99% threshold, second half measures empirical FPR)
    half = n // 2
    b_z95_first = float(np.quantile(b_null_z_wh[:half], 0.95))
    b_z95_second = float(np.quantile(b_null_z_wh[half:], 0.95))
    b_z99_thresh = float(np.quantile(b_null_z_wh[:half], 0.99))
    b_null_fpr_99 = float(np.mean(b_null_z_wh[half:] >= b_z99_thresh))
    b_z99_full = float(np.quantile(b_null_z_wh, 0.99))

    strong_mask = b_inj_amp >= 40.0
    b_strong_rec = float(np.mean(b_inj_z_wh[strong_mask] >= b_z99_full))
    rec_mask = strong_mask & (b_inj_z_wh >= b_z99_full)
    b_loc_ok = float(np.mean(b_inj_dt[rec_mask] <= 24.0)) if np.any(rec_mask) else 0.0

    # Assemble summary & gate checks
    gates = {
        "A_null_bf10_lt_0.02": float(np.mean(a_null_bf > 10.0)) < 0.02,
        "A_null_perm_fpr_in_0.035_0.065": 0.035 <= float(np.mean(a_null_perm_p < 0.05)) <= 0.065,
        "A_inj_k2_bf3_ge_0.70": float(np.mean(a_inj2_bf > 3.0)) >= 0.70,
        "A_inj_k3_bf3_ge_0.90": float(np.mean(a_inj3_bf > 3.0)) >= 0.90,
        "B_null_z95_stability_within_10pct": abs(b_z95_first - b_z95_second) / b_z95_first <= 0.10,
        "B_null_fpr_99_le_0.015": b_null_fpr_99 <= 0.015,
        "B_inj_strong_rec_ge_0.95": b_strong_rec >= 0.95,
        "B_inj_loc_24s_ge_0.90": b_loc_ok >= 0.90,
        "C_lee_local3sig_inflated_gt_0.03": lee_fpr_at_local_3sig > 0.03,
        "C_lee_cal05_fpr_in_0.04_0.06": 0.04 <= lee_fpr_at_cal_05 <= 0.06,
        "C_hier_null_bf10_lt_0.02": float(np.mean(c_null_bf > 10.0)) < 0.02,
        "C_hier_inj_bf3_ge_0.85": float(np.mean(c_inj_bf > 3.0)) >= 0.85,
        "C_hier_inj_bf10_ge_0.70": float(np.mean(c_inj_bf > 10.0)) >= 0.70,
    }

    summary = {
        "n_trials_per_arm": n,
        "elapsed_sec": round(time.time() - t_start, 2),
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "model_a": {
            "null_fpr_bf10": float(np.mean(a_null_bf > 10.0)),
            "null_fpr_bf3": float(np.mean(a_null_bf > 3.0)),
            "null_perm_fpr_05": float(np.mean(a_null_perm_p < 0.05)),
            "null_naive_rayleigh_fpr_05": float(np.mean(a_null_naive_ray_p < 0.05)),
            "inj_k2_rec_bf3": float(np.mean(a_inj2_bf > 3.0)),
            "inj_k3_rec_bf3": float(np.mean(a_inj3_bf > 3.0)),
            "inj_k3_median_bf": float(np.median(a_inj3_bf)),
        },
        "model_b": {
            "null_z_wh_median": float(np.median(b_null_z_wh)),
            "null_z_wh_95_first": b_z95_first,
            "null_z_wh_95_second": b_z95_second,
            "null_z_wh_99": b_z99_full,
            "null_fpr_at_99_thresh": b_null_fpr_99,
            "null_z_naive_median": float(np.median(b_null_z_naive)),
            "null_z_naive_99": float(np.quantile(b_null_z_naive, 0.99)),
            "naive_inflation_factor_median": float(np.median(b_null_z_naive) / np.median(b_null_z_wh)),
            "inj_all_rec_99": float(np.mean(b_inj_z_wh >= b_z99_full)),
            "inj_strong_ge40nT_rec_99": b_strong_rec,
            "inj_strong_loc_le24s": b_loc_ok,
        },
        "model_c": {
            "lee_p_local_3sig": lee_cal["p_local"],
            "lee_fpr_at_local_3sig": lee_fpr_at_local_3sig,
            "lee_z_crit_05": lee_cal["z_crit_05"],
            "lee_fpr_at_cal_05": lee_fpr_at_cal_05,
            "lee_n_eff": lee_cal["n_eff_approx"],
            "hier_null_fpr_bf10": float(np.mean(c_null_bf > 10.0)),
            "hier_inj_rec_bf3": float(np.mean(c_inj_bf > 3.0)),
            "hier_inj_rec_bf10": float(np.mean(c_inj_bf > 10.0)),
            "hier_inj_median_bf": float(np.median(c_inj_bf)),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
