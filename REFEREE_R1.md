# REFEREE_R1.md — Independent CLEAN_ROOM Audit

**Target**: `europa-plume-galileo-hst-2026` (commit `c5167ce`)  
**Audit Date (UTC)**: 2026-12-13  
**VERDICT: REVISE**

---

## 1. Verification Summary & Reproducibility Receipts

- **Unit & regression suite (`pytest`)**: `7 passed in 2.35s` (`.venv/bin/pytest -v`).
- **Exact reproducibility**: Re-running `scripts/run_unblinded.py` and `scripts/run_grief_checks.py` produced bit-for-bit identical output (`diff -u` exit code `0`) against `results/unblinded_summary.json` and `results/grief_checks.json`.
- **Headline numbers checked**:
  - **Model A**: `bf_apo_0 = 0.6378` (`0.638`), `bf_free_0 = 0.6523`, campaign-stratified `perm_p_llr_strat = 0.1908` vs naive Rayleigh `72.13%` FPR (`results/controls_summary.json:24`). Gauss-Legendre quadrature verified to `1.32e-08` upon doubling `(n_alpha, n_kappa, n_phi)`.
  - **Model B**: Galileo `E12_TARGET` (`Z_wh = 113.67`, `peak_delta_b_nt = 77.86 nT`, `surrogate_p = 0.001`) and `E26_TARGET` (`Z_wh = 157.38`, `peak_delta_b_nt = 44.38 nT`, `surrogate_p = 0.001`) verified. Both survive exact Galileo spin-period boxcar binning (`dt = 19.2 s`: `E12 Z_wh = 132.66, dB = 73.98 nT`; `E26 Z_wh = 178.31, dB = 37.87 nT`) and `tau >= 96 s` cuts. **However, the headline `r^-2.97` scaling and `2.82x` / `2.02x` ratios are invalidated by a fatal windowing bug (see FATAL-1 below).**
  - **Model C**: UV/IR limb LEE `lee_n_eff = 41.37` (`41.4x`), `bf_plume_vs_fa` drops from `2.24e10` (naive) to `657.50` (Gaussian LEE) to `19.84` (heavy-tailed Student-$t_5$ LEE), and HST-only heavy-tailed `BF = 3.866` (`3.87`), file-drawer `+15` `BF = 5.60`, no-Sparks `BF = 5.10`.

The core qualitative conclusions of Models A and C, and the qualitative detection of E12/E26 anomalies in Model B, are sound. However, one headline quantitative claim (`r^-2.97`, `2.82x` / `2.02x`) is an artifact of an asymmetric search-window bug, and three additional methodological/protocol defects require fixes before acceptance.

---

## 2. FATAL Items (Must Fix Before Acceptance)

### FATAL-1: Asymmetric Search-Window Bug Invalidates the Headline Galileo $r^{-2.97}$ Scaling & `2.82x` / `2.02x` Excess Ratios
- **Location**: `src/europa_plume/model_b_galileo_mag.py:256-258`, `scripts/run_grief_checks.py:29-47`, `GRIEF.md:9-11`, `STATUS.md:8`.
- **Defect**: `scan_alfven_templates()` searches only timestamps with `r_grid <= search_r_max` (`2.0 R_E`), falling back to a **single timestamp** (`argmin(r_grid)`, i.e. `t = 0.0 s`) whenever a flyby never enters `r <= 2.0 R_E`. Three of the five physical control flybys never reach `2.0 R_E`:
  - `E11_CTRL`: `ca_r = 2.313 R_E`, `n(r <= 2.0) = 0` -> evaluated at 1 point (`t = 0 s`, `Z = 2.83`, `dB = 2.88 nT`).
  - `E14_CTRL`: `ca_r = 2.057 R_E`, `n(r <= 2.0) = 0` -> evaluated at 1 point (`t = 0 s`, `Z = 5.19`, `dB = 3.12 nT`).
  - `E15_CTRL`: `ca_r = 2.615 R_E`, `n(r <= 2.0) = 0` -> evaluated at 1 point (`t = 0 s`, `Z = 3.16`, `dB = 2.99 nT`).
  - By contrast, `E04_CTRL` (`n = 77`), `E19_CTRL` (`n = 29`), `E12_TARGET` (`n = 83`), and `E26_TARGET` (`n = 45`) are maximized over multi-minute windows (`29–83` timestamps).
- **Exact Quantitative Receipt**: Comparing the single-point `t = 0` amplitudes of `E11/E14/E15` against the multi-minute maximized amplitudes of `E04/E19` artificially produces the "exact dipole-like scaling $\beta = -2.968$" (`results/grief_checks.json:3`) and the `2.82x` (E12) / `2.02x` (E26) ratios. When `E11`, `E14`, and `E15` are scanned over a comparable radial window around CA (`r <= max(2.0, ca_r + 0.5)`):
  - `E11_CTRL` jumps from `2.88 nT` (`Z = 2.83`) to **`9.64 nT`** (`Z = 6.48` at `t = -200 s`).
  - `E15_CTRL` jumps from `2.99 nT` (`Z = 3.16`) to **`23.35 nT`** (`Z = 7.48` at `t = +350 s`).
  - `E14_CTRL` stays `3.11 nT` (`Z = 5.24` at `t = -20 s`).
  - The 5-control log-log power-law slope flips sign from **`-2.968` to `+0.424`** (predicted E12 `7.29 nT` -> `10.69x`; E26 `7.53 nT` -> `5.89x`).
- **Required Fix**: Evaluate all 7 flybys with a symmetric CA-centered time/radial window (e.g., `|t| <= 300 s` or `r <= max(2.0, ca_r + 0.5)`) OR explicitly fit the altitude scaling using a consistent metric (such as RMS or peak $|\Delta B|$ inside a fixed `|t| <= W` window around CA for every flyby, plus reporting the `max_b_rotation_deg` over the same window so `E11/E14/E15` do not artificially report `0.0 deg`). Add a permanent pytest regression test ensuring high-altitude flybys (`ca_r > 2.0`) are never silently collapsed to a 1-point scan.

---

## 3. MINOR Items (Should Fix / Disclose in Revision)

### MINOR-1: 10 s Boxcar Does NOT Suppress the 19.2 s Galileo Spin Ripple (Claim & Regression Test Mismatch)
- **Location**: `FREEZE.md:89`, `ASSUMPTIONS.md:36`, `src/europa_plume/model_b_galileo_mag.py:103-108`, `tests/test_models.py:75-86`.
- **Receipt**: A `10.0 s` boxcar filter has gain $\text{sinc}(10.0 / 19.2) = 0.610$ at Galileo's spin period (`19.2 s`, `0.0521 Hz`), and aliases `0.0521 Hz` across the `0.05 Hz` Nyquist frequency down to `0.0479 Hz` (`20.9 s`, right beside `tau = 24 s`). Feeding a `20 nT`, `19.2 s` sinusoid into `resample_and_smooth(dt_sec=10.0)` yields `max_amp = 17.11 nT` (`85.5%` passed at edge bins, `~61%` interior). `test_model_b_bug2_regression_boxcar_suppresses_spin_ripple` mentions `19.2s/5s` in its docstring but only tests `5.0 s` (an exact harmonic zero of a `10 s` boxcar, `0.00 nT` passed).
- **Mitigation & Fix**: E12 and E26 survive exact spin-period binning (`dt = 19.2 s`: `E12 Z_wh = 132.66, dB = 73.98 nT`; `E26 Z_wh = 178.31, dB = 37.87 nT`). Fix the claim/test to either use `dt = 19.2 s` or explicitly document that `dt = 10 s` suppresses high-frequency harmonics while Grief 2 (`tau >= 48 s / 96 s`) and `dt = 19.2 s` control for `19.2 s` spin leakage.

### MINOR-2: Unfulfilled `FREEZE.md` JPL Horizons Ephemeris Verification & Sparks 2017/2019 Catalog Completeness
- **Location**: `FREEZE.md:26,28`, `data/europa_uv_ir_epochs.json`.
- **Receipt**: `FREEZE.md:28` commits that *"Every epoch UTC midpoint will have its Europa orbital true anomaly $f$ independently computed via NASA JPL Horizons API (`COMMAND='502'`, `CENTER='500@599'`, orbital elements `TP`/`TA`)."* No Horizons verification script exists in `scripts/`, and `data/europa_uv_ir_epochs.json` contains only calendar dates (`YYYY-MM-DD`) with hand-transcribed `ta_deg` values. In addition, `FREEZE.md:26` cites Sparks et al. (2019, *ApJL* 871, L5) and 2016/2017 follow-ups, but `europa_uv_ir_epochs.json` includes only 2 epochs in 2016 and 0 in 2017/2019. Either run and commit the Horizons verification (with UTC midpoints) or explicitly disclose the omission and scope limitation in `GRIEF.md`.

### MINOR-3: Model C Combined Detection Probability Misses False Alarms on Active Sub-Threshold Epochs
- **Location**: `src/europa_plume/model_c_look_elsewhere.py:162`, `FREEZE.md:53`.
- **Receipt**: Line 162 computes `p_comb = p_active * p_det_given_active + (1 - p_active) * fa`. Under this formula, when `p_active = 1` and `p_det_given_active -> 0` (active plume below threshold), `p_comb -> 0` instead of `fa` (an undetected plume suppresses background false alarms). The exact independent union probability is `p_phys + (1 - p_phys) * fa` where `p_phys = p_active * p_det_given_active`.
- **Quantitative Impact**: Small (+5.5% to +16.7% BF shift): All UV/IR Gaussian LEE `657.50 -> 728.61`, All UV/IR Student-$t_5$ `19.84 -> 23.15`, HST-only Gaussian `40.57 -> 42.80`, HST-only Student-$t_5$ `3.87 -> 4.31`. Update the formula (or note as a minor approximation) and add a unit test checking `p_comb >= fa` when `p_det_given_active == 0`.

### MINOR-4: Pre-Unblinding Gate Shortfall & Surrogate Flank-Tiling Discontinuity
- **Location**: `results/controls_summary.json:4,13,40`, `src/europa_plume/model_b_galileo_mag.py:369-374`.
- **Receipt**: `results/controls_summary.json` exited with `"all_gates_passed": false` (`B_inj_loc_24s_ge_0.90 = 0.8834 < 0.90`); this was transparently disclosed in `GRIEF.md` Grief 5 and `STATUS.md` and does not compromise null FPR (`0.012 <= 0.015`) or strong recovery (`97.33%`). Separately, `analyze_galileo_flyby()` concatenates inbound+outbound flanks and tiles them (`np.vstack([flank_resid] * reps)[:n_full]`) before `rfft`, introducing step discontinuities into the surrogate PSD, and raw PDS files (`E04, E12, E14, E15, E26`) have 1 duplicate final row (`dt = 0`). Both are minor and worth cleaning up (windowing/detrending or AR(1) flank surrogates; deduplicating timestamps on parse).

---

## 4. Bottom Line

Fix **FATAL-1** (symmetric windowing across all 7 Galileo flybys so the altitude-confounding comparison is apples-to-apples, with a permanent pytest regression test), address **MINOR-1 through MINOR-4**, re-verify fresh-clone exact reproducibility, and resubmit for R2 audit.
