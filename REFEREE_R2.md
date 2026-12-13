# REFEREE_R2.md — Independent CLEAN_ROOM R2 Sign-Off

**Target**: `europa-plume-galileo-hst-2026` (commit `afdcbd3`)  
**Audit Date (UTC)**: 2026-12-13  
**VERDICT: ACCEPT**

---

## 1. R2 Verification Receipts

- **Unit & regression suite (`pytest`)**: `11 passed in 2.07s` (`.venv/bin/pytest -v`), including 4 new permanent regression tests locking FATAL-1, MINOR-1, MINOR-3, and MINOR-4.
- **Independent exact reproducibility**: Re-running `scripts/run_unblinded.py` and `scripts/run_grief_checks.py` produced bit-for-bit identical JSON (`R2_UNBLINDED_MATCH=OK`, `R2_GRIEF_MATCH=OK`; `diff -u` exit code `0`) against committed `results/unblinded_summary.json` and `results/grief_checks.json`.

---

## 2. Resolution Audit of `REFEREE_R1.md` Items

| Item | Verification Receipt | Status |
|---|---|---|
| **FATAL-1** (Symmetric CA window & altitude scaling) | `model_b_galileo_mag.py:254-261,355-356` now scans symmetric `\|t\| <= 300 s` (`n_search_samples = 61` for all 7 flybys) and computes `max_b_rotation_deg` over the same window (`E11 = 0.65 deg`, `E14 = 0.51 deg`, `E15 = 3.63 deg`). `GRIEF.md` Grief 1 and `results/grief_checks.json` updated honestly (`control_powerlaw_slope_r = +0.342`; E12 `77.86 nT` / `10.32x`, E26 `44.38 nT` / `5.73x`, with explicit low-altitude $r < 1.44\,R_E$ MHD caveat). Locked by `test_model_b_fatal1_regression_symmetric_ca_window_for_high_altitude_flyby`. | **RESOLVED** |
| **MINOR-1** (19.2 s Galileo spin period) | `ASSUMPTIONS.md`, `FREEZE.md` v1.2, and `GRIEF.md` Grief 2 corrected to state `dt = 10 s` suppresses $\le 5\,\text{s}$ harmonics while passing $\sim 61\%$ of a `19.2 s` wave. Added exact spin-period boxcar verification (`dt = 19.2 s`) in `scripts/run_grief_checks.py`: E12 `Z_wh = 132.66` (`73.98 nT`), E26 `Z_wh = 178.33` (`37.87 nT`). Locked by `test_model_b_minor1_regression_exact_spin_period_boxcar_nulls_19_2s`. | **RESOLVED** |
| **MINOR-2** (JPL Horizons & Sparks 2019 disclosure) | `FREEZE.md` Section 7 and `GRIEF.md` Grief 6 transparently disclose that true anomalies in `data/europa_uv_ir_epochs.json` were transcribed directly from published Tables 1–2 rather than re-queried via JPL Horizons API, and that Sparks et al. (2019) / post-2016 follow-ups are outside the frozen 34-epoch catalog. | **RESOLVED** |
| **MINOR-3** (Model C exact union probability) | `model_c_look_elsewhere.py:161-164` updated to exact independent union `p_phys + (1 - p_phys) * fa` with Gauss-Legendre integration over `(0.0, 1.0)`. Updated BFs match independent verification (`728.61` Gaussian LEE, `23.15` Student-$t_5$ LEE, `4.31` HST-only Student-$t_5$, `5.57` file-drawer `+15`, `5.25` no-Sparks). Locked by `test_model_c_minor3_regression_subthreshold_active_plume_preserves_fa`. | **RESOLVED** |
| **MINOR-4** (PDS dedup, $C^0$ surrogates, control gate) | `parse_pds_ephio_tab()` deduplicates consecutive `dt = 0` trailing rows (locked by `test_model_b_minor4_regression_dedup_pds_timestamps`); surrogates demean and $C^0$ mirror-tile `[flank_resid, flank_resid[::-1]]` prior to `rfft`; `B_inj_loc_24s = 88.34%` disclosed in `GRIEF.md` Grief 5. | **RESOLVED** |

---

## 3. Final Sign-Off

All FATAL and MINOR items from `REFEREE_R1.md` are cleanly resolved, locked in permanent pytest regression tests (`11/11` passing), and verified bit-for-bit reproducible on commit `afdcbd3`. No remaining fatal or minor defects found.

**VERDICT: ACCEPT**
