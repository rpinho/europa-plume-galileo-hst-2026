# LAUNCH_FACTS.md — Verified Release Facts & Receipts

- **Repository**: `https://github.com/rpinho/europa-plume-galileo-hst-2026`
- **Zenodo DOI**: `https://doi.org/10.5281/zenodo.25159372` (Concept DOI: `https://doi.org/10.5281/zenodo.25159371`, Record: `https://zenodo.org/records/25159372`)
- **Author**: Ricardo Pinho (ORCID `0009-0006-2744-2599`)
- **Disclosure**: Directed by Ricardo Pinho; analysis and independent blind `CLEAN_ROOM` refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. Not externally peer-reviewed.
- **Referee Status**: Blind `CLEAN_ROOM` R2 **`VERDICT: ACCEPT`** (`REFEREE_R2.md`), 11/11 pytest regression tests passing, bit-for-bit `diff -u` match on `results/unblinded_summary.json` and `results/grief_checks.json`.

---

## Verified Quantitative Results

### Model A — Sampling-Conditioned Tidal-Phase & Repeatability (`results/unblinded_summary.json`)
- **All UV/IR (34 epochs, 6 detections)**:
  - Global duty cycle (Beta(1,1) posterior): `0.194` (95% CI `[0.084, 0.336]`)
  - Apocenter-locked Bayes factor: `BF_apo_0 = 0.638` (`BF_free_0 = 0.652`)
  - Campaign-stratified permutation p-value: `p = 0.191` (unstratified `p = 0.222`)
- **HST-only (17 epochs, 5 detections)**:
  - Duty cycle: `0.316` (95% CI `[0.133, 0.535]`)
  - `BF_apo_0 = 0.513`, stratified `p = 0.334`
- **Sensitivity (`results/grief_checks.json`, G3)**:
  - + Paganini M-band night: `BF_apo_0 = 0.697`, stratified `p = 0.176`
  - + Galileo E12 & E26 as detections: `BF_apo_0 = 1.124`, stratified `p = 0.192`

### Model B — Galileo MAG Dipole-Subtracted Red-Noise Matched Filter (`results/unblinded_summary.json`, `results/grief_checks.json`)
- **Symmetric closest-approach window**: `|t| <= 300 s`, `n_search_samples = 61` for all 7 flybys (`10.0 s` boxcar binning, Huber-IRLS ambient quadratic + induced dipole baseline, AR(1) whitening from outer flanks `r > 2.5 R_E`, $C^0$ mirror-tiled Fourier surrogates).
- **Target flybys**:
  - `E12` (`r_CA = 1.132 R_E`, 206 km): `Z_wh = 113.67`, `|Delta B| = 77.86 nT`, `max_b_rotation = 13.18 deg`, surrogate `p = 0.001`
  - `E26` (`r_CA = 1.223 R_E`, 348 km): `Z_wh = 157.60`, `|Delta B| = 44.38 nT`, `max_b_rotation = 7.13 deg`, surrogate `p = 0.001`
- **Physical control flybys**:
  - `E04` (`1.447 R_E`): `14.69 nT`, `Z_wh = 10.02`, `2.64 deg`
  - `E19` (`1.926 R_E`): `6.90 nT`, `Z_wh = 20.55`, `0.79 deg`
  - `E14` (`2.057 R_E`): `3.11 nT`, `Z_wh = 5.24`, `0.51 deg`
  - `E11` (`2.313 R_E`): `9.64 nT`, `Z_wh = 6.48`, `0.65 deg`
  - `E15` (`2.615 R_E`): `21.90 nT`, `Z_wh = 6.78`, `3.63 deg`
- **Altitude extrapolation (`G1`)**: Control power-law slope `beta = +0.342`; E12 exceeds control fit by `10.32x` (`77.86` vs `7.55 nT`), E26 by `5.73x` (`44.38` vs `7.75 nT`).
- **Spin-period saturation stress test (`G2`, exact `dt = 19.2 s` boxcar)**:
  - E12: `Z_wh = 132.66`, `|Delta B| = 73.98 nT` (`tau >= 96 s`: `Z_wh = 33.68`, `86.77 nT`)
  - E26: `Z_wh = 178.33`, `|Delta B| = 37.87 nT` (`tau >= 96 s`: `Z_wh = 72.63`, `31.80 nT`)

### Model C — Hierarchical Look-Elsewhere & Systematics Sensitivity (`results/unblinded_summary.json`, `results/grief_checks.json`)
- **All UV/IR (34 epochs, 6 detections)**:
  - Naive single-bin FA: `BF = 2.24e10`
  - Gaussian LEE (`p_global = 0.0544`): `BF = 728.61`
  - Heavy-tailed Student-$t_5$ LEE (`p_global = 0.1066`): `BF = 23.15` (`post_p_active = 0.301`)
- **HST-only (17 epochs, 5 detections)**:
  - Gaussian LEE: `BF = 42.80`
  - Heavy-tailed Student-$t_5$ LEE: `BF = 4.31`
- **Stress tests (`G4`, Student-$t_5$ LEE)**:
  - File-drawer `+15` unpublished negative UV epochs: `BF = 5.57` (`post_p_active = 0.243`; Gaussian `105.26`)
  - Excluding Sparks transits (Roth + Paganini only, 2/22): `BF = 5.25` (Gaussian `25.21`)

---

## Mandatory Caveats (Must Accompany Any Summary)

1. **Low-altitude ionosphere confounding (Model B)**: E12 (`1.132 R_E`) and E26 (`1.223 R_E`) are the two lowest-altitude Galileo Europa flybys; no control flyby samples `r < 1.44 R_E`. Nonlinear steepening of Europa's global sputtered $\text{O}_2$ ionosphere/Alfvén-wing draping below `1.3 R_E` cannot be ruled out without a 3D MHD simulation.
2. **UV/IR tail fragility (Model C)**: Heavy-tailed limb-brightening/aurora systematics plus either file-drawer bias or Sparks-transit exclusion reduce the UV/IR Bayes factor to anecdotal levels (`4.3–5.6`).
3. **Control gate & ephemeris disclosures (`GRIEF.md` Griefs 5–6)**: Pre-unblinding control sweep passed 12/13 gates (`B_inj_loc_le24s = 88.34%` vs 90%); UV/IR true anomalies were transcribed from published Tables 1–2 rather than re-queried via JPL Horizons, and Sparks et al. (2019) is outside the frozen 34-epoch catalog.
