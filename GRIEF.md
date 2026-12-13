# GRIEF.md — Harsh Referee Critique & Quantitative Stress Tests (R2 Revised)

Every stress test below is computed deterministically by `scripts/run_grief_checks.py` (`results/grief_checks.json`) after resolving all 5 items from `REFEREE_R1.md`.

---

## Grief 1: Altitude Confounding in Galileo E12 & E26 Magnetometer Perturbations (Model B — MAJOR CAVEAT)
- **Attack**: E12 ($r_{\text{CA}} = 1.132\,R_E$, 206 km) and E26 ($r_{\text{CA}} = 1.223\,R_E$, 348 km) are the **two lowest-altitude** Galileo Europa flybys in the PDS archive (next closest is E04 at $1.447\,R_E$; E19, E14, E11, E15 are $1.93\text{–}2.62\,R_E$). Europa's global sputtered $\text{O}_2$ ionosphere and Alfvén-wing draping produce magnetic perturbations that grow steeply as $r \to 1\,R_E$ even with *zero* cryovolcanic plume.
- **Quantitative Test (`G1_altitude_confounding`, symmetric `|t| <= 300 s`, `n_search_samples = 61` for all 7 flybys)**:
  - Across the 5 physical control flybys (`E04: 14.69 nT`, `E19: 6.90 nT`, `E14: 3.11 nT`, `E11: 9.64 nT`, `E15: 21.90 nT`), the empirical log-log slope of peak $|\Delta B|$ vs $r_{\text{CA}}$ is **$\beta = +0.342$** (no monotonic radial trend among the outer controls, which are dominated by ambient magnetospheric wave activity such as E15's $21.90\,\text{nT}$ fluctuation at $2.62\,R_E$).
  - Extrapolating this 5-control fit to E12 ($1.132\,R_E$) gives **7.55 nT** vs observed **77.86 nT** (**10.32× excess**), and to E26 ($1.223\,R_E$) gives **7.75 nT** vs observed **44.38 nT** (**5.73× excess**).
- **Verdict**: **STRONG ANOMALY CONFIRMED, BUT LOW-ALTITUDE IONOSPHERE CAVEAT REMAINS.** Under symmetric CA windowing (fixing R1 FATAL-1), E12 ($77.86\,\text{nT}, Z_{\text{wh}} = 113.67$) and E26 ($44.38\,\text{nT}, Z_{\text{wh}} = 157.60$) clearly tower over every physical control flyby in both whitened SNR ($5.5\text{–}30\times$) and $|\Delta B|$ ($2\text{–}25\times$). However, because no control flyby samples $r < 1.44\,R_E$, an unmodeled nonlinear steepening of Europa's global ionosphere/Alfvén-wing draping below $1.3\,R_E$ cannot be ruled out without a 3D MHD simulation. E12/E26 magnetic anomalies are *strongly consistent with* localized mass-loading (plumes) but are not a stand-alone proof of cryovolcanism.

## Grief 2: E12 Magnetometer Saturation & 19.2 s Spin-Period Leakage (Model B)
- **Attack**: `ORB12_EUR_EPHIO.LBL` warns that E12 suffered magnetometer saturation and recovery only preserves frequencies below $f_{\text{spin}} \approx 0.052\,\text{Hz}$ (period $19.2\,\text{s}$). Moreover, a $10.0\,\text{s}$ boxcar has gain $\text{sinc}(10.0/19.2) = 0.610$ at $19.2\,\text{s}$ (passing $\sim 61\%$ of spin-period ripple).
- **Quantitative Test (`G2_e12_saturation_lowfreq_only`)**:
  - **Exact Galileo spin-period boxcar binning (`dt = 19.2 s`, zero gain at $f_{\text{spin}}$)**:
    - E12: $Z_{\text{wh}} = 132.66$, $|\Delta B| = 73.98\,\text{nT}$.
    - E26: $Z_{\text{wh}} = 178.33$, $|\Delta B| = 37.87\,\text{nT}$.
  - **Low-frequency template cuts ($\tau \ge 48\,\text{s}$ and $\tau \ge 96\,\text{s}$)**:
    - E12: $Z_{\text{wh}} = 70.07$ ($92.88\,\text{nT}$) at $\tau \ge 48\,\text{s}$; $Z_{\text{wh}} = 33.68$ ($86.77\,\text{nT}$) at $\tau \ge 96\,\text{s}$.
    - E26: $Z_{\text{wh}} = 72.63$ ($31.80\,\text{nT}$) at both $\tau \ge 48\,\text{s}$ and $\tau \ge 96\,\text{s}$.
- **Verdict**: **SURVIVES COMPLETELY.** Both E12 and E26 anomalies survive exact $19.2\,\text{s}$ spin-period nulling and $\tau \ge 96\,\text{s}$ low-frequency cuts.

## Grief 3: Model A Sensitivity to Adding Galileo Flybys & Paganini M-Band Night
- **Attack**: Excluding Galileo E12 (TA $\approx 196^\circ$) and E26 (TA $\approx 235^\circ$) or Paganini's 18th M-band night (2017-03-15, TA $= 34.5^\circ$) might hide a weak tidal-phase signal.
- **Quantitative Test (`G3_model_a_sensitivity`)**:
  - Adding Paganini M-band: $BF_{\text{apo},0} = 0.697$, campaign-stratified $p = 0.176$.
  - Adding Galileo E12 & E26 as detections: $BF_{\text{apo},0} = 1.124$, campaign-stratified $p = 0.192$.
- **Verdict**: **SURVIVES.** Across every dataset combination, there is **no statistical evidence** for orbital apocenter locking once observational targeting bias is conditioned out.

## Grief 4: Publication Bias (File-Drawer Effect) & Sparks Transit Controversy (Model C — MAJOR CAVEAT)
- **Attack**: (a) Unpublished negative HST/Keck/VLT/ALMA epochs (file-drawer bias) inflate apparent plume duty cycles and Bayes factors; (b) Independent reanalyses (e.g., Giono et al. 2020) argued Sparks et al. (2016/2017) FUV transit features are consistent with correlated noise / PSF artifacts.
- **Quantitative Test (`G4_file_drawer_and_no_sparks`, exact independent union probability)**:
  - Baseline All UV/IR: Gaussian LEE $BF = 728.6$, heavy-tailed Student-$t_5$ LEE $BF = 23.15$; HST-only heavy-tailed $BF = 4.31$.
  - Adding 15 unpublished UV non-detections ($2000\,\text{t}$ threshold): Gaussian LEE $BF = 105.3$, heavy-tailed Student-$t_5$ LEE **$BF = 5.57$** (`post_p_active = 0.243`).
  - Excluding Sparks' 12 transits (Roth + Paganini only, 2/22 epochs): Gaussian LEE $BF = 25.21$, heavy-tailed Student-$t_5$ LEE **$BF = 5.25$**.
- **Verdict**: **EXPOSES CRITICAL FRAGILITY.** The UV/IR case for Europa plumes is **highly sensitive to tail assumptions on limb-brightening/aurora systematics and file-drawer non-detections**, collapsing from $BF = 2.24 \times 10^{10}$ (naive) to **$BF \approx 4.3\text{–}5.6$** (anecdotal) under heavy-tailed Student-$t_5$ systematics + either file-drawer or Sparks exclusion.

## Grief 5: Pre-Unblinding Control Gate Shortfall & Surrogate Flank Tiling (MINOR-4 Disclosure)
- **Control Gate Disclosure**: In the 2,000-trial pre-unblinding control sweep (`results/controls_summary.json`), 12 of 13 gates passed; `B_inj_loc_le24s` scored **88.34%** against the frozen 90.0% gate (strong-injection recovery **97.33%** >= 95%, null FPR **0.012** <= 0.015). The 1.66% timing shortfall occurs when a monopolar template locks onto one lobe of a broad ($\tau \approx 120\,\text{s}$) bipolar injection offset by $\pm\tau$ from $t_0$.
- **Surrogate Construction**: Fourier phase-randomized surrogates now demean and $C^0$-mirror-tile the outer-flank residuals (`[flank, flank[::-1]]`) prior to `rfft`, eliminating periodic step discontinuities, and `parse_pds_ephio_tab()` deduplicates trailing `dt = 0` rows present in raw PDS files.

## Grief 6: Ephemeris Transcription & Catalog Scope Omission (MINOR-2 Disclosure)
- **Disclosure**: Although `FREEZE.md` Section 2 originally planned to re-query JPL Horizons API for every UTC midpoint, true anomalies in `data/europa_uv_ir_epochs.json` were instead transcribed directly from the published Tables 1–2 of Roth et al. (2014 *Science*/*PNAS*), Sparks et al. (2016 `arXiv:1609.08215`), Sparks et al. (2017 `arXiv:1704.04283`), and Paganini et al. (2020 `NTRS 20200000711`). Furthermore, Sparks et al. (2019, *ApJL* 871, L5) and post-2016 HST transit follow-ups are outside the frozen 34-epoch UV/IR catalog.
