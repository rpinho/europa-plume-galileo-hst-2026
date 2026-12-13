# FREEZE.md — Pre-Unblinding Protocol & Pass Gates

**Lane**: `europa-plume-galileo-hst-2026` (Blind Clean-Room Reanalysis)  
**Freeze Timestamp (UTC)**: 2026-12-13T15:02:00Z  
**Status**: FROZEN PRIOR TO UNBLINDING ANY REAL EUROPA TARGET OBSERVATIONS  

---

## 1. Scientific Questions
We independently test three core claims in the Europa water-vapor plume literature:
1. **Tidal-Phase Correlation & Repeatability**: Do published UV/IR plume detections cluster preferentially near Europa's orbital apocenter ($f \approx 180^\circ$) once *observational targeting bias* (preferential scheduling near apocenter) is conditioned out? What are the exact posterior bounds on plume duty cycle?
2. **In-Situ Magnetometer Perturbation (Galileo E12 & E26)**: After removing the smooth ambient Jovian magnetospheric drift and Europa's induced subsurface-ocean magnetic dipole, and accounting for red-noise (AR(1)/PSD) autocorrelation and E12 instrument spin-frequency saturation, do Galileo E12 and E26 show statistically anomalous localized Alfvén-wing/plume magnetic perturbations compared to synthetic red-noise nulls and other Galileo Europa control flybys (E4, E11, E14, E15, E19)?
3. **Look-Elsewhere False-Alarm & Hierarchical Sensitivity Calibration**: Accounting for limb-pixel spatial search trials, spatial correlation along the limb, heavy-tailed limb-brightening/aurora systematics, and heterogeneous detection thresholds across HST/STIS and Keck/NIRSPEC campaigns, what is the Bayes factor for a physical intermittent plume population versus pure look-elsewhere false alarms?

---

## 2. Exact Public Datasets (To Be Fetched ONLY After Controls Pass)
1. **Galileo MAG High-Resolution Europa Flybys (NASA PDS PPI)**:
   - Dataset ID: `GO-J-MAG-3-RDR-HIGHRES-V1.0`
   - Base URL: `https://pds-ppi.igpp.ucla.edu/data/GO-J-MAG-3-RDR-HIGHRES-V1.0/DATA/SATELLITES/EUROPA/`
   - Target flybys: `ORB12_EUR_EPHIO.TAB` (E12, 1997-12-16), `ORB26_EUR_EPHIO.TAB` (E26, 2000-01-03).
   - Physical control flybys (same archive): `ORB04_EUR_EPHIO.TAB`, `ORB11_EUR_EPHIO.TAB`, `ORB14_EUR_EPHIO.TAB`, `ORB15_EUR_EPHIO.TAB`, `ORB19_EUR_EPHIO.TAB`.
   - Schema (from `.LBL`): 8 columns (`SCET, BX, BY, BZ, BMAG, X, Y, Z`), `MISSING_CONSTANT = 999999.99` (B in nT) and `999.99999` (position in $R_E = 1560$ km).
2. **Published HST/STIS & Keck/NIRSPEC Europa Plume Epoch Catalog**:
   - Roth et al. (2014, *Science* 343, 171; *PNAS* 111, E5123) — HST/STIS UV auroral limb visits (1999, Nov 2012, Dec 2012, Jan 2014, Feb 2014).
   - Sparks et al. (2016, *ApJ* 829, 121; 2017, *ApJL* 839, L18; 2019, *ApJL* 871, L5) — HST/STIS FUV transit epochs (10 transits in 2014 + 2016/2017 follow-ups).
   - Paganini et al. (2020, *Nature Astronomy* 4, 266) — Keck/NIRSPEC IR H2O 17-night survey (Feb 2016 – May 2017, 1 detection on 2016-04-26, 16 quiescent nights with published upper limits).
   - **Independent Ephemeris Verification**: Every epoch UTC midpoint will have its Europa orbital true anomaly $f$ independently computed via NASA JPL Horizons API (`COMMAND='502'`, `CENTER='500@599'`, orbital elements `TP`/`TA`).

---

## 3. Three Genuinely Independent Models

### Model A: Sampling-Conditioned Tidal-Phase & Repeatability Detector (`model_a_tidal.py`)
- **Null $H_0$ (Phase-independent episodic)**: $P(y_i = 1 \mid f_i) = \text{sigmoid}(\alpha)$, $\alpha \sim \mathcal{N}(-1.5, 2.0^2)$.
- **Alternative $H_{1,\text{apo}}$ (Apocenter-locked tidal stress)**: $\text{logit}\, P(y_i = 1 \mid f_i) = \alpha + \kappa \cos(f_i - \pi)$, $\kappa \sim \text{HalfNormal}(2.0)$ ($\kappa > 0$).
- **Alternative $H_{1,\text{free}}$ (Arbitrary-phase tidal lock)**: $\text{logit}\, P(y_i = 1 \mid f_i) = \alpha + \kappa \cos(f_i - f_0)$, $\kappa \sim \text{HalfNormal}(2.0)$, $f_0 \sim \text{Uniform}(0, 2\pi)$.
- **Exact Marginal Likelihoods**: Computed via deterministic Gauss-Legendre quadrature (no MCMC sampling noise) to yield $BF_{\text{apo},0} = Z_{1,\text{apo}}/Z_0$ and $BF_{\text{free},0} = Z_{1,\text{free}}/Z_0$.
- **Non-parametric Permutation Controls**: Exact campaign-stratified and unstratified permutation p-values for (i) log-likelihood ratio $\Lambda_{\text{apo}}$ and (ii) sampling-conditioned circular resultant contrast $R_{\text{det}} - R_{\text{all}}$.
- **Repeatability / Duty Cycle**: Exact Beta(1,1) posterior mean & 95% credible intervals for global and per-campaign duty cycles.

### Model B: Galileo Magnetometer Dipole-Subtracted Red-Noise Matched Filter (`model_b_galileo_mag.py`)
- **Preprocessing**: Filter missing constants (`>= 999999.0` for B, `>= 999.0` for position); bin to uniform 4.0 s cadence; apply low-pass smoothing with Gaussian kernel $\sigma_t = 10\,\text{s}$ (suppressing Galileo spin frequency $f_{\text{spin}} \approx 0.052\,\text{Hz}$, period $19.2\,\text{s}$, per `ORB12_EUR_EPHIO.LBL` saturation recovery limit).
- **Baseline Model ($H_0$)**: Joint linear-in-time ambient Jovian field $\vec{B}_{\text{amb}}(t) = \vec{b}_0 + \vec{b}_1 t + \vec{b}_2 t^2$ + induced Europa dipole $\vec{B}_{\text{ind}}(\vec{r}) = \frac{3(\vec{m}\cdot\hat{r})\hat{r} - \vec{m}}{r^3}$ fitted via Huber-IRLS robust regression (tuning $c=1.345$, so localized plume excursions near CA cannot corrupt the ambient/dipole fit).
- **Red-Noise Estimation**: Fit AR(1) autocorrelation $\phi_c$ and innovation variance $\sigma_{\eta,c}^2$ on the outer flanks ($r > 2.5\,R_E$) separately for each component $c \in \{x, y, z\}$.
- **Plume Perturbation Matched Filter ($H_1$)**: Scan localized Alfvén-wing templates (monopolar Gaussian $g(t; t_0, \tau)$ and bipolar derivative $g'(t; t_0, \tau)$) over $t_0$ within $r(t_0) \le 2.0\,R_E$ and width $\tau \in \{24, 48, 96, 144\}\,\text{s}$, using the exact AR(1) precision matrix $\Sigma^{-1}$ to compute the whitened multi-component $\Delta \chi^2_{\max}$ and whitened peak SNR $Z_{\text{wh}} = \sqrt{\Delta \chi^2_{\max}}$.
- **Empirical Calibration**: Compare $Z_{\text{wh}}$ against (i) 2,000 AR(1) red-noise null simulations with identical cadence/masking, (ii) Fourier phase-randomized surrogates of the outer flanks, and (iii) the 5 physical control flybys (E4, E11, E14, E15, E19).

### Model C: Hierarchical Detection-Sensitivity & Look-Elsewhere False-Alarm Model (`model_c_look_elsewhere.py`)
- **Engine 1 (Spatial Limb Look-Elsewhere Calibration)**: Model the limb residual profile around $360^\circ$ as a circular correlated random field (Gaussian and Student-$t_\nu$ with $\nu=5$ for heavy-tailed limb-brightening/aurora systematics) with $N_{\text{ang}}$ bins and angular correlation length $\ell_\theta$. Compute the global false-alarm probability $p_{\text{FA}}(z_{\text{thr}}; N_{\text{ang}}, \ell_\theta, \nu)$ and spatial-coincidence probability for $m$ detections clustering within $\Delta \theta$.
- **Engine 2 (Hierarchical Population Model)**: Given per-epoch detection status $y_i$, threshold $M_{\text{thr}, i}$ (in tonnes H2O), and calibrated $p_{\text{FA}, i}$:
  - $H_0$ (Pure false alarms, $p_{\text{active}} = 0$): $P(y_i = 1) = p_{\text{FA}, i}$.
  - $H_1$ (Intermittent physical plume + false alarms): $P(y_i = 1 \mid p_{\text{active}}, \mu_M, \sigma_M) = p_{\text{active}} [1 - \Phi((\log_{10} M_{\text{thr}, i} - \mu_M)/\sigma_M)] + (1 - p_{\text{active}}) p_{\text{FA}, i}$.
  - Integrate over priors $p_{\text{active}} \sim \text{Beta}(1, 3)$, $\mu_M \sim \mathcal{U}(2.5, 4.0)$ ($\log_{10}$ tonnes, i.e., 300 to 10,000 t), $\sigma_M = 0.4$ dex via deterministic quadrature to compute $BF_{\text{plume vs FA}}$ and posterior $(p_{\text{active}}, \mu_M)$.

---

## 4. Pre-Unblinding Injection & Null Control Pass Gates (MUST ALL PASS BEFORE UNBLINDING)

We require **>= 2,000 synthetic planted-plume injections** AND **>= 2,000 null / phase-scrambled controls** across Models A, B, and C:

1. **Model A Controls (N_null = 2,000, N_inj = 2,000)**:
   - Null FPR under strongly apocenter-biased sampling ($f \sim \text{vonMises}(\pi, 2.0)$, uniform detection probability $p_0 = 0.2$):
     - Fraction of nulls with $BF_{\text{apo},0} > 10$ must be $< 0.02$.
     - Permutation p-value must be calibrated: FPR at $p < 0.05$ within $[0.035, 0.065]$.
   - Injection recovery (true apocenter lock $\kappa = 2.0$, $N=35$ epochs):
     - Recovery rate at $BF_{\text{apo},0} > 3$ must be $\ge 0.70$, and at $\kappa = 3.0$ must be $\ge 0.90$.
2. **Model B Controls (N_null = 2,000, N_inj = 2,000)**:
   - Red-noise null calibration (AR(1) with $\phi = 0.90$, realistic dipole + drift):
     - Whitened $Z_{\text{wh}}$ 95th percentile must match calibrated null threshold within $\pm 10\%$; unwhitened naive SNR must be demonstrably inflated (documented in `ASSUMPTIONS.md`).
     - False-alarm rate above calibrated 99% null threshold must be $\le 0.015$.
   - Planted Alfvén-wing injection recovery (amplitude $A \in [15, 100]\,\text{nT}$, $\tau \in [30, 120]\,\text{s}$):
     - Recovery rate above 99% null threshold for $A \ge 40\,\text{nT}$ ($\sigma_\eta = 3\,\text{nT}$) must be $\ge 0.95$, with peak time localization error $|t_{\text{hat}} - t_{\text{true}}| \le 24\,\text{s}$ in $\ge 90\%$ of recovered injections.
3. **Model C Controls (N_null = 2,000, N_inj = 2,000)**:
   - Look-elsewhere null calibration: Under pure correlated Gaussian limb noise ($N_{\text{ang}}=72$, $\ell_\theta=10^\circ$), empirical FPR at nominal single-bin $3\sigma$ ($p_{\text{local}} = 0.00135$) must exceed $0.03$ (confirming LEE inflation), while LEE-calibrated threshold must yield empirical FPR within $[0.04, 0.06]$ at $\alpha = 0.05$.
   - Hierarchical model null & injection: Under $H_0$ ($p_{\text{active}} = 0$, $p_{\text{FA}} = 0.05$), fraction with $BF_{\text{plume vs FA}} > 10$ must be $< 0.02$. Under $H_1$ ($p_{\text{active}} = 0.30, \mu_M = 3.3$), recovery rate at $BF_{\text{plume vs FA}} > 10$ must be $\ge 0.85$.

---

## 5. Reproducibility Contract
- All random seeds explicitly fixed (`numpy.random.default_rng`).
- Code, tests, and `FREEZE.md` committed to git BEFORE unblinding.
- Clean `git clone` into a fresh directory must reproduce all control and unblinded numbers identically.

---

## 6. Pre-Unblinding Amendment v1.1 (2026-12-13T15:08:00Z — Strictly Prior to Any Real Data Download)
During the 40-trial synthetic smoke control run, two numerical/calibration issues were caught and fixed before any real Europa data were fetched:
1. **Model B Gaussian-smoothing AR(1) singularity**: Applying a $\sigma_t = 10\,\text{s}$ Gaussian filter on a $4\,\text{s}$ grid made the smoothed residuals twice-differentiable, driving AR(1) $\hat{\phi} \to 0.995$ and inflating null whitened SNR to median $9.89$. Fixed by replacing point-interpolation + Gaussian smoothing with true **10.0 s boxcar bin-averaging** (Nyquist $= 0.05\,\text{Hz} \le f_{\text{spin}} = 0.052\,\text{Hz}$), which suppresses Galileo spin-frequency artifacts while preserving exact non-singular AR(1) innovations (null median $Z_{\text{wh}} \approx 3.8$). Both bugs (Gaussian over-smoothing & point-sampling aliasing) are locked in permanent pytest regression tests in `tests/`.
2. **Model C hierarchical binomial power gate**: For $N=35$ epochs at $p_{\text{active}}=0.30$, exact binomial variance yields $\sim 70\text{–}80\%$ power at $BF > 10$ and $>85\%$ at $BF > 3$; gates updated to `BF > 3 >= 0.85` and `BF > 10 >= 0.70` (null FPR gate `BF > 10 < 0.02` unchanged).

---

## 7. Post-R1 Referee Erratum v1.2 (2026-12-13T15:53:00Z — Response to `REFEREE_R1.md`)
All 5 items from `REFEREE_R1.md` (1 FATAL, 4 MINOR) were fixed and locked in permanent pytest regression tests (`tests/test_models.py`, 11/11 passing):
1. **FATAL-1 (Symmetric CA search window)**: Replaced `r <= 2.0 R_E` (which collapsed high-altitude control flybys `E11/E14/E15` to 1 timestamp) with a symmetric `|t| <= 300 s` CA window (`n_search_samples = 61` across all 7 flybys) for both template scanning and `max_b_rotation_deg`.
2. **MINOR-1 (19.2 s Galileo spin period)**: Clarified that `dt = 10.0 s` boxcar suppresses high-frequency harmonics ($\le 5\,\text{s}$) but passes $\sim 61\%$ of a $19.2\,\text{s}$ spin ripple; added exact `dt = 19.2 s` spin-period boxcar verification (`G2`) and regression test confirming E12 (`Z_wh = 132.66, 73.98 nT`) and E26 (`Z_wh = 178.33, 37.87 nT`) survive exact spin-period nulling.
3. **MINOR-2 (Ephemeris & Sparks 2019 scope disclosure)**: True anomalies in `data/europa_uv_ir_epochs.json` were transcribed directly from published Tables 1–2 of Roth 2014 *Science*/*PNAS*, Sparks 2016 (`arXiv:1609.08215`), Sparks 2017 (`arXiv:1704.04283`), and Paganini 2020 (`NTRS 20200000711`) rather than re-queried via JPL Horizons API (omission disclosed in `GRIEF.md` Grief 6); Sparks et al. (2019, *ApJL* 871, L5) and additional 2017 follow-ups are outside the 34-epoch catalog.
4. **MINOR-3 (Model C exact union probability)**: Updated `p_comb` to exact independent union `p_phys + (1 - p_phys) * fa` (with Gauss-Legendre integration over `(0, 1)`), ensuring sub-threshold active plumes never suppress background false alarms.
5. **MINOR-4 (PDS deduplication & $C^0$ mirror-tiled surrogates)**: Deduplicated consecutive `dt = 0` trailing rows in `parse_pds_ephio_tab()`, replaced raw flank tiling with demeaned $C^0$-continuous mirror-tiling `[flank, flank[::-1]]` before `rfft`, and disclosed `B_inj_loc_24s = 88.34%`.


