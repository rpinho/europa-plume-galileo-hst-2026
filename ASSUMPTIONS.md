# ASSUMPTIONS.md — Implicit Assumptions, Proofs & Concrete Counterexamples

Every numerical value below is reproduced deterministically by `scripts/verify_assumptions.py` (`results/assumptions_proofs.json`) and locked in permanent regression tests in `tests/test_models.py`.

---

## A1. Observational Targeting Bias (Model A — Naive Rayleigh vs Sampling-Conditioned Likelihood)
- **Implicit assumption in literature**: Applying a standard Rayleigh test to the orbital true anomalies of *detected* plumes assumes observation epochs were distributed uniformly across Europa's orbit ($f \sim \text{Uniform}[0, 360^\circ)$).
- **Status**: **COUNTEREXAMPLED (BROKEN IN REAL DATA)**. After Roth et al. (2014) reported a plume near apocenter, follow-up HST/STIS campaigns preferentially scheduled visits near apocenter ($f \approx 180^\circ$).
- **Numerical Counterexample (`verify_assumptions.py`, 300 trials)**: Under strongly apocenter-biased sampling ($f \sim \text{vonMises}(\pi, 2.0)$) with **zero** true tidal modulation ($\kappa = 0$, flat $p_0 = 0.20$):
  - Naive Rayleigh test FPR at $p < 0.05$: **71.67%** (catastrophic false-positive inflation).
  - Model A sampling-conditioned Bayes factor FPR at $BF_{\text{apo},0} > 10$: **0.00%**.
- **Mitigation**: Model A conditions the Bernoulli likelihood on the realized epoch phases $\{f_i\}_{i=1}^N$, factoring out observational targeting bias identically.

## A2. Campaign Confounding / Simpson's Paradox (Model A — Unstratified vs Campaign-Stratified Permutation)
- **Implicit assumption**: Pooling all UV/IR epochs into an unstratified permutation test assumes every campaign has the same baseline detection rate.
- **Status**: **COUNTEREXAMPLED**. If a targeted apocenter campaign (e.g. HST) has a higher detection rate (40%) than a blind uniform-phase survey (e.g. Keck, 5%), an unstratified permutation test mistakes the campaign-rate difference for tidal-phase modulation even when detection probability is completely flat within each campaign ($\kappa = 0$).
- **Numerical Counterexample (`verify_assumptions.py`, 200 trials)**:
  - Unstratified permutation FPR at $p < 0.05$: **43.00%**.
  - Campaign-stratified permutation FPR at $p < 0.05$: **2.50%** (strictly calibrated / conservative).
- **Mitigation**: Model A reports BOTH unstratified and campaign-stratified permutation p-values, treating the campaign-stratified p-value as the primary guard against Simpson's paradox.

## A3. Magnetometer Red-Noise Autocorrelation (Model B — Unwhitened vs AR(1) Whitened Matched Filter)
- **Implicit assumption**: Standard matched-filter SNR ($\sqrt{\sum (r \cdot h)^2 / (\sigma_r^2 \|h\|^2)}$) assumes temporally uncorrelated (white) magnetic residuals.
- **Status**: **COUNTEREXAMPLED**. Jovian magnetospheric fluctuations have strong temporal autocorrelation ($\phi \approx 0.85\text{–}0.95$ at 10 s cadence).
- **Numerical Counterexample (`verify_assumptions.py`, 100 null flybys, $\phi = 0.90$)**:
  - Unwhitened naive matched-filter null median SNR = **7.95**, 99th percentile = **11.59** (turns pure red noise into apparent $>10\sigma$ "plumes").
  - AR(1)-whitened matched-filter null median SNR = **4.09**, 99th percentile = **5.36**.
- **Mitigation**: Model B applies exact Cholesky AR(1) whitening estimated from outer flanks ($r > 2.5\,R_E$) AND calibrates p-values against Fourier phase-randomized surrogates that preserve the full empirical PSD.

## A4. Low-Pass Gaussian Over-Smoothing Breaks AR(1) Innovation Structure (Model B — Bug #1 Counterexample)
- **Implicit assumption**: Applying a $\sigma_t = 10\,\text{s}$ Gaussian low-pass filter on a $4\,\text{s}$ grid leaves residuals well-modeled by AR(1).
- **Status**: **COUNTEREXAMPLED (CAUGHT BY PRE-UNBLINDING CONTROLS)**. Gaussian smoothing makes the time series twice-differentiable, collapsing the lag-1 innovation $\sigma_\eta$ and driving $\hat{\phi} \to 0.995$, which severely misspecifies the AR(1) precision matrix.
- **Numerical Counterexample (`verify_assumptions.py`, 100 null flybys)**:
  - Buggy Gaussian-smoothed AR(1) null median $Z_{\text{wh}}$ = **9.16**, 99th percentile = **13.53**.
  - Fixed 10 s boxcar bin-averaging null median $Z_{\text{wh}}$ = **4.09**, 99th percentile = **5.36** (suppresses high-frequency harmonics $\le 5\,\text{s}$ by $>10\times$, while exact Galileo spin-period boxcar `dt = 19.2 s` nulls the $19.2\,\text{s}$ spin ripple to $< 0.5\,\text{nT}$ in interior bins — verified in `test_model_b_minor1_regression_exact_spin_period_boxcar_nulls_19_2s` and `GRIEF.md` Grief 2).

## A5. Galileo Induced-Dipole Subtraction Under Localized Plume Perturbations (Model B — OLS vs Huber-IRLS)
- **Implicit assumption**: Fitting Europa's induced subsurface-ocean dipole via ordinary least squares (OLS) across the flyby is unbiased in the presence of a localized plume anomaly near closest approach.
- **Status**: **COUNTEREXAMPLED**. Because the induced dipole scales as $r^{-3}$, OLS is heavily leveraged by closest-approach points ($r \approx 1.1\text{–}1.3\,R_E$) and absorbs part of a localized plume perturbation into the dipole vector $\vec{m}$.
- **Numerical Counterexample (`verify_assumptions.py`, 100 flybys with 100 nT plume at CA)**:
  - OLS median dipole error $\|\hat{\vec{m}} - \vec{m}_{\text{true}}\|$ = **59.72** $\text{nT}\,R_E^3$.
  - Huber-IRLS ($c = 1.345$) median dipole error = **24.86** $\text{nT}\,R_E^3$ (Huber beats OLS in **100.0%** of trials).

## A6. Look-Elsewhere Effect Over Limb Position Angles (Model C — Local vs Global Significance)
- **Implicit assumption**: Interpreting a $3\sigma$ limb absorption/emission excursion ($p_{\text{local}} = 0.00135$) as a $0.135\%$ false-alarm rate assumes the plume azimuth was pre-specified before viewing the image.
- **Status**: **PROVED / COUNTEREXAMPLED**. Searching $N_{\text{ang}} = 72$ correlated limb sectors ($\ell_\theta = 10^\circ$) around $360^\circ$ creates an effective trial factor $N_{\text{eff}} = 42.3$:
  - Single-bin $3\sigma$ ($p_{\text{local}} = 0.00135$) inflates to **5.71%** per-epoch false-alarm probability (95% critical threshold $z_{0.05} = 3.042$).
  - Across 10 independent transits, expecting $\ge 1$ nominal $3\sigma$ noise peak has probability $1 - (1 - 0.0571)^{10} = 44.4\%$.
  - Spatial coincidence of 2 random peaks within $20^\circ$ occurs with probability **11.18%**; 3 peaks within $20^\circ$ occurs with probability **0.91%**.

## A7. Heavy-Tailed UV Aurora & Limb-Brightening Background Fluctuations (Model C — Gaussian vs Student-$t_5$)
- **Implicit assumption**: Limb residual fluctuations around Jupiter's bright disk (transits) or Europa's UV aurora are strictly Gaussian.
- **Status**: **COUNTEREXAMPLED**. Unmodeled Jovian cloud-band gradients, limb-brightening PSF residuals, and variable magnetospheric electron precipitation produce heavier-than-Gaussian tails.
- **Numerical Counterexample (`verify_assumptions.py`, 30,000 MC trials)**: Under unit-variance correlated Student-$t_{\nu=5}$ limb noise:
  - At the Gaussian LEE-calibrated 5% threshold ($z = 3.042$), empirical FPR nearly doubles to **9.90%** per epoch (and **10.78%** at $z = 3.0$).
- **Mitigation**: Model C evaluates unblinded Bayes factors under BOTH Gaussian-calibrated and heavy-tailed Student-$t_5$-calibrated $p_{\text{FA}}$ regimes.

## A8. Detection-Threshold Inhomogeneity Across Campaigns (Model C — Pooled Rate vs Hierarchical Sensitivity)
- **Implicit assumption**: Averaging raw detection counts across HST/STIS and Keck/NIRSPEC directly measures Europa's physical plume duty cycle $p_{\text{active}}$.
- **Status**: **COUNTEREXAMPLED / PROVED**. When campaign thresholds differ ($2500\,\text{t}$ vs $800\,\text{t}$) relative to a plume mass distribution ($\mu_M = 3.1 \approx 1260\,\text{t}$, $\sigma_M = 0.4$ dex, $p_{\text{active}} = 0.40$):
  - Expected detection rate is **9.13%** at 2500 t threshold vs **27.55%** at 800 t threshold.
  - Naive pooled detection rate (**20.0%**) underestimates $p_{\text{active}}$ by $2\times$, whereas hierarchical Model C recovers `post_p_active = 0.333` (and `post_mu = 3.29`).
