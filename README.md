# Europa Water-Vapor Plume Claims: Blind Multi-Model Reanalysis of Galileo MAG and HST/Keck Observations (2026)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25159372.svg)](https://doi.org/10.5281/zenodo.25159372)

A frozen, pre-registered, three-model reanalysis of the public evidence for water-vapor plumes on Jupiter's moon Europa, combining **7 raw NASA PDS Galileo magnetometer flybys** (`GO-J-MAG-3-RDR-HIGHRES-V1.0`: target flybys E12 & E26 plus physical control flybys E04, E11, E14, E15, E19) and **34 published HST/STIS and Keck/NIRSPEC UV/IR epochs** (Roth et al. 2014; Sparks et al. 2016, 2017; Paganini et al. 2020).

> **AI-Assistance & Peer-Review Disclosure**: Directed by Ricardo Pinho; analysis and independent blind `CLEAN_ROOM` refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. Not externally peer-reviewed.

---

## Key Findings

1. **No Orbital Tidal-Phase Lock (Model A — `model_a_tidal.py`)**
   - Once observational targeting bias (preferential scheduling near apocenter) is conditioned out across all 34 UV/IR epochs (6 detections), there is **no statistical evidence** for apocenter locking:
     - Apocenter-locked vs. phase-independent Bayes factor: **$BF_{\text{apo},0} = 0.638$** (arbitrary-phase $BF_{\text{free},0} = 0.652$).
     - Campaign-stratified permutation test: **$p = 0.191$** (unstratified $p = 0.222$).
     - HST-only subset (17 epochs, 5 detections): $BF_{\text{apo},0} = 0.513$, stratified $p = 0.334$.
     - Adding Galileo E12 & E26 as detections yields $BF_{\text{apo},0} = 1.124$, stratified $p = 0.192$.
     - Global Beta(1,1) posterior duty cycle: **$0.194$** (95% CI $[0.084, 0.336]$).

2. **Strong Localized Galileo E12 & E26 Magnetometer Anomalies — With Explicit Low-Altitude Ionosphere Caveat (Model B — `model_b_galileo_mag.py`)**
   - After Huber-IRLS subtraction of the ambient Jovian quadratic drift and Europa's induced magnetic dipole, 10 s boxcar binning, and exact AR(1) red-noise whitening over a symmetric closest-approach window ($|t| \le 300\,\text{s}$, `n_search_samples = 61` for all 7 flybys):
     - **E12** ($r_{\text{CA}} = 1.132\,R_E$, 206 km): whitened SNR **$Z_{\text{wh}} = 113.67$**, peak $|\Delta B| = 77.86\,\text{nT}$, field rotation $13.18^\circ$, mirror-tiled surrogate $p = 0.001$.
     - **E26** ($r_{\text{CA}} = 1.223\,R_E$, 348 km): whitened SNR **$Z_{\text{wh}} = 157.60$**, peak $|\Delta B| = 44.38\,\text{nT}$, field rotation $7.13^\circ$, mirror-tiled surrogate $p = 0.001$.
     - **Physical controls** (`E04, E11, E14, E15, E19`, $r_{\text{CA}} = 1.45\text{–}2.62\,R_E$): $|\Delta B| = 3.11\text{–}21.90\,\text{nT}$, $Z_{\text{wh}} = 5.24\text{–}20.55$. E12 and E26 exceed the 5-control log-log radial fit by **$10.32\times$** and **$5.73\times$**, respectively.
     - **Spin-period saturation stress test (`dt = 19.2 s` exact Galileo spin-period boxcar)**: E12 survives at $Z_{\text{wh}} = 132.66$ ($73.98\,\text{nT}$) and E26 at $Z_{\text{wh}} = 178.33$ ($37.87\,\text{nT}$); both also survive $\tau \ge 96\,\text{s}$ low-frequency cuts.
     - **Caveat (`GRIEF.md` Grief 1)**: Because E12 and E26 are the two lowest-altitude Galileo Europa flybys (no control flyby samples $r < 1.44\,R_E$), nonlinear steepening of Europa's global sputtered $\text{O}_2$ ionosphere / Alfvén-wing draping below $1.3\,R_E$ cannot be ruled out without a 3D MHD model.

3. **UV/IR Plume Evidence Is Fragile Under Heavy-Tailed Limb Systematics & File-Drawer Bias (Model C — `model_c_look_elsewhere.py`)**
   - Modelling the $360^\circ$ limb search as a correlated circular random field and integrating the hierarchical plume-vs-false-alarm model with exact independent union probability:
     - Naive single-bin false-alarm baseline (34 epochs): $BF_{\text{plume vs FA}} = 2.24 \times 10^{10}$.
     - Gaussian look-elsewhere calibration: **$BF = 728.6$**.
     - Heavy-tailed Student-$t_5$ limb-brightening/aurora systematics: **$BF = 23.15$** (all UV/IR) and **$BF = 4.31$** (HST-only).
     - Sensitivity tests under Student-$t_5$ systematics: adding 15 unpublished negative UV epochs drops the Bayes factor to **$BF = 5.57$**; excluding Sparks et al. (2016/2017) transits (Roth + Paganini only, 2/22) yields **$BF = 5.25$**.

---

## Verification & Pre-Unblinding Controls

- **Pre-unblinding protocol**: Frozen in [`FREEZE.md`](FREEZE.md) prior to downloading real Europa data, with pre-unblinding amendment v1.1 and post-R1 referee erratum v1.2.
- **Synthetic control sweep (`results/controls_summary.json`)**: 2,000 null trials and 2,000 planted-plume injections per model; 12 of 13 gates passed (`B_inj_loc_le24s = 88.34%` vs. 90% disclosed in [`GRIEF.md`](GRIEF.md); strong-injection recovery `97.33%`, all null FPR gates passed).
- **Independent blind `CLEAN_ROOM` refereeing**: Round 1 ([`REFEREE_R1.md`](REFEREE_R1.md)) identified 1 FATAL and 4 MINOR items; all 5 were fixed and locked in permanent pytest regression tests (`tests/test_models.py`, 11/11 passing); Round 2 ([`REFEREE_R2.md`](REFEREE_R2.md)) verified bit-for-bit reproducibility and returned **`VERDICT: ACCEPT`**.

---

## Quickstart & Bit-for-Bit Reproduction

All raw Galileo PDS `.TAB` files (6.2 MB) and the 34-epoch UV/IR catalog are bundled under `data/` so every result reproduces offline from a fresh clone:

```bash
git clone https://github.com/rpinho/europa-plume-galileo-hst-2026.git
cd europa-plume-galileo-hst-2026
python3 -m venv .venv
source .venv/bin/activate
pip install -e . pytest

# 1. Run all 11 unit & referee regression tests
pytest -v

# 2. Reproduce unblinded results & grief stress tests bit-for-bit
python scripts/run_unblinded.py
python scripts/run_grief_checks.py
git diff results/unblinded_summary.json results/grief_checks.json

# 3. (Optional) Re-run quantitative assumption checks & 2,000-trial synthetic controls
python scripts/verify_assumptions.py
python scripts/run_controls.py
```

---

## Repository Structure

| Path | Description |
|---|---|
| `FREEZE.md` | Pre-unblinding protocol, pass gates, v1.1 amendment, and v1.2 R1 erratum |
| `ASSUMPTIONS.md` | Quantitative checks of 8 modeling assumptions (`results/assumptions_proofs.json`) |
| `GRIEF.md` | Harsh referee critique & quantitative stress tests (`results/grief_checks.json`) |
| `REFEREE_R1.md`, `REFEREE_R2.md` | Independent blind `CLEAN_ROOM` referee reports (R2 `VERDICT: ACCEPT`) |
| `LAUNCH_FACTS.md` | Verified numbers, caveats, and release receipts |
| `src/europa_plume/` | Implementations of Models A, B, and C |
| `scripts/` | Reproducible runners for assumptions, 2,000-trial controls, unblinded analysis, and grief checks |
| `tests/test_models.py` | 11 unit and permanent referee-regression tests |
| `data/` | 7 raw NASA PDS Galileo MAG Europa flyby `.TAB` files and 34-epoch published UV/IR catalog |
| `results/` | Frozen JSON outputs (`unblinded_summary.json`, `grief_checks.json`, `controls_summary.json`, `assumptions_proofs.json`) |

---

## Data Credits & Attribution

- **Galileo Magnetometer (MAG)**: NASA Planetary Data System (PDS) Planetary Plasma Interactions (PPI) Node, dataset `GO-J-MAG-3-RDR-HIGHRES-V1.0` (Kivelson et al., UCLA IGPP).
- **UV/IR Europa Plume Epochs**: Transcribed from published tables in Roth et al. (2014, *Science* 343, 171; *PNAS* 111, E5123), Sparks et al. (2016, *ApJ* 829, 121; 2017, *ApJL* 839, L18), and Paganini et al. (2020, *Nature Astronomy* 4, 266). See [`GRIEF.md`](GRIEF.md) Grief 6 for scope and ephemeris transcription disclosure.

---

## Citation

If you use this reanalysis, code, or bundled data, please cite:

> Pinho, R. (2026). *Europa Water-Vapor Plume Claims: Blind Multi-Model Reanalysis of Galileo MAG and HST/Keck Observations* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25159372 (Concept DOI: https://doi.org/10.5281/zenodo.25159371; ORCID: `0009-0006-2744-2599`).

---

## License

- Documentation, analysis artifacts, and data tables: **CC-BY-4.0**.
- Source code (`src/`, `scripts/`, `tests/`): **MIT License** (see [`LICENSE`](LICENSE)).
