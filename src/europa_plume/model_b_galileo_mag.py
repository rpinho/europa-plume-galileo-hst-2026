"""Model B: Galileo Magnetometer dipole-subtracted red-noise matched filter.

Separates Europa's induced subsurface-ocean magnetic dipole + smooth Jovian
magnetospheric drift from localized Alfvén-wing / plume perturbations, with
AR(1) red-noise whitening and Fourier phase-randomized surrogate calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class FlybyData:
    name: str
    t_sec: np.ndarray        # seconds relative to closest approach
    b_xyz: np.ndarray        # (N, 3) nT in EPHIO
    pos_xyz: np.ndarray      # (N, 3) in R_E (1560 km)
    r_re: np.ndarray         # (N,) radial distance in R_E
    ca_r_re: float           # closest approach distance in R_E
    ca_utc: str              # closest approach UTC timestamp


@dataclass(frozen=True)
class ModelBResult:
    name: str
    n_samples: int
    ca_r_re: float
    dipole_m_nt_re3: tuple[float, float, float]
    flank_rms_nt: tuple[float, float, float]
    flank_ar1_phi: tuple[float, float, float]
    flank_sigma_eta: tuple[float, float, float]
    peak_z_whitened: float
    peak_z_naive: float
    peak_t_sec: float
    peak_r_re: float
    peak_tau_sec: float
    peak_shape: str
    peak_delta_b_nt: float
    max_b_rotation_deg: float
    n_search_samples: int = 0
    surrogate_p_value: float | None = None
    surrogate_z99: float | None = None


def parse_pds_ephio_tab(path: str | Path, name: str | None = None) -> FlybyData:
    """Parse NASA PDS GO-J-MAG-3-RDR-HIGHRES-V1.0 ORB*_EUR_EPHIO.TAB file."""
    path = Path(path)
    if name is None:
        name = path.stem

    times_raw: list[str] = []
    t_epoch: list[float] = []
    b_list: list[list[float]] = []
    p_list: list[list[float]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            scet = parts[0]
            try:
                bx, by, bz, _bmag, x, y, z = (float(parts[i]) for i in range(1, 8))
            except ValueError:
                continue
            # PDS missing constants: 999999.99 for B, 999.99999 for position
            if any(abs(v) >= 999999.0 for v in (bx, by, bz)):
                continue
            if any(abs(v) >= 999.0 for v in (x, y, z)):
                continue
            dt_obj = datetime.fromisoformat(scet.replace("Z", ""))
            ts = dt_obj.timestamp()
            # Deduplicate identical consecutive timestamps (e.g., trailing dt=0 rows in PDS .TAB files)
            if t_epoch and ts == t_epoch[-1]:
                continue
            times_raw.append(scet)
            t_epoch.append(ts)
            b_list.append([bx, by, bz])
            p_list.append([x, y, z])

    if len(t_epoch) < 20:
        raise ValueError(f"Insufficient valid rows ({len(t_epoch)}) in {path}")

    t_arr = np.asarray(t_epoch, dtype=float)
    b_arr = np.asarray(b_list, dtype=float)
    p_arr = np.asarray(p_list, dtype=float)
    r_arr = np.linalg.norm(p_arr, axis=1)

    ca_idx = int(np.argmin(r_arr))
    t_sec = t_arr - t_arr[ca_idx]

    return FlybyData(
        name=name,
        t_sec=t_sec,
        b_xyz=b_arr,
        pos_xyz=p_arr,
        r_re=r_arr,
        ca_r_re=float(r_arr[ca_idx]),
        ca_utc=times_raw[ca_idx],
    )


def resample_and_smooth(
    flyby: FlybyData,
    dt_sec: float = 10.0,
    smooth_sigma_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Boxcar bin-average onto uniform dt_sec grid (suppresses spin-period artifacts without Gaussian AR(1) singularity)."""
    t_min = float(np.ceil(flyby.t_sec[0] / dt_sec) * dt_sec)
    t_max = float(np.floor(flyby.t_sec[-1] / dt_sec) * dt_sec)
    t_grid = np.arange(t_min, t_max + 0.5 * dt_sec, dt_sec)
    n_bins = len(t_grid)

    # True boxcar bin-averaging in [t_k - dt/2, t_k + dt/2)
    bin_idx = np.floor((flyby.t_sec - (t_min - 0.5 * dt_sec)) / dt_sec).astype(int)
    valid = (bin_idx >= 0) & (bin_idx < n_bins)
    counts = np.bincount(bin_idx[valid], minlength=n_bins)

    b_grid = np.empty((n_bins, 3), dtype=float)
    p_grid = np.empty((n_bins, 3), dtype=float)
    nonempty = counts > 0
    for c in range(3):
        b_sum = np.bincount(bin_idx[valid], weights=flyby.b_xyz[valid, c], minlength=n_bins)
        p_sum = np.bincount(bin_idx[valid], weights=flyby.pos_xyz[valid, c], minlength=n_bins)
        b_mean = np.where(nonempty, b_sum / np.maximum(counts, 1), np.nan)
        p_mean = np.where(nonempty, p_sum / np.maximum(counts, 1), np.nan)
        if not np.all(nonempty):
            b_mean = np.interp(t_grid, t_grid[nonempty], b_mean[nonempty])
            p_mean = np.interp(t_grid, t_grid[nonempty], p_mean[nonempty])
        b_grid[:, c] = b_mean
        p_grid[:, c] = p_mean

    r_grid = np.linalg.norm(p_grid, axis=1)

    if smooth_sigma_sec > 0.0:
        sigma_pts = smooth_sigma_sec / dt_sec
        b_grid = np.column_stack([gaussian_filter1d(b_grid[:, c], sigma=sigma_pts, mode="nearest") for c in range(3)])

    return t_grid, b_grid, p_grid, r_grid


def _build_dipole_design_matrix(t_grid: np.ndarray, p_grid: np.ndarray) -> np.ndarray:
    """Build (3N, 12) linear design matrix for quadratic ambient drift (9 params) + 3D induced dipole (3 params)."""
    n = len(t_grid)
    t_scale = max(float(np.max(np.abs(t_grid))), 1.0)
    tn = t_grid / t_scale
    tn2 = tn**2

    r2 = np.sum(p_grid**2, axis=1)
    r5 = np.maximum(r2, 1e-6) ** 2.5

    # Stack equations: [Bx(0..N-1), By(0..N-1), Bz(0..N-1)]
    design = np.zeros((3 * n, 12), dtype=float)
    for c in range(3):
        sl = slice(c * n, (c + 1) * n)
        # Ambient polynomial for component c: columns 3*c, 3*c+1, 3*c+2
        design[sl, 3 * c] = 1.0
        design[sl, 3 * c + 1] = tn
        design[sl, 3 * c + 2] = tn2
        # Dipole kernel D_{c, b}(r) = (3 r_c r_b - r^2 delta_{cb}) / r^5
        for b in range(3):
            delta = 1.0 if c == b else 0.0
            design[sl, 9 + b] = (3.0 * p_grid[:, c] * p_grid[:, b] - r2 * delta) / r5
    return design


def fit_ambient_and_dipole_huber(
    t_grid: np.ndarray,
    b_grid: np.ndarray,
    p_grid: np.ndarray,
    huber_c: float = 1.345,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Huber-IRLS robust joint fit of smooth Jovian drift + Europa induced dipole."""
    n = len(t_grid)
    X = _build_dipole_design_matrix(t_grid, p_grid)
    y = np.concatenate([b_grid[:, 0], b_grid[:, 1], b_grid[:, 2]])

    # Initial OLS fit
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(max_iter):
        resid = y - X @ beta
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = max(1.4826 * mad, 1e-3)
        u = np.abs(resid) / scale
        w = np.where(u <= huber_c, 1.0, huber_c / np.maximum(u, 1e-12))
        sw = np.sqrt(w)
        beta_new, _, _, _ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        if np.max(np.abs(beta_new - beta)) < 1e-6:
            beta = beta_new
            break
        beta = beta_new

    b_model_flat = X @ beta
    b_model = np.column_stack([b_model_flat[:n], b_model_flat[n : 2 * n], b_model_flat[2 * n :]])
    resid_xyz = b_grid - b_model
    dipole_m = beta[9:12]
    return b_model, resid_xyz, dipole_m


def estimate_flank_ar1(resid_xyz: np.ndarray, r_grid: np.ndarray, flank_r_min: float = 2.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate per-component AR(1) phi, innovation sigma_eta, and raw RMS on outer flanks (r > flank_r_min)."""
    mask = r_grid > flank_r_min
    if int(np.sum(mask)) < 30:
        # Fallback to outer 40% of radial distances if flyby window is short
        thresh = float(np.quantile(r_grid, 0.60))
        mask = r_grid >= thresh

    phis = np.zeros(3, dtype=float)
    sigma_etas = np.zeros(3, dtype=float)
    rms_raw = np.zeros(3, dtype=float)

    for c in range(3):
        # Use contiguous flank segments to avoid jumping across CA gap
        idx = np.where(mask)[0]
        # Find pairs (i, i+1) where both are in mask
        adj = idx[:-1][np.diff(idx) == 1]
        vals = resid_xyz[mask, c]
        rms_raw[c] = max(float(np.std(vals)), 1e-3)
        if len(adj) < 10:
            phis[c] = 0.0
            sigma_etas[c] = rms_raw[c]
            continue
        x0 = resid_xyz[adj, c]
        x1 = resid_xyz[adj + 1, c]
        denom = float(np.dot(x0, x0))
        phi = float(np.dot(x0, x1) / denom) if denom > 1e-12 else 0.0
        phi = float(np.clip(phi, 0.0, 0.995))
        innov = x1 - phi * x0
        sigma_eta = max(float(np.std(innov)), 1e-3)
        phis[c] = phi
        sigma_etas[c] = sigma_eta

    return phis, sigma_etas, rms_raw


def _whiten_ar1(x: np.ndarray, phi: float) -> np.ndarray:
    """Exact AR(1) Cholesky whitening transform."""
    out = np.empty_like(x)
    out[0] = np.sqrt(max(1.0 - phi**2, 1e-6)) * x[0]
    out[1:] = x[1:] - phi * x[:-1]
    return out


def scan_alfven_templates(
    t_grid: np.ndarray,
    resid_xyz: np.ndarray,
    r_grid: np.ndarray,
    phis: np.ndarray,
    sigma_etas: np.ndarray,
    rms_raw: np.ndarray,
    search_t_max: float = 300.0,
    taus_sec: tuple[float, ...] = (24.0, 48.0, 96.0, 144.0),
) -> dict[str, float | str | int]:
    """Scan monopolar Gaussian and bipolar derivative templates over a symmetric CA window |t| <= search_t_max."""
    search_idx = np.where(np.abs(t_grid) <= search_t_max)[0]
    if len(search_idx) == 0:
        search_idx = np.array([int(np.argmin(r_grid))])

    # Pre-whiten residuals once per component
    w_resid = np.column_stack([_whiten_ar1(resid_xyz[:, c], float(phis[c])) / float(sigma_etas[c]) for c in range(3)])

    best_chi2_wh = -1.0
    best_chi2_naive = -1.0
    best_meta: dict[str, float | str] = {
        "peak_t_sec": 0.0,
        "peak_r_re": float(np.min(r_grid)),
        "peak_tau_sec": taus_sec[0],
        "peak_shape": "monopolar",
        "peak_delta_b_nt": 0.0,
    }

    # Scan every grid point at dt=10 s (localization <= 10 s)
    scan_indices = search_idx

    for tau in taus_sec:
        for shape in ("monopolar", "bipolar"):
            for idx0 in scan_indices:
                t0 = t_grid[idx0]
                u = (t_grid - t0) / tau
                if shape == "monopolar":
                    h = np.exp(-0.5 * u**2)
                else:
                    h = -u * np.exp(-0.5 * u**2) * np.exp(0.5)  # peak amplitude = 1.0
                h_norm2 = float(np.dot(h, h))
                if h_norm2 < 1e-9:
                    continue

                chi2_wh = 0.0
                chi2_naive = 0.0
                amps = np.zeros(3, dtype=float)
                for c in range(3):
                    wh = _whiten_ar1(h, float(phis[c]))
                    wh_norm2 = float(np.dot(wh, wh))
                    if wh_norm2 > 1e-12:
                        proj_wh = float(np.dot(w_resid[:, c], wh))
                        chi2_wh += (proj_wh**2) / wh_norm2
                        amps[c] = (proj_wh * float(sigma_etas[c])) / wh_norm2
                    proj_raw = float(np.dot(resid_xyz[:, c], h))
                    chi2_naive += (proj_raw**2) / (h_norm2 * float(rms_raw[c]) ** 2)

                if chi2_wh > best_chi2_wh:
                    best_chi2_wh = chi2_wh
                    best_meta = {
                        "peak_t_sec": float(t0),
                        "peak_r_re": float(r_grid[idx0]),
                        "peak_tau_sec": float(tau),
                        "peak_shape": shape,
                        "peak_delta_b_nt": float(np.linalg.norm(amps)),
                    }
                if chi2_naive > best_chi2_naive:
                    best_chi2_naive = chi2_naive

    return {
        "peak_z_whitened": float(np.sqrt(max(best_chi2_wh, 0.0))),
        "peak_z_naive": float(np.sqrt(max(best_chi2_naive, 0.0))),
        "n_search_samples": int(len(scan_indices)),
        **best_meta,
    }


def fourier_phase_surrogate_3d(resid_xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate a 3-component Fourier phase-randomized surrogate preserving per-component PSD & cross-correlation."""
    n = resid_xyz.shape[0]
    fft_vals = np.fft.rfft(resid_xyz, axis=0)
    n_freq = fft_vals.shape[0]
    # Shared random phases across components preserve cross-component phase locking of ambient waves
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_freq)
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    rot = np.exp(1j * phases)[:, None]
    surr = np.fft.irfft(fft_vals * rot, n=n, axis=0)
    return surr


def analyze_galileo_flyby(
    flyby: FlybyData,
    dt_sec: float = 10.0,
    smooth_sigma_sec: float = 0.0,
    n_surrogates: int = 500,
    seed: int = 42,
) -> ModelBResult:
    """Run full Model B pipeline on a Galileo Europa flyby."""
    t_grid, b_grid, p_grid, r_grid = resample_and_smooth(flyby, dt_sec=dt_sec, smooth_sigma_sec=smooth_sigma_sec)
    b_model, resid_xyz, dipole_m = fit_ambient_and_dipole_huber(t_grid, b_grid, p_grid)
    phis, sigma_etas, rms_raw = estimate_flank_ar1(resid_xyz, r_grid)
    scan = scan_alfven_templates(t_grid, resid_xyz, r_grid, phis, sigma_etas, rms_raw)

    # Max B-field rotation angle relative to baseline model over the exact same symmetric |t| <= 300 s window
    inner = np.abs(t_grid) <= 300.0
    if np.any(inner):
        b_obs_in = b_grid[inner]
        b_mod_in = b_model[inner]
        dots = np.sum(b_obs_in * b_mod_in, axis=1)
        norms = np.linalg.norm(b_obs_in, axis=1) * np.linalg.norm(b_mod_in, axis=1)
        cos_ang = np.clip(dots / np.maximum(norms, 1e-9), -1.0, 1.0)
        max_rot = float(np.max(np.rad2deg(np.arccos(cos_ang))))
    else:
        max_rot = 0.0

    surr_p = None
    surr_z99 = None
    if n_surrogates > 0:
        rng = np.random.default_rng(seed)
        # Build surrogate background strictly from outer flanks; mirror-tile for C0 continuity (eliminates step jumps)
        flank_mask = r_grid > 2.5
        if int(np.sum(flank_mask)) < 64:
            flank_mask = r_grid >= float(np.quantile(r_grid, 0.5))
        flank_resid = resid_xyz[flank_mask]
        flank_resid = flank_resid - np.mean(flank_resid, axis=0, keepdims=True)
        mirror = np.vstack([flank_resid, flank_resid[::-1]])
        n_full = len(t_grid)
        reps = int(np.ceil(n_full / len(mirror)))
        tiled = np.vstack([mirror] * reps)[:n_full]

        surr_zs = np.empty(n_surrogates, dtype=float)
        for k in range(n_surrogates):
            s_res = fourier_phase_surrogate_3d(tiled, rng)
            # Re-estimate AR(1) on surrogate flanks identically to real data
            s_phi, s_eta, s_rms = estimate_flank_ar1(s_res, r_grid)
            s_scan = scan_alfven_templates(t_grid, s_res, r_grid, s_phi, s_eta, s_rms)
            surr_zs[k] = float(s_scan["peak_z_whitened"])
        surr_p = float((np.sum(surr_zs >= float(scan["peak_z_whitened"])) + 1.0) / (n_surrogates + 1.0))
        surr_z99 = float(np.quantile(surr_zs, 0.99))

    return ModelBResult(
        name=flyby.name,
        n_samples=len(t_grid),
        ca_r_re=float(np.min(r_grid)),
        dipole_m_nt_re3=(float(dipole_m[0]), float(dipole_m[1]), float(dipole_m[2])),
        flank_rms_nt=(float(rms_raw[0]), float(rms_raw[1]), float(rms_raw[2])),
        flank_ar1_phi=(float(phis[0]), float(phis[1]), float(phis[2])),
        flank_sigma_eta=(float(sigma_etas[0]), float(sigma_etas[1]), float(sigma_etas[2])),
        peak_z_whitened=float(scan["peak_z_whitened"]),
        peak_z_naive=float(scan["peak_z_naive"]),
        peak_t_sec=float(scan["peak_t_sec"]),
        peak_r_re=float(scan["peak_r_re"]),
        peak_tau_sec=float(scan["peak_tau_sec"]),
        peak_shape=str(scan["peak_shape"]),
        peak_delta_b_nt=float(scan["peak_delta_b_nt"]),
        max_b_rotation_deg=max_rot,
        n_search_samples=int(scan["n_search_samples"]),
        surrogate_p_value=surr_p,
        surrogate_z99=surr_z99,
    )


def simulate_synthetic_flyby(
    amp_nt: float = 0.0,
    tau_sec: float = 60.0,
    t0_sec: float = 15.0,
    shape: str = "bipolar",
    ar1_phi: float = 0.90,
    sigma_eta: float = 3.0,
    ca_r_re: float = 1.15,
    rng: np.random.Generator | None = None,
) -> FlybyData:
    """Generate realistic synthetic Galileo Europa flyby (ambient drift + induced dipole + AR(1) red noise + optional plume)."""
    if rng is None:
        rng = np.random.default_rng(0)

    # 45-min flyby at 4.0 s cadence, speed ~5.5 km/s (~0.0035 R_E/s)
    t_sec = np.arange(-1350.0, 1351.0, 4.0)
    n = len(t_sec)
    v_re_s = 0.0035
    x = v_re_s * t_sec
    y = np.full(n, ca_r_re * 0.8)
    z = np.full(n, -ca_r_re * 0.6)
    pos_xyz = np.column_stack([x, y, z])
    r_re = np.linalg.norm(pos_xyz, axis=1)

    # Smooth Jovian ambient field (~400 nT background with quadratic drift)
    tn = t_sec / 1350.0
    b_amb = np.column_stack([
        50.0 + 18.0 * tn - 6.0 * tn**2,
        -120.0 - 25.0 * tn + 8.0 * tn**2,
        -410.0 + 12.0 * tn + 5.0 * tn**2,
    ])

    # Induced Europa dipole (~100 nT at surface)
    m_true = np.array([20.0, 95.0, -35.0])
    r2 = np.sum(pos_xyz**2, axis=1)
    r5 = r2**2.5
    m_dot_r = pos_xyz @ m_true
    b_ind = (3.0 * m_dot_r[:, None] * pos_xyz - r2[:, None] * m_true[None, :]) / r5[:, None]

    # AR(1) red noise per component
    noise = np.zeros((n, 3), dtype=float)
    std0 = sigma_eta / np.sqrt(max(1.0 - ar1_phi**2, 1e-6))
    for c in range(3):
        noise[0, c] = rng.normal(0.0, std0)
        innov = rng.normal(0.0, sigma_eta, size=n - 1)
        for i in range(1, n):
            noise[i, c] = ar1_phi * noise[i - 1, c] + innov[i - 1]

    b_total = b_amb + b_ind + noise

    # Optional planted plume / Alfvén-wing perturbation
    if amp_nt > 0.0:
        u = (t_sec - t0_sec) / tau_sec
        if shape == "monopolar":
            h = np.exp(-0.5 * u**2)
        else:
            h = -u * np.exp(-0.5 * u**2) * np.exp(0.5)
        # Random 3D unit vector for perturbation direction
        vec = rng.normal(size=3)
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        b_total = b_total + amp_nt * h[:, None] * vec[None, :]

    return FlybyData(
        name=f"SYNTH_A{amp_nt:.1f}",
        t_sec=t_sec,
        b_xyz=b_total,
        pos_xyz=pos_xyz,
        r_re=r_re,
        ca_r_re=float(np.min(r_re)),
        ca_utc="2000-01-01T00:00:00.000",
    )
