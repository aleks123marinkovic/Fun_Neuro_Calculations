"""
doppler_sim.py
==============

Signal-level simulation of the reflected ultrasound signal from a pulsatile
(contracting / expanding) blood vessel, plus color and power Doppler estimation.

The philosophy here is that nothing is "drawn": color and power Doppler maps are
*estimated* from a simulated in-phase/quadrature (IQ) slow-time datacube using the
same autocorrelation math a real scanner runs.

Pipeline
--------
1.  A cloud of point scatterers fills the imaging plane. Scatterers inside the
    vessel lumen are red blood cells that move with a parabolic flow profile.
    Scatterers in a thin shell are the vessel wall and move radially as the vessel
    distends and recoils. Everything else is stationary tissue.
2.  For a fixed cardiac phase we hold the velocity field constant across a short
    ensemble of N transmit pulses (the standard "slow-time" assumption) and let
    each scatterer advance by v * m / PRF for pulse m.
3.  For every pulse the complex reflectivity, a_k * exp(j * 2 * k0 * z_k), is
    splatted onto a grid and convolved with a Gaussian point spread function.
    Stacking the pulses gives an IQ datacube of shape (N, Nz, Nx).
4.  A polynomial-regression wall filter suppresses clutter from stationary tissue
    and the slowly moving wall.
5.  Lag-0 and lag-1 autocorrelation (the Kasai estimator) give power Doppler
    (integrated backscatter power) and color Doppler (mean axial velocity).

Round-trip Doppler phase per pulse is 2 * k0 * v_z / PRF, so the recovered mean
frequency maps to velocity by v = c * PRF * angle(R1) / (4 * pi * f0 * cos(theta)),
i.e. the ordinary Doppler equation f_d = 2 * f0 * v * cos(theta) / c.

Author: built for an interactive teaching / research GUI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage

C_SOUND = 1540.0  # speed of sound in soft tissue, m/s


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class SimParams:
    # --- acoustics ---
    f0: float = 5.0e6          # transmit centre frequency, Hz
    prf: float = 5.0e3         # pulse repetition frequency, Hz
    n_ensemble: int = 16       # pulses per Doppler packet (slow-time length)

    # --- imaging grid (metres) ---
    fov_x: float = 0.030       # lateral field of view
    fov_z: float = 0.030       # axial field of view (depth)
    depth0: float = 0.005      # depth of the top of the image
    nx: int = 121
    nz: int = 121

    # --- point spread function (metres, 1 sigma) ---
    psf_sigma_x: float = 0.55e-3
    psf_sigma_z: float = 0.30e-3

    # --- vessel geometry ---
    doppler_angle_deg: float = 60.0   # angle between beam and flow
    vessel_radius: float = 3.2e-3     # mean lumen radius R0
    wall_motion: float = 0.6e-3       # peak wall excursion dR (expansion amplitude)
    wall_thickness: float = 0.7e-3    # wall shell thickness
    # vessel centre is placed at the middle of the field of view by default

    # --- haemodynamics ---
    heart_rate: float = 72.0     # beats per minute
    peak_velocity: float = 0.55  # peak systolic velocity along the vessel, m/s
    diastolic_frac: float = 0.18 # diastolic velocity as a fraction of peak
    flow_sign: float = 1.0       # +1 flow away-from / toward transducer convention

    # --- scattering strengths (linear) ---
    n_scatterers: int = 9000
    amp_tissue: float = 1.0
    amp_blood: float = 0.06      # blood is a weak scatterer -> dark lumen in B-mode
    amp_wall: float = 3.0        # wall is a strong specular-ish reflector

    # --- processing ---
    wall_filter_order: int = 2   # polynomial-regression clutter filter order
    seed: int = 7

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    # convenience
    @property
    def k0(self) -> float:
        return 2.0 * np.pi * self.f0 / C_SOUND

    @property
    def cos_theta(self) -> float:
        return float(np.cos(np.deg2rad(self.doppler_angle_deg)))

    @property
    def flow_dir(self) -> np.ndarray:
        # unit vector of the vessel axis in (x, z). Axial component = cos(theta).
        th = np.deg2rad(self.doppler_angle_deg)
        return np.array([np.sin(th), np.cos(th)])

    @property
    def vessel_centre(self) -> np.ndarray:
        return np.array([0.0, self.depth0 + 0.5 * self.fov_z])

    @property
    def velocity_nyquist_axial(self) -> float:
        return C_SOUND * self.prf / (4.0 * self.f0)

    @property
    def velocity_nyquist_along(self) -> float:
        return self.velocity_nyquist_axial / max(self.cos_theta, 1e-3)


# ---------------------------------------------------------------------------
# Scatterer cloud (positions fixed; membership re-evaluated per cardiac phase)
# ---------------------------------------------------------------------------
@dataclass
class Scatterers:
    x: np.ndarray          # lateral position (m)
    z: np.ndarray          # axial position (m)
    r_perp: np.ndarray     # perpendicular distance from vessel centreline (m)
    n_hat: np.ndarray      # outward radial unit vector, shape (M, 2)
    amp0: np.ndarray       # baseline amplitude (tissue strength everywhere)


def build_scatterers(p: SimParams) -> Scatterers:
    rng = p._rng
    x = rng.uniform(-p.fov_x / 2, p.fov_x / 2, p.n_scatterers)
    z = rng.uniform(p.depth0, p.depth0 + p.fov_z, p.n_scatterers)

    c = p.vessel_centre
    a = p.flow_dir  # axis unit vector
    dx = x - c[0]
    dz = z - c[1]
    # component along the axis and the perpendicular (radial) offset
    along = dx * a[0] + dz * a[1]
    perp_vec = np.stack([dx - along * a[0], dz - along * a[1]], axis=1)
    r_perp = np.linalg.norm(perp_vec, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_hat = perp_vec / r_perp[:, None]
    n_hat[~np.isfinite(n_hat)] = 0.0

    # give tissue speckle some amplitude variation (Rayleigh-ish)
    amp0 = p.amp_tissue * rng.rayleigh(scale=1.0, size=p.n_scatterers)
    return Scatterers(x=x, z=z, r_perp=r_perp, n_hat=n_hat, amp0=amp0)


# ---------------------------------------------------------------------------
# Cardiac / vessel waveforms
# ---------------------------------------------------------------------------
def flow_waveform(phase: np.ndarray | float, p: SimParams):
    """Normalised arterial velocity vs cardiac phase in [0, 1).

    Sharp systolic upstroke, a small dicrotic bump, then a diastolic plateau.
    Returns a value in [diastolic_frac, 1].
    """
    ph = np.asarray(phase) % 1.0
    systole = np.exp(-((ph - 0.15) / 0.09) ** 2)             # main systolic peak
    dicrotic = 0.22 * np.exp(-((ph - 0.34) / 0.05) ** 2)     # dicrotic notch bump
    base = p.diastolic_frac
    shape = base + (1.0 - base) * (systole + dicrotic)
    return np.clip(shape, 0.0, None)


def radius_waveform(phase: np.ndarray | float, p: SimParams):
    """Vessel radius and wall (radial) velocity vs cardiac phase.

    Arterial distension lags the flow peak slightly because of compliance.
    Returns (R, dR/dt) with dR/dt in m/s.
    """
    ph = np.asarray(phase) % 1.0
    lag = 0.06
    disten = np.exp(-((((ph - 0.15 - lag) % 1.0 + 0.5) % 1.0 - 0.5) / 0.11) ** 2)
    R = p.vessel_radius + p.wall_motion * disten

    hr_hz = p.heart_rate / 60.0
    dph = 1e-3
    disten2 = np.exp(-((((ph + dph - 0.15 - lag) % 1.0 + 0.5) % 1.0 - 0.5) / 0.11) ** 2)
    dR_dphase = p.wall_motion * (disten2 - disten) / dph
    dR_dt = dR_dphase * hr_hz
    return R, dR_dt


# ---------------------------------------------------------------------------
# IQ datacube simulation
# ---------------------------------------------------------------------------
def simulate_iq(p: SimParams, sc: Scatterers, phase: float) -> np.ndarray:
    """Return the slow-time IQ datacube of shape (n_ensemble, nz, nx).

    Velocities are frozen at the given cardiac phase and scatterers advance
    linearly across the ensemble (quasi-stationary slow-time assumption).
    """
    R, dR_dt = radius_waveform(phase, p)
    R = float(R)
    dR_dt = float(dR_dt)
    v_peak = p.peak_velocity * float(flow_waveform(phase, p))

    a = p.flow_dir
    M = p.n_scatterers

    # classify scatterers at this phase
    in_lumen = sc.r_perp < R
    in_wall = (sc.r_perp >= R) & (sc.r_perp < R + p.wall_thickness)

    # per-scatterer velocity vector (vx, vz) in m/s
    vel = np.zeros((M, 2))
    # blood: parabolic (Poiseuille) profile along the vessel axis
    prof = np.zeros(M)
    prof[in_lumen] = 1.0 - (sc.r_perp[in_lumen] / R) ** 2
    v_blood = p.flow_sign * v_peak * prof
    vel[in_lumen, 0] = v_blood[in_lumen] * a[0]
    vel[in_lumen, 1] = v_blood[in_lumen] * a[1]
    # wall: radial motion (expansion / contraction) -> clutter source
    vel[in_wall, 0] = dR_dt * sc.n_hat[in_wall, 0]
    vel[in_wall, 1] = dR_dt * sc.n_hat[in_wall, 1]

    # per-scatterer amplitude at this phase
    amp = sc.amp0.copy()
    amp[in_lumen] = p.amp_blood * (0.5 + 0.5 * np.abs(np.random.default_rng(
        p.seed + 1).standard_normal(M)))[in_lumen] + p.amp_blood
    amp[in_wall] = p.amp_wall

    # grid setup
    xg = np.linspace(-p.fov_x / 2, p.fov_x / 2, p.nx)
    zg = np.linspace(p.depth0, p.depth0 + p.fov_z, p.nz)
    dx = xg[1] - xg[0]
    dz = zg[1] - zg[0]
    sig_x = p.psf_sigma_x / dx
    sig_z = p.psf_sigma_z / dz

    T = 1.0 / p.prf
    cube = np.empty((p.n_ensemble, p.nz, p.nx), dtype=np.complex64)

    for m in range(p.n_ensemble):
        xm = sc.x + vel[:, 0] * (m * T)
        zm = sc.z + vel[:, 1] * (m * T)
        # complex reflectivity carries round-trip phase 2*k0*z
        phase_term = amp * np.exp(1j * 2.0 * p.k0 * zm)

        ix = np.round((xm + p.fov_x / 2) / dx).astype(np.int64)
        iz = np.round((zm - p.depth0) / dz).astype(np.int64)
        good = (ix >= 0) & (ix < p.nx) & (iz >= 0) & (iz < p.nz)

        grid = np.zeros((p.nz, p.nx), dtype=np.complex64)
        np.add.at(grid, (iz[good], ix[good]), phase_term[good].astype(np.complex64))

        # Gaussian PSF via separable filtering of real and imaginary parts
        re = ndimage.gaussian_filter(grid.real, sigma=(sig_z, sig_x), mode="nearest")
        im = ndimage.gaussian_filter(grid.imag, sigma=(sig_z, sig_x), mode="nearest")
        cube[m] = re + 1j * im

    return cube


# ---------------------------------------------------------------------------
# Wall filter + Doppler estimators
# ---------------------------------------------------------------------------
def wall_filter(cube: np.ndarray, order: int) -> np.ndarray:
    """Polynomial-regression clutter filter along the slow-time axis (axis 0).

    Removes the projection of the ensemble onto the space of polynomials up to
    `order`, i.e. it high-passes the slow-time signal to suppress stationary
    tissue and the slowly moving wall. order 0 removes only the DC (mean).
    """
    n = cube.shape[0]
    if order < 0:
        return cube
    m = np.arange(n)
    # basis of monomials 1, m, m^2, ...
    B = np.vander(m, N=order + 1, increasing=True).astype(np.float64)
    # projection matrix P = B (B^T B)^-1 B^T
    P = B @ np.linalg.pinv(B)
    resid = np.eye(n) - P
    flat = cube.reshape(n, -1)
    filtered = (resid.astype(np.complex64) @ flat)
    return filtered.reshape(cube.shape)


def doppler_estimate(cube_f: np.ndarray, p: SimParams, spatial_smooth: float = 1.0):
    """Kasai lag-0 / lag-1 autocorrelation on a wall-filtered datacube.

    A small spatial average of the complex R0 / R1 fields (as real scanners do)
    reduces speckle variance in the estimates. `spatial_smooth` is the Gaussian
    sigma in pixels; set to 0 to disable.

    Returns dict with:
      power_db  : power Doppler (10 log10 of integrated backscatter power)
      velocity  : color Doppler mean velocity along the vessel (m/s, signed)
      variance  : normalised spectral variance (turbulence proxy) in [0, 1]
    """
    s = cube_f
    R0 = np.mean(np.abs(s) ** 2, axis=0)                       # power
    R1 = np.mean(np.conj(s[:-1]) * s[1:], axis=0)             # lag-1

    if spatial_smooth and spatial_smooth > 0:
        R0 = ndimage.gaussian_filter(R0, sigma=spatial_smooth, mode="nearest")
        R1 = (ndimage.gaussian_filter(R1.real, sigma=spatial_smooth, mode="nearest")
              + 1j * ndimage.gaussian_filter(R1.imag, sigma=spatial_smooth, mode="nearest"))

    eps = np.max(R0) * 1e-6 + 1e-20
    power_db = 10.0 * np.log10(R0 + eps)

    ang = np.angle(R1)                                        # rad per pulse
    v_axial = ang * C_SOUND * p.prf / (4.0 * np.pi * p.f0)    # m/s (axial)
    v_along = v_axial / max(p.cos_theta, 1e-3)               # angle corrected

    var = 1.0 - np.abs(R1) / (R0 + eps)
    var = np.clip(var, 0.0, 1.0)

    return {
        "power_db": power_db,
        "velocity": v_along,
        "variance": var,
        "R0": R0,
    }


def bmode(cube: np.ndarray, dr_db: float = 45.0) -> np.ndarray:
    """Simple log-compressed B-mode envelope from the first pulse."""
    env = np.abs(cube[0])
    env = env / (env.max() + 1e-20)
    img = 20.0 * np.log10(env + 1e-6)
    img = np.clip((img + dr_db) / dr_db, 0.0, 1.0)
    return img


# ---------------------------------------------------------------------------
# Convenience: run the whole chain for one cardiac phase
# ---------------------------------------------------------------------------
def run_frame(p: SimParams, sc: Scatterers, phase: float, spatial_smooth: float = 1.0):
    cube = simulate_iq(p, sc, phase)
    cube_f = wall_filter(cube, p.wall_filter_order)
    est = doppler_estimate(cube_f, p, spatial_smooth=spatial_smooth)
    est["bmode"] = bmode(cube)
    est["cube_f"] = cube_f
    R, dR_dt = radius_waveform(phase, p)
    est["radius"] = float(R)
    est["wall_velocity"] = float(dR_dt)
    est["v_peak_now"] = p.peak_velocity * float(flow_waveform(phase, p))
    return est


def extent_cm(p: SimParams):
    """imshow extent in centimetres: (xmin, xmax, zmax, zmin)."""
    return (-p.fov_x / 2 * 100, p.fov_x / 2 * 100,
            (p.depth0 + p.fov_z) * 100, p.depth0 * 100)
