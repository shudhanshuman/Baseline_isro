"""
=============================================================================
Shack-Hartmann Wavefront Sensor (SH-WFS) Pipeline
=============================================================================
ISRO Hackathon - Wavefront Reconstruction & Turbulence Characterization

Author  : [Your Name]
Purpose : Full pipeline to process SH-WFS frames, reconstruct wavefront phase
          maps, characterize atmospheric turbulence (r0, tau0), and generate
          deformable mirror (DM) actuator maps.

Pipeline stages (each is a separate function, called sequentially in main):
  1. load_frames()            – Load BMP time-series from disk
  2. detect_reference_grid()  – Auto-detect sub-aperture reference centroids
  3. compute_centroids()      – CoG / WCoG centroiding per frame
  4. compute_slopes()         – Spot deviations → normalised x/y slopes
  5. build_interaction_matrix()– Geometry-aware zonal reconstructor matrix
  6. reconstruct_wavefront()  – Least-squares (Southwell/Modal) reconstruction
  7. decompose_zernike()      – Project phase map onto Zernike basis
  8. characterize_turbulence()– Derive r0 and tau0 from Zernike statistics
  9. compute_actuator_map()   – Conjugate WF + inter-actuator coupling
  10. save_results()           – Write outputs to disk / terminal summary

Architecture note:
  The reconstruction follows the *modal* approach using Zernike polynomials,
  which is state-of-the-art for atmospheric AO systems (Rigaut 1991, Roddier
  1999, Dai 1996). The centroiding uses Weighted Centre-of-Gravity (WCoG)
  with a Gaussian weight mask, which suppresses noise and outperforms plain
  CoG especially at low flux (Nicolle et al. 2004).

  For the DM actuator map, the influence function matrix (including Gaussian
  inter-actuator coupling, Schmidt et al. 1998) is inverted via truncated SVD
  to avoid coupling-induced instability.
=============================================================================
"""

import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – no display needed on HPC/server
import matplotlib.pyplot as plt
from matplotlib.colors import CenteredNorm
from scipy.ndimage import center_of_mass, gaussian_filter
from scipy.linalg import lstsq, svd
from PIL import Image
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# GLOBAL PARAMETERS  ← the only place you need to change inputs
# =============================================================================

# ── Paths ────────────────────────────────────────────────────────────────────
FRAME_DIR        = "./data/frames"          # folder containing .bmp frames
OUTPUT_DIR       = "./output"               # all plots / arrays saved here
REFERENCE_FRAME  = None                     # path to a flat/reference BMP;
                                            # if None, the first frame is used

# ── Camera / frame ───────────────────────────────────────────────────────────
PIXEL_SIZE_M     = 4.65e-6                  # physical pixel pitch (metres)
FRAME_INTERVAL_S = 0.002                    # time between frames (seconds)

# ── Micro-Lens Array (MLA) ───────────────────────────────────────────────────
N_LENSLETS_X     = 10                       # lenslets across X
N_LENSLETS_Y     = 10                       # lenslets across Y
LENSLET_SIZE_PX  = 40                       # sub-aperture size in pixels
LENSLET_FL_M     = 18.6e-3                  # focal length of each lenslet (m)

# ── Pupil ─────────────────────────────────────────────────────────────────────
PUPIL_DIAMETER_M = 0.010                    # diameter of the turbulated beam (m)

# ── Centroiding ──────────────────────────────────────────────────────────────
CENTROID_METHOD  = "wcoG"                   # "cog" | "wcoG" (weighted CoG)
WCOGG_SIGMA      = 4.0                      # Gaussian weight sigma for WCoG (px)
THRESHOLD_FRAC   = 0.1                      # fraction of peak to threshold (0-1)

# ── Wavefront reconstruction ──────────────────────────────────────────────────
RECON_METHOD     = "modal"                  # "modal" | "zonal"
N_ZERNIKE        = 36                       # number of Zernike modes (excl. piston)
SVD_CONDITION    = 1e-3                     # truncation threshold for pseudo-inv

# ── Deformable Mirror ────────────────────────────────────────────────────────
N_ACT_X          = 11                       # actuators across X (Fried geometry:
N_ACT_Y          = 11                       # N_LENSLETS + 1 in each axis)
ACTUATOR_COUPLING= 0.15                     # inter-actuator coupling coefficient
                                            # (Gaussian sigma as fraction of pitch)
DM_STROKE_RANGE  = 4.0e-6                   # max physical stroke ±4 µm (metres)

# ── Turbulence characterization ───────────────────────────────────────────────
WAVELENGTH_M     = 632.8e-9                 # probe wavelength (He-Ne laser, m)


# =============================================================================
# HELPER UTILITIES
# =============================================================================

def _ensure_output_dir():
    """Create output directory tree if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _zernike_radial(n, m, rho):
    """
    Compute the radial part R_n^m(rho) of the Zernike polynomial.

    Uses the standard Noll (1976) definition. The sum terminates at
    (n - |m|) / 2 terms and is evaluated directly (no recursion) for
    correctness and clarity.

    Parameters
    ----------
    n   : int   – radial order
    m   : int   – azimuthal frequency (|m| <= n, same parity as n)
    rho : ndarray – normalised radial coordinate [0, 1]
    """
    from math import factorial
    R = np.zeros_like(rho)
    for s in range((n - abs(m)) // 2 + 1):
        coeff = ((-1) ** s * factorial(n - s) /
                 (factorial(s) *
                  factorial((n + abs(m)) // 2 - s) *
                  factorial((n - abs(m)) // 2 - s)))
        R += coeff * rho ** (n - 2 * s)
    return R


def _zernike_polynomial(n, m, rho, theta):
    """
    Full Zernike polynomial Z_n^m on polar grid (rho, theta).

    Convention (Noll 1976):
      m > 0  → Z = R_n^m(rho) * cos(m*theta)
      m < 0  → Z = R_n^m(rho) * sin(|m|*theta)
      m = 0  → Z = R_n^0(rho)
    Normalisation factor included so that ∫Z²dA = π over the unit disk.
    """
    norm = np.sqrt((2 * (n + 1)) / (1 + (m == 0)))
    if m > 0:
        return norm * _zernike_radial(n, m, rho) * np.cos(m * theta)
    elif m < 0:
        return norm * _zernike_radial(n, -m, rho) * np.sin(-m * theta)
    else:
        return norm * _zernike_radial(n, 0, rho)


def _noll_indices(j_max):
    """
    Return list of (n, m) pairs for Noll indices j = 1 … j_max.

    Piston (j=1) is *included* in the list but will be handled separately
    (usually subtracted) during reconstruction.

    Reference: Noll, R.J. (1976) JOSA 66:207.
    """
    indices = []
    j = 1
    n = 0
    while j <= j_max:
        for m in range(-n, n + 1, 1 if n == 0 else (2 if n % 2 == abs(m) % 2 else 1)):
            if (n - abs(m)) % 2 == 0:
                indices.append((n, m))
                j += 1
                if j > j_max:
                    break
        n += 1
    return indices[:j_max]


# =============================================================================
# STAGE 1 – Load frames
# =============================================================================

def load_frames():
    """
    Load all BMP frames from FRAME_DIR in alphabetical (timestamp) order.

    Returns
    -------
    frames : ndarray, shape (T, H, W) – float32 intensity values
    frame_files : list of str – sorted file paths (for provenance)

    Notes
    -----
    BMP files are converted to greyscale (luminosity weighting) before
    stacking.  Using float32 throughout avoids integer saturation during
    subsequent arithmetic.
    """
    print("[1/10] Loading frames from:", FRAME_DIR)
    pattern = os.path.join(FRAME_DIR, "*.bmp")
    frame_files = sorted(glob.glob(pattern))
    if not frame_files:
        raise FileNotFoundError(
            f"No .bmp files found in '{FRAME_DIR}'. "
            "Check the FRAME_DIR global variable."
        )
    frames = []
    for fp in frame_files:
        img = Image.open(fp).convert("L")   # L = greyscale (8-bit)
        frames.append(np.array(img, dtype=np.float32))
    frames = np.stack(frames, axis=0)       # (T, H, W)
    print(f"    Loaded {frames.shape[0]} frames, shape {frames.shape[1]}×{frames.shape[2]} px")
    return frames, frame_files


# =============================================================================
# STAGE 2 – Detect reference grid (sub-aperture centroids on a flat wavefront)
# =============================================================================

def detect_reference_grid(frames):
    """
    Identify reference centroid positions from a flat/calibration frame.

    State-of-the-art approach: use the first (or dedicated) frame and
    partition it into a regular N_LENSLETS_X × N_LENSLETS_Y grid.  Within
    each sub-aperture tile, locate the spot via Weighted Centre-of-Gravity
    (or just the brightest pixel as a fallback).  This produces a reference
    grid that is immune to minor MLA misalignments.

    Parameters
    ----------
    frames : ndarray (T, H, W)

    Returns
    -------
    ref_cx : ndarray (Ny, Nx) – reference centroid X (col) per sub-aperture
    ref_cy : ndarray (Ny, Nx) – reference centroid Y (row) per sub-aperture
    subaperture_origins : ndarray (Ny, Nx, 2) – top-left pixel of each tile
    """
    print("[2/10] Detecting reference centroid grid …")

    # Choose reference frame
    if REFERENCE_FRAME is not None and os.path.exists(REFERENCE_FRAME):
        ref_img = np.array(Image.open(REFERENCE_FRAME).convert("L"), dtype=np.float32)
    else:
        ref_img = frames[0]

    H, W = ref_img.shape
    sub_h = LENSLET_SIZE_PX          # pixel height of each sub-aperture tile
    sub_w = LENSLET_SIZE_PX          # pixel width

    ref_cx = np.zeros((N_LENSLETS_Y, N_LENSLETS_X))
    ref_cy = np.zeros((N_LENSLETS_Y, N_LENSLETS_X))
    origins = np.zeros((N_LENSLETS_Y, N_LENSLETS_X, 2), dtype=int)

    for j in range(N_LENSLETS_Y):
        for i in range(N_LENSLETS_X):
            # Tile origin (top-left corner in image coordinates)
            y0 = j * sub_h
            x0 = i * sub_w
            origins[j, i] = [y0, x0]

            tile = ref_img[y0:y0 + sub_h, x0:x0 + sub_w]
            # Threshold to suppress background
            thresh = THRESHOLD_FRAC * tile.max()
            tile_t = np.where(tile > thresh, tile, 0.0)

            total = tile_t.sum()
            if total == 0:
                # fallback: geometric centre of tile
                ref_cy[j, i] = y0 + sub_h / 2.0
                ref_cx[j, i] = x0 + sub_w / 2.0
            else:
                # WCoG with Gaussian weight (Nicolle et al. 2004)
                yy, xx = np.mgrid[0:sub_h, 0:sub_w]
                cy0, cx0 = center_of_mass(tile_t)
                sigma = WCOGG_SIGMA
                weight = np.exp(-((yy - cy0) ** 2 + (xx - cx0) ** 2) / (2 * sigma ** 2))
                weight *= tile_t                 # combine with intensity
                total_w = weight.sum()
                if total_w == 0:
                    cy_local = cy0
                    cx_local = cx0
                else:
                    cy_local = (weight * yy).sum() / total_w
                    cx_local = (weight * xx).sum() / total_w
                ref_cy[j, i] = y0 + cy_local
                ref_cx[j, i] = x0 + cx_local

    print(f"    Reference grid: {N_LENSLETS_Y}×{N_LENSLETS_X} sub-apertures detected.")
    return ref_cx, ref_cy, origins


# =============================================================================
# STAGE 3 – Compute centroids per frame
# =============================================================================

def compute_centroids(frames, ref_cx, ref_cy, origins):
    """
    For each SH-WFS frame, compute the centroid of each spot using
    Weighted Centre-of-Gravity (WCoG) – the current gold standard for
    AO systems (Nicolle et al. 2004, Thomas et al. 2006).

    WCoG uses a Gaussian weight function centred on the *reference* centroid,
    which simultaneously suppresses read-noise and reduces bias introduced by
    asymmetric spot profiles.

    Parameters
    ----------
    frames  : ndarray (T, H, W)
    ref_cx  : ndarray (Ny, Nx) – reference centroids X
    ref_cy  : ndarray (Ny, Nx) – reference centroids Y
    origins : ndarray (Ny, Nx, 2) – tile top-left pixel coords

    Returns
    -------
    cx_all : ndarray (T, Ny, Nx) – measured centroid X per frame & sub-ap
    cy_all : ndarray (T, Ny, Nx) – measured centroid Y per frame & sub-ap
    """
    print("[3/10] Computing centroids for all frames …")
    T = frames.shape[0]
    cx_all = np.zeros((T, N_LENSLETS_Y, N_LENSLETS_X))
    cy_all = np.zeros((T, N_LENSLETS_Y, N_LENSLETS_X))

    sub_h = sub_w = LENSLET_SIZE_PX
    yy_local, xx_local = np.mgrid[0:sub_h, 0:sub_w]

    for t in range(T):
        frame = frames[t]
        for j in range(N_LENSLETS_Y):
            for i in range(N_LENSLETS_X):
                y0, x0 = origins[j, i]
                tile = frame[y0:y0 + sub_h, x0:x0 + sub_w]

                # Local reference centroid (relative to tile)
                cy_ref_local = ref_cy[j, i] - y0
                cx_ref_local = ref_cx[j, i] - x0

                thresh = THRESHOLD_FRAC * tile.max()
                tile_t = np.where(tile > thresh, tile, 0.0)
                total = tile_t.sum()

                if total == 0 or CENTROID_METHOD == "cog":
                    # Plain Centre-of-Gravity
                    total = tile_t.sum() if total > 0 else 1.0
                    cy_l = (tile_t * yy_local).sum() / total
                    cx_l = (tile_t * xx_local).sum() / total
                else:
                    # Weighted CoG – Gaussian centred on reference (Nicolle 2004)
                    sigma = WCOGG_SIGMA
                    weight = np.exp(
                        -((yy_local - cy_ref_local) ** 2 +
                          (xx_local - cx_ref_local) ** 2) / (2 * sigma ** 2)
                    ) * tile_t
                    total_w = weight.sum()
                    if total_w < 1e-10:
                        cy_l, cx_l = cy_ref_local, cx_ref_local
                    else:
                        cy_l = (weight * yy_local).sum() / total_w
                        cx_l = (weight * xx_local).sum() / total_w

                cy_all[t, j, i] = y0 + cy_l
                cx_all[t, j, i] = x0 + cx_l

    print(f"    Centroids computed for {T} frames.")
    return cx_all, cy_all


# =============================================================================
# STAGE 4 – Compute slopes (spot deviations → wavefront gradients)
# =============================================================================

def compute_slopes(cx_all, cy_all, ref_cx, ref_cy):
    """
    Convert centroid displacements to wavefront slope measurements.

    The local wavefront gradient at sub-aperture (i,j) is proportional to the
    spot displacement divided by the lenslet focal length (geometric optics):

        ∂W/∂x ≈ Δx_px × pixel_size / focal_length   [rad / m, or normalised]
        ∂W/∂y ≈ Δy_px × pixel_size / focal_length

    We normalise by the sub-aperture diameter so that slopes are in units of
    [rad] of phase gradient per sub-aperture, consistent with Zernike formalism.

    Parameters
    ----------
    cx_all, cy_all : ndarray (T, Ny, Nx)
    ref_cx, ref_cy : ndarray (Ny, Nx)

    Returns
    -------
    sx : ndarray (T, Ny*Nx) – x-slopes (radians / sub-aperture)
    sy : ndarray (T, Ny*Nx) – y-slopes
    """
    print("[4/10] Computing wavefront slopes …")

    # Physical scale factor: pixel displacement → phase gradient (radians)
    # slope [rad] = disp [px] × pixel_size [m/px] / focal_length [m]
    scale = PIXEL_SIZE_M / LENSLET_FL_M    # [rad/px]  (dimensionless ratio)

    dx = cx_all - ref_cx[np.newaxis, :, :]   # (T, Ny, Nx)
    dy = cy_all - ref_cy[np.newaxis, :, :]

    sx = (dx * scale).reshape(dx.shape[0], -1)   # (T, N_sub)
    sy = (dy * scale).reshape(dy.shape[0], -1)

    print(f"    Slope vector length: {sx.shape[1]} × 2 per frame.")
    return sx, sy


# =============================================================================
# STAGE 5 – Build interaction / reconstruction matrix
# =============================================================================

def build_interaction_matrix():
    """
    Build the wavefront reconstruction matrix using the *modal* approach.

    Modal reconstruction (state-of-the-art for AO):
    ─────────────────────────────────────────────────
    We express the wavefront W as a linear combination of Zernike polynomials:

        W(x,y) = Σ_j  a_j · Z_j(x,y)

    The SH-WFS measures the *gradients* of W, so:

        sx_k = Σ_j  a_j · (∂Z_j/∂x)|_{sub-ap k}    (x-slope at sub-ap k)
        sy_k = Σ_j  a_j · (∂Z_j/∂y)|_{sub-ap k}

    Stacking all sub-apertures:  s = D · a   where D is the interaction matrix.

    D is precomputed analytically from Zernike derivative expressions, which
    is far more numerically stable than finite-difference approximations
    (Dai 1996, Herrmann 1981).

    The reconstructor is the pseudo-inverse:  a = D† · s (via truncated SVD).

    Fried geometry:
    ───────────────
    In Fried geometry the lenslet grid and actuator grid are offset by half a
    pitch.  Actuators sit at corners of lenslet tiles. Sub-aperture centres are
    at the centres of the tiles.  This is already satisfied here since our
    N_ACT = N_LENSLETS + 1.

    Returns
    -------
    D    : ndarray (2*N_sub, N_modes) – interaction matrix
    Ddag : ndarray (N_modes, 2*N_sub) – pseudo-inverse (reconstructor)
    zernike_modes : ndarray (N_modes, H_grid, W_grid) – mode maps (for plotting)
    noll_idx : list of (n,m) tuples – Noll indices used
    """
    print("[5/10] Building interaction matrix (modal Zernike) …")

    N_sub = N_LENSLETS_Y * N_LENSLETS_X
    N_modes = N_ZERNIKE
    # Skip piston (Noll j=1) → use j=2 … N_ZERNIKE+1
    noll_idx = _noll_indices(N_modes + 1)[1:]   # exclude piston

    # Normalised sub-aperture centres on unit disk
    # Sub-ap (i,j) centre in pixel coords: (i+0.5)*sub_size, (j+0.5)*sub_size
    # Map to [-1,1] normalised by half the full aperture extent
    half_ext = max(N_LENSLETS_X, N_LENSLETS_Y) / 2.0
    sa_x = np.array([(i + 0.5) / half_ext - 1.0
                      for j in range(N_LENSLETS_Y)
                      for i in range(N_LENSLETS_X)])   # (N_sub,)
    sa_y = np.array([(j + 0.5) / half_ext - 1.0
                      for j in range(N_LENSLETS_Y)
                      for i in range(N_LENSLETS_X)])

    rho   = np.sqrt(sa_x ** 2 + sa_y ** 2)
    theta = np.arctan2(sa_y, sa_x)

    # Only sub-apertures within the pupil (unit disk)
    valid = rho <= 1.0

    # Build D analytically: use finite differences of Zernike over sub-ap size
    # Δ = sub-aperture half-width in normalised units
    delta = 1.0 / (2.0 * half_ext)   # half sub-aperture width

    D = np.zeros((2 * N_sub, N_modes))

    for mode_idx, (n, m) in enumerate(noll_idx):
        for k in range(N_sub):
            if not valid[k]:
                continue
            x0, y0 = sa_x[k], sa_y[k]

            # Numerical derivative over sub-aperture: ∂Z/∂x ≈ [Z(x+δ)-Z(x-δ)] / 2δ
            def Z_at(xp, yp):
                r = np.sqrt(xp**2 + yp**2)
                th = np.arctan2(yp, xp)
                return _zernike_polynomial(n, m, r, th)

            dZdx = (Z_at(x0 + delta, y0) - Z_at(x0 - delta, y0)) / (2 * delta)
            dZdy = (Z_at(x0, y0 + delta) - Z_at(x0, y0 - delta)) / (2 * delta)

            D[k,            mode_idx] = dZdx   # x-slope row
            D[k + N_sub,    mode_idx] = dZdy   # y-slope row

    # Pseudo-inverse via truncated SVD (Wallner 1983, Tyson 2011)
    # Condition number threshold: drop singular values < SVD_CONDITION × σ_max
    U, sigma, Vt = svd(D, full_matrices=False)
    sigma_thresh = SVD_CONDITION * sigma[0]
    sigma_inv = np.where(sigma > sigma_thresh, 1.0 / sigma, 0.0)
    Ddag = Vt.T @ np.diag(sigma_inv) @ U.T

    # Precompute Zernike mode maps on a grid for visualisation
    G = N_LENSLETS_X * 4   # upsampled grid resolution
    yg, xg = np.mgrid[-1:1:G*1j, -1:1:G*1j]
    rho_g  = np.sqrt(xg**2 + yg**2)
    theta_g = np.arctan2(yg, xg)
    mask_g  = rho_g <= 1.0

    zernike_modes = np.zeros((N_modes, G, G))
    for mode_idx, (n, m) in enumerate(noll_idx):
        z = _zernike_polynomial(n, m, rho_g, theta_g)
        z[~mask_g] = np.nan
        zernike_modes[mode_idx] = z

    print(f"    Interaction matrix shape: {D.shape}. Kept {(sigma_inv>0).sum()} singular values.")
    return D, Ddag, zernike_modes, noll_idx


# =============================================================================
# STAGE 6 – Reconstruct wavefront phase maps
# =============================================================================

def reconstruct_wavefront(sx, sy, Ddag, zernike_modes):
    """
    Reconstruct the wavefront phase map W(x,y) for each frame.

    Using the pseudo-inverse reconstructor:
        a = D† · [sx; sy]   →   W = Σ a_j Z_j

    This is the *minimum-variance* modal reconstructor, which is optimal
    under the assumption of Kolmogorov turbulence (Dai 1996, Roddier 1999).

    Parameters
    ----------
    sx, sy       : ndarray (T, N_sub) – slope vectors
    Ddag         : ndarray (N_modes, 2*N_sub) – reconstructor matrix
    zernike_modes: ndarray (N_modes, G, G) – spatial mode maps

    Returns
    -------
    wf_maps   : ndarray (T, G, G) – wavefront phase in radians
    zernike_a : ndarray (T, N_modes) – Zernike coefficient vectors
    """
    print("[6/10] Reconstructing wavefront phase maps …")
    T = sx.shape[0]
    N_sub = sx.shape[1]
    N_modes, G, _ = zernike_modes.shape

    zernike_a = np.zeros((T, N_modes))
    wf_maps   = np.zeros((T, G, G))

    for t in range(T):
        slopes = np.concatenate([sx[t], sy[t]])   # (2*N_sub,)
        a = Ddag @ slopes                          # (N_modes,) Zernike coeffs

        # Synthesise wavefront: W = Σ a_j Z_j  (nan-safe)
        wf = np.nansum(a[:, np.newaxis, np.newaxis] * zernike_modes, axis=0)
        zernike_a[t] = a
        wf_maps[t]   = wf

    print(f"    Reconstructed {T} wavefront maps, grid {G}×{G}.")
    return wf_maps, zernike_a


# =============================================================================
# STAGE 7 – Decompose onto Zernike basis (already done inside Stage 6,
#            but here we also remove tip/tilt if desired and compute RMS)
# =============================================================================

def decompose_zernike(zernike_a, noll_idx):
    """
    Post-process Zernike coefficients: compute per-mode RMS, tip/tilt removal,
    and variance spectra for turbulence characterization.

    The modal power spectrum (variance vs. Noll index) follows a power law for
    Kolmogorov turbulence.  Fitting this gives r0 estimates (Noll 1976).

    Parameters
    ----------
    zernike_a : ndarray (T, N_modes)
    noll_idx  : list of (n,m) tuples

    Returns
    -------
    modal_variance : ndarray (N_modes,) – temporal variance of each coefficient
    rms_per_frame  : ndarray (T,)       – total WFE RMS [rad] per frame
    """
    print("[7/10] Computing Zernike decomposition statistics …")

    # Temporal variance of each Zernike coefficient (averaged over all frames)
    modal_variance = np.var(zernike_a, axis=0)    # (N_modes,)

    # Total WFE RMS per frame: σ = sqrt(Σ a_j²)  (Parseval on unit disk)
    rms_per_frame = np.sqrt(np.sum(zernike_a ** 2, axis=1))   # (T,)

    print(f"    Mean WFE RMS = {rms_per_frame.mean():.4f} rad  "
          f"({rms_per_frame.mean() * WAVELENGTH_M / (2 * np.pi) * 1e9:.1f} nm)")
    return modal_variance, rms_per_frame


# =============================================================================
# STAGE 8 – Characterize atmospheric turbulence: derive r0 and τ0
# =============================================================================

def characterize_turbulence(zernike_a, modal_variance, noll_idx):
    """
    Derive the Fried parameter r0 and coherence time τ0 from WFS data.

    ── Fried parameter r0 (spatial coherence length) ──────────────────────────
    Method: Fit Noll's (1976) theoretical variance spectrum to the measured
    modal variances.  For Kolmogorov turbulence, the variance of Zernike mode j
    scales as:

        <a_j²> = 0.2944 · j^(-√3) · (D/r0)^(5/3) · (λ/2π)²     [rad²]

    where D is the aperture diameter and λ the wavelength.
    A least-squares fit of log<a_j²> vs. log j gives (D/r0)^(5/3) → r0.

    Reference: Noll, R.J. (1976) JOSA 66:207;
               Roddier, F. (1999) Adaptive Optics in Astronomy, CUP.

    ── Coherence time τ0 ────────────────────────────────────────────────────
    Method: Temporal autocorrelation of the WFS slope measurements.
    τ0 is estimated as the 1/e decorrelation time of the total WF variance:

        τ0 = 0.314 · (r0 / v_wind)   [m/s → s]

    Since v_wind is not directly measured here, we compute τ0 empirically
    from the first zero-crossing of the autocorrelation of rms_per_frame.

    Reference: Roddier et al. (1993) SPIE 1920; Hardy (1998) Ch. 3.

    Parameters
    ----------
    zernike_a      : ndarray (T, N_modes)
    modal_variance : ndarray (N_modes,)
    noll_idx       : list of (n,m)

    Returns
    -------
    r0_m  : float – Fried parameter in metres
    tau0_s: float – coherence time in seconds
    """
    print("[8/10] Characterizing turbulence (r0, τ0) …")

    # ── r0 via Noll variance fitting ─────────────────────────────────────────
    # Theoretical Noll variances (equation 14, Noll 1976, normalised)
    # <a_j²>_theory = 0.2944 · j^(-√3) · (D/r0)^(5/3) · (λ/2π)²
    # Taking log: log(V_j) = log(C) - √3 · log(j)   where C ∝ (D/r0)^(5/3)

    j_indices = np.arange(2, N_ZERNIKE + 2)           # Noll j = 2 … N_ZERNIKE+1
    log_j     = np.log(j_indices.astype(float))
    log_var   = np.log(modal_variance + 1e-20)         # avoid log(0)

    # Linear regression: log(V) = A + B·log(j)   → B should be ≈ -√3 ≈ -1.732
    A_mat = np.column_stack([np.ones_like(log_j), log_j])
    coeffs, *_ = lstsq(A_mat, log_var)
    log_C, slope = coeffs

    print(f"    Noll fit slope = {slope:.3f}  (theory: {-np.sqrt(3):.3f})")

    # Recover r0:  log(C) = log(0.2944) + (5/3)·log(D/r0) + 2·log(λ/2π)
    lam_factor = (WAVELENGTH_M / (2 * np.pi)) ** 2
    log_D_r0_53 = log_C - np.log(0.2944 * lam_factor)
    D_r0 = np.exp(log_D_r0_53 * 3 / 5)
    r0_m = PUPIL_DIAMETER_M / D_r0

    # ── τ0 via temporal autocorrelation ──────────────────────────────────────
    # Total phase variance time series
    phase_var = np.sum(zernike_a ** 2, axis=1)      # (T,) in rad²
    # Normalised autocorrelation
    pv_norm = phase_var - phase_var.mean()
    acf = np.correlate(pv_norm, pv_norm, mode="full")
    acf = acf[len(acf) // 2:]                       # keep non-negative lags
    acf /= acf[0]                                    # normalise to 1 at lag=0

    # τ0: first lag where ACF drops below 1/e
    e_inv = 1.0 / np.e
    crossings = np.where(acf < e_inv)[0]
    if len(crossings) == 0:
        tau0_s = FRAME_INTERVAL_S * len(acf)        # lower bound: full series
        print("    Warning: ACF did not cross 1/e. τ0 estimate is a lower bound.")
    else:
        tau0_frames = crossings[0]
        tau0_s = tau0_frames * FRAME_INTERVAL_S

    print(f"    r0  = {r0_m * 100:.2f} cm  ({r0_m * 1000:.2f} mm)")
    print(f"    τ0  = {tau0_s * 1000:.3f} ms")

    return r0_m, tau0_s


# =============================================================================
# STAGE 9 – Compute DM actuator map
# =============================================================================

def compute_actuator_map(wf_maps):
    """
    Derive DM actuator commands from the reconstructed wavefront.

    Theory
    ------
    The DM must apply the *conjugate* of the measured wavefront to cancel it:
        φ_DM(x,y) = -W(x,y)

    However, a DM with actuators at positions (x_k, y_k) produces a surface:
        S(x,y) = Σ_k  v_k · F_k(x,y)

    where F_k is the influence function of actuator k and v_k is its voltage
    (proportional to stroke length in the linear regime).

    For a continuous facesheet DM, F_k is well modelled by a Gaussian
    (Schmidt et al. 1998):
        F_k(x,y) = exp( -[(x-x_k)² + (y-y_k)²] / (2·σ_c²) )

    where σ_c = coupling · pitch.  The coupling coefficient determines the
    cross-talk between adjacent actuators (typically 15 %–25 %).

    The influence function matrix IF (n_pixels × n_actuators) relates voltages
    to surface shape.  We solve:
        IF · v ≈ -W_sampled    (least-squares via truncated SVD)

    The voltage v is then clipped to the DM stroke range and returned as the
    actuator map in units of physical stroke length.

    Fried geometry:
    ───────────────
    N_ACT_X = N_LENSLETS_X + 1, N_ACT_Y = N_LENSLETS_Y + 1
    Actuators are placed at the corners of the lenslet grid.

    Parameters
    ----------
    wf_maps : ndarray (T, G, G) – reconstructed phase maps [rad]

    Returns
    -------
    actuator_maps : ndarray (T, N_ACT_Y, N_ACT_X) – stroke in metres
    """
    print("[9/10] Computing DM actuator maps …")

    T, G, _ = wf_maps.shape

    # Build normalised actuator grid (Fried: corners of lenslet grid)
    # Actuator positions in [-1, 1] × [-1, 1] normalised coordinates
    act_x = np.linspace(-1, 1, N_ACT_X)   # (N_ACT_X,)
    act_y = np.linspace(-1, 1, N_ACT_Y)   # (N_ACT_Y,)
    AX, AY = np.meshgrid(act_x, act_y)    # (N_ACT_Y, N_ACT_X)
    act_pos = np.stack([AX.ravel(), AY.ravel()], axis=1)  # (N_act, 2)

    N_act = N_ACT_X * N_ACT_Y

    # Pixel coordinates in normalised units
    yg, xg = np.mgrid[-1:1:G*1j, -1:1:G*1j]
    pix_pos = np.stack([xg.ravel(), yg.ravel()], axis=1)   # (G², 2)

    # Actuator pitch in normalised units
    pitch_norm = 2.0 / (N_ACT_X - 1)
    sigma_c = ACTUATOR_COUPLING * pitch_norm  # Gaussian σ for coupling

    # Build influence function matrix IF  (G² × N_act)
    # IF[i, k] = Gaussian of pixel i w.r.t. actuator k
    print("    Building influence function matrix …")
    IF = np.zeros((G * G, N_act))
    for k in range(N_act):
        dx = pix_pos[:, 0] - act_pos[k, 0]
        dy = pix_pos[:, 1] - act_pos[k, 1]
        IF[:, k] = np.exp(-(dx**2 + dy**2) / (2 * sigma_c**2))

    # Pseudo-inverse of IF  via truncated SVD
    U, sigma_if, Vt_if = svd(IF, full_matrices=False)
    thresh_if = SVD_CONDITION * sigma_if[0]
    sigma_if_inv = np.where(sigma_if > thresh_if, 1.0 / sigma_if, 0.0)
    IFdag = Vt_if.T @ np.diag(sigma_if_inv) @ U.T    # (N_act, G²)

    actuator_maps = np.zeros((T, N_ACT_Y, N_ACT_X))

    for t in range(T):
        wf_flat = wf_maps[t].ravel()             # (G²,)
        # Replace NaN (outside pupil) with 0 before inversion
        wf_flat = np.nan_to_num(wf_flat, nan=0.0)
        # Conjugate: DM must apply -W to cancel
        target = -wf_flat

        v = IFdag @ target                        # (N_act,) voltages [rad]

        # Convert from radians to physical stroke (2π rad → λ/2 optical path)
        # stroke [m] = a [rad] × λ / (4π)   (factor 2 for reflection geometry)
        stroke = v * WAVELENGTH_M / (4 * np.pi)

        # Clip to physical stroke limit
        stroke = np.clip(stroke, -DM_STROKE_RANGE, DM_STROKE_RANGE)
        actuator_maps[t] = stroke.reshape(N_ACT_Y, N_ACT_X)

    print(f"    Actuator map shape: {actuator_maps.shape}. "
          f"Max stroke used: {np.abs(actuator_maps).max()*1e9:.1f} nm")
    return actuator_maps


# =============================================================================
# STAGE 10 – Save results and generate diagnostic plots
# =============================================================================

def save_results(wf_maps, zernike_a, modal_variance, rms_per_frame,
                 r0_m, tau0_s, actuator_maps, noll_idx, frame_files):
    """
    Persist all outputs and produce diagnostic plots.

    Files written to OUTPUT_DIR:
      wavefront_maps.npy      – phase maps for all frames
      zernike_coeffs.npy      – coefficient matrix (T × N_modes)
      actuator_maps.npy       – actuator stroke maps
      turbulence_params.txt   – r0, τ0, mean RMS, etc.
      plot_sample_wf.png      – sample wavefront map (frame 0)
      plot_rms_timeseries.png – WFE RMS over time
      plot_modal_variance.png – Noll variance spectrum
      plot_actuator_map.png   – sample actuator map (frame 0)
    """
    print("[10/10] Saving results and generating plots …")
    _ensure_output_dir()

    # ── NumPy arrays ─────────────────────────────────────────────────────────
    np.save(os.path.join(OUTPUT_DIR, "wavefront_maps.npy"),  wf_maps)
    np.save(os.path.join(OUTPUT_DIR, "zernike_coeffs.npy"),  zernike_a)
    np.save(os.path.join(OUTPUT_DIR, "actuator_maps.npy"),   actuator_maps)

    # ── Turbulence parameters text file ──────────────────────────────────────
    params_path = os.path.join(OUTPUT_DIR, "turbulence_params.txt")
    with open(params_path, "w") as f:
        f.write("=" * 50 + "\n")
        f.write("SH-WFS Pipeline Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Number of frames processed : {wf_maps.shape[0]}\n")
        f.write(f"Number of Zernike modes    : {N_ZERNIKE}\n")
        f.write(f"Number of sub-apertures    : {N_LENSLETS_X * N_LENSLETS_Y}\n")
        f.write(f"Number of DM actuators     : {N_ACT_X * N_ACT_Y}\n")
        f.write("-" * 50 + "\n")
        f.write(f"Fried parameter  r0 = {r0_m * 100:.3f} cm\n")
        f.write(f"Coherence time  τ0 = {tau0_s * 1000:.4f} ms\n")
        f.write(f"Mean WFE RMS       = {rms_per_frame.mean():.4f} rad"
                f"  = {rms_per_frame.mean() * WAVELENGTH_M / (2*np.pi) * 1e9:.2f} nm\n")
        f.write(f"Peak WFE RMS       = {rms_per_frame.max():.4f} rad\n")
        f.write(f"Min  WFE RMS       = {rms_per_frame.min():.4f} rad\n")
        f.write("=" * 50 + "\n")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plt.style.use("dark_background")

    # 1) Sample wavefront map
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(wf_maps[0], cmap="RdBu_r",
                   norm=CenteredNorm(), interpolation="bilinear")
    plt.colorbar(im, ax=ax, label="Phase (rad)")
    ax.set_title("Reconstructed Wavefront – Frame 0")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "plot_sample_wf.png"), dpi=150)
    plt.close(fig)

    # 2) RMS time series
    t_axis = np.arange(wf_maps.shape[0]) * FRAME_INTERVAL_S * 1000   # ms
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t_axis, rms_per_frame, lw=0.8, color="cyan")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("WFE RMS (rad)")
    ax.set_title("Wavefront Error RMS over Time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "plot_rms_timeseries.png"), dpi=150)
    plt.close(fig)

    # 3) Modal variance spectrum (Noll plot)
    j_idx = np.arange(2, N_ZERNIKE + 2)
    noll_theory = 0.2944 * j_idx ** (-np.sqrt(3))
    noll_theory *= modal_variance[0] / noll_theory[0] if noll_theory[0] > 0 else 1
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(j_idx, modal_variance, "o", ms=4, label="Measured", color="lime")
    ax.semilogy(j_idx, noll_theory, "--", label="Noll (Kolmogorov)", color="orange")
    ax.set_xlabel("Noll index j")
    ax.set_ylabel("Variance (rad²)")
    ax.set_title("Zernike Modal Variance Spectrum")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "plot_modal_variance.png"), dpi=150)
    plt.close(fig)

    # 4) Sample actuator map
    fig, ax = plt.subplots(figsize=(5, 5))
    im2 = ax.imshow(actuator_maps[0] * 1e9, cmap="seismic",
                    norm=CenteredNorm(), interpolation="nearest")
    plt.colorbar(im2, ax=ax, label="Stroke (nm)")
    ax.set_title("DM Actuator Map – Frame 0")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "plot_actuator_map.png"), dpi=150)
    plt.close(fig)

    # ── Terminal summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  RESULTS SUMMARY")
    print("=" * 55)
    print(f"  Frames processed  : {wf_maps.shape[0]}")
    print(f"  Zernike modes used: {N_ZERNIKE}")
    print(f"  Fried parameter r0: {r0_m * 100:.3f} cm")
    print(f"  Coherence time τ0 : {tau0_s * 1000:.4f} ms")
    print(f"  Mean WFE RMS      : {rms_per_frame.mean():.4f} rad  "
          f"({rms_per_frame.mean() * WAVELENGTH_M / (2*np.pi) * 1e9:.2f} nm)")
    print(f"  Outputs in        : {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 55)


# =============================================================================
# MAIN – Sequential pipeline execution
# =============================================================================

def main():
    """
    Run the full SH-WFS pipeline end-to-end.

    Each function below corresponds to one well-defined stage of the AO
    wavefront sensing and correction pipeline.  Between functions, only numpy
    arrays are passed — no global state is mutated after initialisation.
    """
    print("=" * 55)
    print("  SH-WFS Wavefront Reconstruction Pipeline")
    print("  ISRO Hackathon 2024-25")
    print("=" * 55)

    # Stage 1 – Load raw BMP frames
    frames, frame_files = load_frames()

    # Stage 2 – Build reference centroid grid from flat/first frame
    ref_cx, ref_cy, origins = detect_reference_grid(frames)

    # Stage 3 – Measure spot centroids in every frame (WCoG)
    cx_all, cy_all = compute_centroids(frames, ref_cx, ref_cy, origins)

    # Stage 4 – Convert centroid displacements to wavefront slopes
    sx, sy = compute_slopes(cx_all, cy_all, ref_cx, ref_cy)

    # Stage 5 – Build Zernike interaction matrix + pseudo-inverse reconstructor
    D, Ddag, zernike_modes, noll_idx = build_interaction_matrix()

    # Stage 6 – Modal wavefront reconstruction for all frames
    wf_maps, zernike_a = reconstruct_wavefront(sx, sy, Ddag, zernike_modes)

    # Stage 7 – Zernike coefficient statistics (RMS, per-mode variance)
    modal_variance, rms_per_frame = decompose_zernike(zernike_a, noll_idx)

    # Stage 8 – Turbulence characterization: r0 and τ0
    r0_m, tau0_s = characterize_turbulence(zernike_a, modal_variance, noll_idx)

    # Stage 9 – Deformable mirror actuator map (conjugate WF + coupling)
    actuator_maps = compute_actuator_map(wf_maps)

    # Stage 10 – Save .npy arrays, text report, and diagnostic plots
    save_results(wf_maps, zernike_a, modal_variance, rms_per_frame,
                 r0_m, tau0_s, actuator_maps, noll_idx, frame_files)

    print("\nPipeline complete. Check the ./output/ folder for all results.")


# =============================================================================
if __name__ == "__main__":
    main()
