"""
=============================================================================
Synthetic SH-WFS Frame Generator
=============================================================================
Generates realistic Shack-Hartmann spot-field BMP frames using Kolmogorov
phase screens so you can test the pipeline WITHOUT a real optical bench.

Usage:
    python generate_test_data.py

Output:
    ./data/frames/frame_0000.bmp
    ./data/frames/frame_0001.bmp
    ...
    ./data/frames/frame_0099.bmp   (100 frames by default)

How it works:
  1. Generate a random Kolmogorov turbulence phase screen using the
     spectral (FFT) method (Lane et al. 1992).
  2. For each SH lenslet, compute the local tilt = average gradient of the
     phase screen over the sub-aperture.
  3. Place a Gaussian spot displaced by that tilt on the detector image.
  4. Add Gaussian read noise.
  5. Save as greyscale BMP.
=============================================================================
"""

import os
import numpy as np
from PIL import Image

# ── Match these to the GLOBAL PARAMETERS in shwfs_pipeline.py ────────────────
N_LENSLETS_X   = 10
N_LENSLETS_Y   = 10
LENSLET_SIZE   = 40        # pixels per sub-aperture (= LENSLET_SIZE_PX)
FRAME_COUNT    = 100       # number of synthetic frames to generate
OUTPUT_FOLDER  = "./data/frames"

# ── Turbulence parameters ─────────────────────────────────────────────────────
R0_PIXELS      = 15.0     # Fried parameter in units of pixels (controls strength)
TEMPORAL_DRIFT = 0.3      # fraction of screen to drift per frame (frozen turbulence)

# ── Spot parameters ───────────────────────────────────────────────────────────
SPOT_SIGMA     = 2.5      # Gaussian spot width (pixels)
SPOT_PEAK      = 200      # peak ADU value of spots
READ_NOISE_STD = 3.0      # RMS read noise in ADU
BACKGROUND     = 5        # background pedestal in ADU

# ── Misc ──────────────────────────────────────────────────────────────────────
SEED           = 42


def generate_kolmogorov_phase_screen(N, r0_px, rng):
    """
    Generate a 2D Kolmogorov phase screen of size N×N pixels using the
    sub-harmonic spectral method (Lane et al. 1992).

    The power spectral density of Kolmogorov turbulence is:
        PSD(f) ∝ f^(-11/3)

    We sample this in frequency space and take the inverse FFT.

    Parameters
    ----------
    N     : int   – screen size (pixels)
    r0_px : float – Fried parameter in pixels
    rng   : numpy RNG

    Returns
    -------
    phase : ndarray (N, N) – phase in radians
    """
    # Frequency grid centred at zero
    fx = np.fft.fftfreq(N)
    fy = np.fft.fftfreq(N)
    FX, FY = np.meshgrid(fx, fy)
    f = np.sqrt(FX**2 + FY**2)
    f[0, 0] = 1.0   # avoid division by zero at DC

    # Kolmogorov PSD (f in cycles/pixel)
    # The 0.0299 factor comes from the Fried parameter normalisation
    PSD = 0.0299 * (r0_px ** (-5/3)) * (f ** (-11/3))
    PSD[0, 0] = 0.0    # zero piston (DC component)

    # Random complex amplitudes
    noise = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    phase_spectrum = np.sqrt(PSD) * noise / N    # /N for IFFT normalisation

    phase = np.real(np.fft.ifft2(phase_spectrum)) * N**2  # radians
    return phase


def phase_to_spot_field(phase_screen, shift_x=0, shift_y=0):
    """
    Simulate a SH-WFS detector image from a phase screen.

    For each sub-aperture, the local wavefront tilt determines the
    spot displacement.  A Gaussian spot is painted at that position.

    Parameters
    ----------
    phase_screen : ndarray – 2D phase (larger than detector to allow drift)
    shift_x, shift_y : int – pixel offset for frozen turbulence evolution

    Returns
    -------
    detector : ndarray (H, W) – float intensity image
    """
    H = N_LENSLETS_Y * LENSLET_SIZE
    W = N_LENSLETS_X * LENSLET_SIZE
    detector = np.full((H, W), float(BACKGROUND))

    # Extract a sub-region from the phase screen (frozen turbulence drift)
    sh, sw = phase_screen.shape
    y0 = shift_y % (sh - H - 2)
    x0 = shift_x % (sw - W - 2)
    region = phase_screen[y0:y0 + H + 1, x0:x0 + W + 1]

    for j in range(N_LENSLETS_Y):
        for i in range(N_LENSLETS_X):
            # Sub-aperture region within the phase screen
            py = j * LENSLET_SIZE
            px = i * LENSLET_SIZE

            sub_phase = region[py:py + LENSLET_SIZE, px:px + LENSLET_SIZE]

            # Local tilt = average gradient → spot displacement in pixels
            gy, gx = np.gradient(sub_phase)
            dx = gx.mean() * LENSLET_SIZE / (2 * np.pi)   # px
            dy = gy.mean() * LENSLET_SIZE / (2 * np.pi)   # px

            # Reference spot centre
            cx_ref = px + LENSLET_SIZE / 2.0
            cy_ref = py + LENSLET_SIZE / 2.0

            # Displaced spot centre
            cx = cx_ref + dx
            cy = cy_ref + dy

            # Paint Gaussian spot
            yy = np.arange(py, py + LENSLET_SIZE)
            xx = np.arange(px, px + LENSLET_SIZE)
            XX, YY = np.meshgrid(xx, yy)
            spot = SPOT_PEAK * np.exp(-((XX - cx)**2 + (YY - cy)**2) /
                                       (2 * SPOT_SIGMA**2))
            detector[py:py + LENSLET_SIZE, px:px + LENSLET_SIZE] += spot

    return detector


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # Generate a large phase screen (3× detector size for drift headroom)
    screen_size = max(N_LENSLETS_X, N_LENSLETS_Y) * LENSLET_SIZE * 3
    print(f"Generating Kolmogorov phase screen ({screen_size}×{screen_size} px) …")
    phase_screen = generate_kolmogorov_phase_screen(screen_size, R0_PIXELS, rng)

    print(f"Generating {FRAME_COUNT} synthetic SH-WFS frames …")
    drift_px = int(TEMPORAL_DRIFT * LENSLET_SIZE)

    for t in range(FRAME_COUNT):
        # Frozen turbulence: translate the screen
        sx = t * drift_px
        sy = int(t * drift_px * 0.4)

        detector = phase_to_spot_field(phase_screen, sx, sy)

        # Add Gaussian read noise
        noise = rng.normal(0, READ_NOISE_STD, detector.shape)
        detector = np.clip(detector + noise, 0, 255).astype(np.uint8)

        fname = os.path.join(OUTPUT_FOLDER, f"frame_{t:04d}.bmp")
        Image.fromarray(detector, mode="L").save(fname)

    print(f"Done. {FRAME_COUNT} frames saved to: {os.path.abspath(OUTPUT_FOLDER)}")
    print("Now run:  python shwfs_pipeline.py")


if __name__ == "__main__":
    main()
