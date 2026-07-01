# SH-WFS Pipeline – Setup & Testing Guide

## What you have

| File | Purpose |
|---|---|
| `shwfs_pipeline.py` | Full 10-stage AO pipeline (the main deliverable) |
| `generate_test_data.py` | Synthetic Kolmogorov frame generator for testing |

---

## 1. Install dependencies

```bash
pip install numpy scipy matplotlib pillow
```

That's it. No CUDA, no PyTorch, no heavy frameworks needed.

---

## 2. Generate synthetic test data

```bash
python generate_test_data.py
```

This creates **100 synthetic `.bmp` frames** in `./data/frames/`.  
Each frame is a realistic SH-WFS spot-field on a 400×400 pixel detector,  
with spots displaced according to a frozen Kolmogorov turbulence phase screen.

---

## 3. Run the pipeline

```bash
python shwfs_pipeline.py
```

Expected terminal output (one line per stage):

```
=======================================================
  SH-WFS Wavefront Reconstruction Pipeline
=======================================================
[1/10] Loading frames from: ./data/frames
    Loaded 100 frames, shape 400×400 px
[2/10] Detecting reference centroid grid …
    Reference grid: 10×10 sub-apertures detected.
[3/10] Computing centroids for all frames …
    Centroids computed for 100 frames.
[4/10] Computing wavefront slopes …
[5/10] Building interaction matrix (modal Zernike) …
[6/10] Reconstructing wavefront phase maps …
[7/10] Computing Zernike decomposition statistics …
    Mean WFE RMS = 0.xxxx rad
[8/10] Characterizing turbulence (r0, τ0) …
    r0  = x.xx cm
    τ0  = x.xxx ms
[9/10] Computing DM actuator maps …
[10/10] Saving results and generating plots …
=======================================================
  RESULTS SUMMARY
=======================================================
```

---

## 4. Check the outputs

Everything is saved to `./output/`:

```
output/
├── wavefront_maps.npy        # shape (100, 40, 40) – phase in radians
├── zernike_coeffs.npy        # shape (100, 36)     – Zernike coefficients
├── actuator_maps.npy         # shape (100, 11, 11) – DM stroke in metres
├── turbulence_params.txt     # r0, τ0, mean WFE RMS
├── plot_sample_wf.png        # wavefront phase map for frame 0
├── plot_rms_timeseries.png   # WFE RMS over time
├── plot_modal_variance.png   # Noll variance spectrum (measured vs. Kolmogorov)
└── plot_actuator_map.png     # DM actuator map for frame 0
```

To load and inspect arrays in Python:
```python
import numpy as np
wf = np.load("output/wavefront_maps.npy")
print(wf.shape)       # (100, 40, 40)
print(wf[0].mean())   # phase mean of first frame
```

---

## 5. How to adapt for real ISRO data

When you receive the actual `.bmp` dataset from the lab, change **only** the  
global parameters at the top of `shwfs_pipeline.py`:

```python
# ── Paths ──────────────────────────────────────────────
FRAME_DIR        = "/path/to/real/bmp/frames"
REFERENCE_FRAME  = "/path/to/flat_frame.bmp"   # or None

# ── Camera ─────────────────────────────────────────────
PIXEL_SIZE_M     = 4.65e-6         # from camera datasheet
FRAME_INTERVAL_S = 0.002           # seconds between frames

# ── MLA ────────────────────────────────────────────────
N_LENSLETS_X     = 10              # from MLA spec
N_LENSLETS_Y     = 10
LENSLET_SIZE_PX  = 40              # frame_width / N_LENSLETS_X
LENSLET_FL_M     = 18.6e-3         # from MLA spec

# ── Pupil ───────────────────────────────────────────────
PUPIL_DIAMETER_M = 0.010           # from optical setup

# ── DM ─────────────────────────────────────────────────
N_ACT_X          = 11              # N_LENSLETS_X + 1 (Fried geometry)
N_ACT_Y          = 11
ACTUATOR_COUPLING= 0.15            # from DM datasheet (typically 0.15–0.25)
DM_STROKE_RANGE  = 4.0e-6          # ±4 µm (check DM datasheet)
```

No other code changes are needed.

---

## 6. Pipeline architecture summary (for the hackathon report)

```
BMP frames
    │
    ▼
[Stage 1]  load_frames()              → ndarray (T, H, W)
    │
    ▼
[Stage 2]  detect_reference_grid()    → ref_cx, ref_cy  (Weighted CoG on flat frame)
    │
    ▼
[Stage 3]  compute_centroids()        → cx_all, cy_all  (WCoG per frame, per sub-ap)
    │
    ▼
[Stage 4]  compute_slopes()           → sx, sy          (displacement → gradient [rad])
    │
    ▼
[Stage 5]  build_interaction_matrix() → D, D†           (Zernike modal matrix + SVD inv)
    │
    ▼
[Stage 6]  reconstruct_wavefront()    → wf_maps, a_j    (W = Σ a_j Z_j)
    │
    ▼
[Stage 7]  decompose_zernike()        → variance, RMS   (modal statistics)
    │
    ▼
[Stage 8]  characterize_turbulence()  → r0, τ0          (Noll fit + ACF)
    │
    ▼
[Stage 9]  compute_actuator_map()     → v_k             (conjugate WF + IF inversion)
    │
    ▼
[Stage 10] save_results()             → .npy + .png + .txt
```

---

## 7. State-of-the-art methods used (references for your report)

| Stage | Method | Reference |
|---|---|---|
| Centroiding | Weighted Centre-of-Gravity (WCoG) with Gaussian mask | Nicolle et al. (2004), SPIE 5490 |
| Reconstruction | Modal (Zernike), pseudo-inverse via truncated SVD | Dai (1996) JOSA A 13:1218; Wallner (1983) |
| r0 estimation | Noll variance spectrum fitting | Noll (1976) JOSA 66:207 |
| τ0 estimation | Temporal ACF of wavefront variance | Roddier et al. (1993) SPIE 1920 |
| DM influence function | Gaussian coupling model | Schmidt et al. (1998) |
| Geometry | Fried geometry (actuators at lenslet corners) | Fried (1977) JOSA 67:370 |

---

## 8. Thinking about AI improvements (your actual hackathon angle)

Since the hackathon is AI/ML-focused, here's where each stage can be upgraded  
and how you might frame it:

| Stage | Current (classical) | AI upgrade |
|---|---|---|
| Centroiding | WCoG | CNN centroid predictor (Thomas et al. 2010) |
| Reconstruction | Modal SVD | Neural network reconstructor (e.g. Swanson et al. 2018) |
| r0/τ0 | Noll fitting + ACF | Bayesian neural estimator on Zernike sequence |
| DM map | Pseudo-inverse | Reinforcement learning controller (Nousiainen et al. 2021) |
| End-to-end | Stage by stage | Single deep network: spots → actuator commands (Landman et al. 2020) |

The current code gives you the **baseline** performance to beat.  
Since you've built NanoGPT and trained scaling experiments, the neural  
reconstructor (stage 6 → small MLP or Transformer on slope vectors) is a  
very natural first upgrade for you to prototype.
