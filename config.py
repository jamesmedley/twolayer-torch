"""Central hyperparameters for the two-layer model.

Values follow Cadieu & Olshausen (2012).
Layer-specific config dataclasses import these constants; 
the shared tensor operations in ``models.ops`` do not depend
on this module.
"""

import math
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = _PROJECT_ROOT / "natural-movies"
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(DEFAULT_DATA_ROOT)))
OUTPUT_DIR = _PROJECT_ROOT / "output"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
PATCH_SIZE = 32
CLIP_LENGTH = 32 # if patch size=64 then set to 32 due to memory on GPU
CROP_MARGIN_TOP = 15
CROP_MARGIN_LR = 4
CROP_MARGIN_BOTTOM = 4

# ---------------------------------------------------------------------------
# Whitening
# ---------------------------------------------------------------------------
WHITENING_PIXEL_NOISE_FRACTIONAL_VARIANCE = 0.01
WHITENING_PIXEL_NOISE_VARIANCE_CUTOFF_RATIO = 1.25
WHITENING_X_NOISE_FRACTION = 8.0
WHITENING_X_NOISE_VAR = 0.01
WHITENING_CROPS_PER_CHUNK = 20
WHITENING_PATCHES_PER_CROP = 20

# ---------------------------------------------------------------------------
# Layer 1: complex basis A
# ---------------------------------------------------------------------------
LAYER1_N_FEATURES = PATCH_SIZE**2    # overcomplete basis = patch size squared
LAYER1_LAMBDA_A = 30.0               # Cauchy sparsity weight
LAYER1_BETA_A = 0.5                  # adjacent-frame slowness weight (energy uses an extra 0.5)
LAYER1_BETA_PHI = 100.0                # phase-linearity weight (gated by --phase-linearity; off by default)

LAYER1_SPARSE_PRIOR = "laplace"       # amplitude sparsity prior: "cauchy" (default) or "laplace"

LAYER1_LAMBDA_INV = 50000.0          # all-pairs amplitude consistency weight
# the bigger this is the more consistent amplitudes become ... if we know form should be constant we can set this to a large value, sparsity is unaffected. 
LAYER1_LAMBDA_SPATIAL = 100000.0        # pixel-overlap-weighted spatial amplitude consistency weight
# Neutral starting weight; the overlap normalisation makes the penalty a weighted
# average amplitude disagreement, so this scale is comparable to beta_a. Tune per objective.

LAYER1_SIGMA_SP_A = 1             # Cauchy/Laplace sparsity scale for amplitude sparsity
LAYER1_EPS = 1e-12

# ---------------------------------------------------------------------------
# Layer 1: complex winding prior (optional, runs alongside amplitude sparsity)
# ---------------------------------------------------------------------------
LAYER1_COMPLEX_WINDING = False       # enable the complex winding energy (off by default)
LAYER1_LAMBDA_WINDING = 400.0          # weight for the normalised winding prior relative to reconstruction
LAYER1_WINDING_K = tuple(range(0, 16)) # candidate winding numbers: complete revolutions per cyclic video

# ---------------------------------------------------------------------------
# Layer 1: fixed winding (fixed temporal phase gradient per basis function)
# ---------------------------------------------------------------------------
LAYER1_FIXED_WINDING = False           # enable the fixed-winding constant-amplitude latent model (off by default)

# ---------------------------------------------------------------------------
# Layer 1 inference
# ---------------------------------------------------------------------------
LAYER1_INFER_ITERS = 120
LAYER1_LBFGS_ITERS = 100  # Max L-BFGS iterations per train_layer1 inference call.
LAYER1_STEP_A = 5e-5
LAYER1_STEP_PHI = 5e-4
# The paper's coefficient gradients (not the natural-gradient variant).
LAYER1_NATURAL_GRADIENT = False
LAYER1_INFER_INIT = "random"   # Random initialisation of coefficients.
# Resets the phase to the residual correlation angle whenever an amplitude is clamped at zero.
LAYER1_RESET_PHASE_ON_NEGATIVE_A = True
# Inference stops early when the relative energy change falls below this.
LAYER1_INFER_CONV_TOL = 1e-4

# ---------------------------------------------------------------------------
# Layer 1 training
# ---------------------------------------------------------------------------
LAYER1_TOTAL_ITERS = 10000        # total basis-update iterations 
LAYER1_BATCH_SIZE = 128           # clips per basis update; one basis update per batch
LAYER1_ETA = 0.1                  # fixed Adam learning rate for basis updates
LAYER1_LOG_EVERY = 16             # log every N basis-update iterations
LAYER1_SAVE_EVERY = 16            # save checkpoint every N basis-update iterations
SEED = 42

# ---------------------------------------------------------------------------
# Layer 1: Adam basis optimiser
# ---------------------------------------------------------------------------
LAYER1_ADAM_BETA1 = 0.9      # Adam first-moment decay rate
LAYER1_ADAM_BETA2 = 0.99     # Adam second-moment decay rate
LAYER1_ADAM_EPS = 1e-8       # Adam epsilon for numerical stability
LAYER1_ADAM_V_FLOOR = 0.01   # Floor factor for per-atom second moment (limits noise in weak atoms)

# ---------------------------------------------------------------------------
# Sliding-window video generation (Layer 1 sliding mode)
# ---------------------------------------------------------------------------
# Static 64x64 BSD500 source patch, 32x32 window slid one pixel at a time in
# raster-scan order. 33 positions per axis -> 1089 frames per video.
LAYER1_SLIDING_SOURCE_PATCH = 64   # size of the static source patch (BSD500)
LAYER1_SLIDING_WINDOW = 32         # window size (= whitening patch size)
LAYER1_SLIDING_STRIDE = 2          # window stride in pixels
LAYER1_SLIDING_SCANLINE = (
    (LAYER1_SLIDING_SOURCE_PATCH - LAYER1_SLIDING_WINDOW)
    // LAYER1_SLIDING_STRIDE + 1
)                                   # window positions per axis
LAYER1_SLIDING_FRAMES = LAYER1_SLIDING_SCANLINE ** 2  # frames per video

# ---------------------------------------------------------------------------
# Circular mask (BSD500 only)
# ---------------------------------------------------------------------------
LAYER1_CIRCULAR_MASK = False
LAYER1_MASK_RADIUS = 15.0        # pixels; R=15 for 32x32 patch
LAYER1_MASK_PADDING = 10         # enlarged patch = PATCH_SIZE + MASK_PADDING

# ---------------------------------------------------------------------------
# Layer 2: form (amplitude, B) and motion (phase-transition, D)
#
# Both sub-models are trained after layer 1 has converged, on MAP estimates
# (a, phi) inferred by a frozen first-layer basis A. They share the layer-1
# feature count N (= n_input_dims). Paper values: 625 basis functions for both
# B and D. Clips are 64 frames because raw chunks contain 64 frames each.
# ---------------------------------------------------------------------------
LAYER2_K = 625           # number of form (amplitude) basis functions in B
LAYER2_L = 625          # number of motion (phase-transition) basis functions in D

# Form 
LAYER2_LAMBDA_V = 2        # sparsity weight on v
LAYER2_BETA_V = 10           # slowness weight on v (energy uses extra 0.5)
LAYER2_FORM_SIGMA_A2 = 0.2   # sigma_a^2 scaling for the form data term (notebook sigma_a**2)
LAYER2_A_THRESH = math.exp(-4)  # Amplitude threshold for log-amplitude (matches layer 1).

# Motion
LAYER2_LAMBDA_W = 0.5       # sparsity weight on w
LAYER2_BETA_W = 5            # slowness weight on w (energy uses extra 0.5)
LAYER2_W_SIGMA = .2236           # (sqrt 0.5) Cauchy sparsity scale for w
LAYER2_KAPPA = 4             # phase noise factor for the circular data term
LAYER2_EPS = 1e-12             # epsilon for normalisation / numerical stability
LAYER2_MOTION_A_THRESH = 0.2    # Motion activation threshold on amplitude (notebook motion_a_thresh)
LAYER2_MOTION_A_ON_FRACTION = 0.25   # Target fraction of active entries; if not None, the threshold is computed adaptively as the percentile of layer-1 amplitudes (matches MATLAB init_phasetrans.m).

# Layer 2 inference
LAYER2_INFER_ITERS = 100       # Max L-BFGS iterations per inference call
LAYER2_INFER_CONV_TOL = 1e-4
LAYER2_NATURAL_GRADIENT = False


# Layer 2 training
LAYER2_EPOCHS = 40
LAYER2_ANNEAL_EPOCHS = 10
LAYER2_TRIALS_PER_EPOCH = 1000
LAYER2_BATCH_SIZE = 64          # clips per batched inference call; one basis update per batch
LAYER2_ETA = 2e-3
LAYER2_ETA_TARGET = 0.05
LAYER2_ETA_ANNEAL_FACTOR = 0.25
LAYER2_LOG_EVERY = 100
LAYER2_SAVE_EVERY = 1

# ---------------------------------------------------------------------------
# BSD500 still-image dataset (rotation applied at sampling time)
# ---------------------------------------------------------------------------
BSD500_DATA_ROOT = Path(os.environ.get("BSD500_DATA_ROOT", str(_PROJECT_ROOT / "bsd500")))
BSD500_NPY_DIR = _PROJECT_ROOT / "bsd500-npy"
BSD500_IMAGE_SIZE = 256          # canonical grayscale square size (matches natural movies)
BSD500_SUPER_SAMPLE_FACTOR = 4   # subpixel supersampling factor for rotation sampler
LAYER1_GAUSSIAN_NOISE_POOL_SIZE = 500   # pre-generated noise images when --gaussian-noise is set
