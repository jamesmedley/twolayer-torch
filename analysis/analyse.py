"""Local layer-1 analysis for the two-layer model.

Run from the ``twolayer-torch`` directory:

    python -m analysis.analyse

The script reads ``analysis/checkpoints/A.npy`` and a saved whitening
``.npz`` file, then writes stable-named figures to ``analysis/output``.
Basis functions are shown dewhitened, including the full-basis mosaic of
the learned basis functions.
Raw-data sections are skipped automatically when no chunks can be found.
"""

from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from data.bsd500_io import load_bsd500_npy_dir
from data.bsd500_video import (
    BSD500CropMargins,
    make_circular_mask,
    sample_bsd500_clips,
)
from data.sampling import CropMargins, sample_clips, sample_patches_from_chunk
from data.sliding_window import sample_sliding_window_videos
from data.transforms import Whitening
from data.video_loading import load_raw_dataset
from models import ops
from models.layer1 import Layer1, Layer1Config
from models.form_model import FormConfig, FormModel
from models.motion_model import MotionConfig, MotionModel
from models.layer2 import Layer2


def parse_args() -> argparse.Namespace:
    analysis_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Create layer-1 analysis figures from saved checkpoints.",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=analysis_dir / "checkpoints",
        help="Directory containing A.npy and whitening_patch*.npz.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=analysis_dir / "output",
        help="Directory for generated PNG and GIF files.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=config.DATA_ROOT,
        help="Directory containing vid075-chunks/chunkN or the chunk files.",
    )
    parser.add_argument(
        "--whitening",
        type=Path,
        default=None,
        help="Explicit whitening .npz path; otherwise auto-discovered.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Torch device. 'auto' uses CUDA when available.",
    )
    parser.add_argument(
        "--n-chunks",
        type=int,
        default=None,
        help="Optional limit on raw chunks loaded for the analysis.",
    )
    parser.add_argument(
        "--n-show",
        type=int,
        default=64,
        help="Number of layer-1 basis functions to show.",
    )
    parser.add_argument(
        "--n-cols",
        type=int,
        default=8,
        help="Number of basis-function groups per row.",
    )
    parser.add_argument(
        "--mosaic-cols",
        type=int,
        default=0,
        help=(
            "Columns in the full-basis mosaic. 0 uses ceil(sqrt(N)), which "
            "gives a 20 x 20 grid for the 400-filter model."
        ),
    )
    parser.add_argument(
        "--clip-length",
        type=int,
        default=config.CLIP_LENGTH,
        help="Frames in the reconstruction clip.",
    )
    parser.add_argument(
        "--infer-iters",
        type=int,
        default=config.LAYER1_LBFGS_ITERS,
        help="Layer-1 inference iterations for the reconstruction.",
    )
    parser.add_argument(
        "--constant-amplitude",
        action="store_true",
        default=False,
        help="Infer one shared amplitude per video (constant across frames) "
        "with time-dependent phase, matching --constant-amplitude in "
        "train_layer1.py. Only sparsity and phase-linearity penalties apply.",
    )
    parser.add_argument(
        "--phase-linearity",
        action="store_true",
        default=False,
        help="Enable the phase-linearity prior Sl_phi on the Layer 1 "
        "coefficients, weighted by --beta-phi. Matches --phase-linearity in "
        "train_layer1.py.",
    )
    parser.add_argument(
        "--beta-phi",
        type=float,
        default=config.LAYER1_BETA_PHI,
        help="Weight beta_phi for the phase-linearity prior. Only applies "
        "when --phase-linearity is set "
        f"(default {config.LAYER1_BETA_PHI}).",
    )
    parser.add_argument(
        "--all-pairs-amplitude-consistency",
        action="store_true",
        default=False,
        help="Replace the adjacent-frame amplitude slowness penalty with the "
        "all-pairs amplitude consistency (within-video amplitude variance) "
        "penalty, weighted by --lambda-inv (Experiment 1). Matches "
        "--all-pairs-amplitude-consistency in train_layer1.py. Default off.",
    )
    parser.add_argument(
        "--lambda-inv",
        type=float,
        default=config.LAYER1_LAMBDA_INV,
        help="Weight for the all-pairs amplitude consistency penalty. Only "
        "applies when --all-pairs-amplitude-consistency is set "
        f"(default {config.LAYER1_LAMBDA_INV}).",
    )
    parser.add_argument(
        "--spatial-amplitude-consistency",
        action="store_true",
        default=False,
        help="Use the pixel-overlap-weighted spatial amplitude consistency "
        "penalty instead of the adjacent-frame slowness penalty. Requires "
        "--sliding-window. Matches --spatial-amplitude-consistency in "
        "train_layer1.py. Default off.",
    )
    parser.add_argument(
        "--lambda-spatial",
        type=float,
        default=config.LAYER1_LAMBDA_SPATIAL,
        help="Weight for the pixel-overlap-weighted spatial amplitude "
        "consistency penalty. Only applies when "
        "--spatial-amplitude-consistency is set "
        f"(default {config.LAYER1_LAMBDA_SPATIAL}).",
    )
    parser.add_argument(
        "--complex-winding",
        action="store_true",
        default=False,
        help="Enable the complex winding energy (normalised projection loss) "
        "operating directly on complex coefficients. Matches "
        "--complex-winding in train_layer1.py. Mutually exclusive with "
        "--phase-linearity, --all-pairs-amplitude-consistency, "
        "--spatial-amplitude-consistency and --sliding-window. Default off.",
    )
    parser.add_argument(
        "--fixed-winding",
        action="store_true",
        default=False,
        help="Use the fixed-winding constant-amplitude latent model: one "
        "complex coefficient per video and basis function with a prescribed "
        "fixed temporal winding number per basis function, matching "
        "--fixed-winding in train_layer1.py. The energy contains only "
        "reconstruction error and amplitude sparsity. Mutually exclusive with "
        "--complex-winding, --constant-amplitude, --phase-linearity, "
        "--all-pairs-amplitude-consistency, --spatial-amplitude-consistency "
        "and --sliding-window. Default off.",
    )
    parser.add_argument(
        "--lambda-winding",
        type=float,
        default=config.LAYER1_LAMBDA_WINDING,
        help="Weight lambda_winding for the normalised winding prior relative "
        "to reconstruction. Only applies when --complex-winding is set "
        f"(default {config.LAYER1_LAMBDA_WINDING}).",
    )
    parser.add_argument(
        "--lambda-a",
        type=float,
        default=config.LAYER1_LAMBDA_A,
        help="Weight lambda_a for the independent amplitude-sparsity penalty "
        "on a = |z|, using the --sparse-prior prior and configured scale. "
        f"Set to 0 to disable amplitude sparsity while keeping winding "
        f"regularisation active (default {config.LAYER1_LAMBDA_A}).",
    )
    parser.add_argument(
        "--sparse-prior",
        type=str,
        choices=("cauchy", "laplace"),
        default=config.LAYER1_SPARSE_PRIOR,
        help="Amplitude sparsity prior: 'cauchy' "
        f"('log(1+(a/sigma)^2)', default {config.LAYER1_SPARSE_PRIOR}) or "
        "'laplace' ('|a|/sigma'). Applies to the independent amplitude "
        "sparsity penalty on a = |z|, controlled by --lambda-a. Default "
        "preserves existing behaviour.",
    )
    parser.add_argument(
        "--circular-mask",
        action="store_true",
        default=False,
        help="Apply a circular spatial mask to training data and basis "
        "functions (BSD500 only). Matches --circular-mask in train_layer1.py. "
        "Default off.",
    )
    parser.add_argument(
        "--mask-radius",
        type=float,
        default=config.LAYER1_MASK_RADIUS,
        help="Radius of the circular mask in pixels. Only applies with "
        "--circular-mask "
        f"(default {config.LAYER1_MASK_RADIUS}).",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=config.PATCH_SIZE,
        help="Spatial patch size for clips and whitening. Matches "
        "--patch-size in train_layer1.py "
        f"(default {config.PATCH_SIZE}).",
    )
    parser.add_argument(
        "--n-whitened-patches",
        type=int,
        default=6,
        help="Number of raw/whitened patch pairs to display.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help="Random seed for sampling and random-init inference.",
    )
    parser.add_argument(
        "--no-fourier",
        action="store_true",
        help="Skip the Fourier power-spectrum analysis of the basis functions.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="natural_movies",
        choices=("natural_movies", "bsd500"),
        help="Dataset to use for analysis.",
    )
    parser.add_argument(
        "--bsd500-root",
        type=Path,
        default=config.BSD500_NPY_DIR,
        help="Directory containing BSD500 .npy stills (used when --dataset bsd500).",
    )
    parser.add_argument(
        "--sliding-window",
        action="store_true",
        default=False,
        help="Generate BSD500 sliding-window videos (static 64x64 source patch, "
        "32x32 window, stride 1, raster order, 1089 frames/video) instead of "
        "rotating clips. Requires --dataset bsd500 and a whitening transform "
        "learned with patch_size=32. Default off.",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=5,
        help="Number of layer-2 motion components to visualise (0 disables).",
    )
    parser.add_argument(
        "--n-trajectories",
        type=int,
        default=12,
        help="Number of first-layer coefficient trajectories to plot (0 disables).",
    )
    parser.add_argument(
        "--video-index",
        type=int,
        default=None,
        help="Index of the video/chunk to analyse (random via --seed if unset).",
    )
    parser.add_argument(
        "--n-batch-videos",
        type=int,
        default=1,
        help="Number of randomly sampled videos in the amplitude-distribution "
        "batch. The amplitude-distribution figure is always produced when data "
        "is available.",
    )
    parser.add_argument(
        "--phase-shift-max",
        type=float,
        default=4.0 * math.pi / 5.0,
        help="Maximum phase shift (radians) applied per component.",
    )
    parser.add_argument(
        "--quiver-spacing",
        type=int,
        default=4,
        help="Grid spacing (pixels) for the motion vector field.",
    )
    parser.add_argument(
        "--quiver-scale",
        type=float,
        default=10.0,
        help="Display magnification applied to motion-vector arrows.",
    )
    parser.add_argument(
        "--match-patch",
        type=int,
        default=6,
        help="Local patch size (pixels) for displacement matching.",
    )
    parser.add_argument(
        "--search-range",
        type=int,
        default=4,
        help="Maximum displacement search range (pixels) for matching.",
    )
    parser.add_argument(
        "--directions",
        type=str,
        default="both",
        choices=("both", "positive", "negative"),
        help="Phase-shift directions to visualise for motion vectors.",
    )
    parser.add_argument(
        "--no-motion",
        action="store_true",
        help="Skip all layer-2 motion analyses (components, vectors, activations).",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    return torch.device(name)


def find_whitening_path(
    checkpoints: Path,
    explicit: Path | None,
) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Whitening file not found: {explicit}")
        return explicit

    preferred = checkpoints / "whitening_patch20.npz"
    if preferred.is_file():
        return preferred

    matches = sorted(checkpoints.glob("whitening_patch*.npz"))
    if not matches:
        raise FileNotFoundError(
            f"No whitening_patch*.npz found in {checkpoints}. Copy the "
            "whitening artifact from the training output directory."
        )
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise ValueError(
            "Multiple whitening files found "
            f"({names}); pass --whitening explicitly."
        )
    return matches[0]


def load_whitening(path: Path) -> Whitening:
    with np.load(path) as data:
        return Whitening(
            patch_size=int(data["patch_sz"]),
            M=int(data["M"]),
            image_mean=_float_tensor(data["image_mean"]),
            pixel_variance=float(data["pixel_variance"]),
            pixel_noise_variance=float(data["pixel_noise_variance"]),
            eig_vals=_float_tensor(data["eig_vals"]),
            eig_vecs=_float_tensor(data["eig_vecs"]),
            whiten_matrix=_float_tensor(data["whiten_matrix"]),
            dewhiten_matrix=_float_tensor(data["dewhiten_matrix"]),
            zerophase_matrix=_float_tensor(data["zerophase_matrix"]),
            I_noise_factors=_float_tensor(data["I_noise_factors"]),
            I_noise_vars=_float_tensor(data["I_noise_vars"]),
            settings=np.array(data["settings"], dtype=np.float64, copy=True),
        )


def _float_tensor(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(values, dtype=np.float32, copy=True))


def load_basis(path: Path, n_input_dims: int) -> torch.Tensor:
    values = np.load(path)
    if values.ndim == 3:
        if values.shape[1] != 1:
            raise ValueError(
                f"Expected A.npy with shape (M, 1, N), got {values.shape}."
            )
        values = values[:, 0, :]
    if values.ndim != 2:
        raise ValueError(
            f"Expected A.npy with shape (M, 1, N) or (M, N), got "
            f"{values.shape}."
        )
    if values.shape[0] != n_input_dims:
        raise ValueError(
            f"A.npy has {values.shape[0]} input dimensions but the whitening "
            f"has M={n_input_dims}. Use the A.npy saved with this whitening."
        )

    basis = torch.from_numpy(np.array(values, dtype=np.complex64, copy=True))
    return ops.normalise_complex_basis(basis)


def load_energy_history(checkpoints: Path) -> np.ndarray | None:
    """Load layer-1 energy history.

    Returns a 1D array of total energy (legacy ``.npy`` / checkpoints saved
    before component logging) or a 2D array of shape ``(n, 4)`` with columns
    ``(total, reconstruction, sparsity, slowness)`` for checkpoints saved
    after component logging was added (legacy, all columns coefficient-
    weighted), or a 2D array of shape ``(n, 5)`` with columns
    ``(total_weighted, reconstruction_raw, sparsity_raw, amplitude_raw,
    phase_raw)`` for checkpoints saved after the raw-component format was
    added (phase column is zero when phase-linearity was not enabled), or a
    2D array of shape ``(n, 6)`` with columns
    ``(total_weighted, reconstruction_raw, winding_raw, sparse_raw,
    amplitude_raw, phase_raw)`` for checkpoints saved with the normalised
    winding loss (amplitude column holds slowness in non-winding mode and is
    zero in winding mode; phase column is zero when phase-linearity was not
    enabled).
    """
    path = checkpoints / "layer1_energy.npy"
    if path.is_file():
        return np.load(path)

    state_path = checkpoints / "layer1_last.pt"
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        history = state.get("energy_history")
        if history is not None:
            return np.asarray(history, dtype=np.float64)

    return None


def _load_real_basis(
    path: Path, n_input_dims: int, n_features: int
) -> torch.Tensor:
    """Load a real layer-2 basis (N, K) or (N, L) from a ``.npy`` file."""
    values = np.load(path)
    if values.ndim == 3:
        if values.shape[1] != 1:
            raise ValueError(
                f"Expected {path.name} with shape (N, 1, K), got {values.shape}."
            )
        values = values[:, 0, :]
    if values.ndim != 2:
        raise ValueError(
            f"Expected {path.name} with shape (N, K) or (N, 1, K), got "
            f"{values.shape}."
        )
    if values.shape[0] != n_input_dims:
        raise ValueError(
            f"{path.name} has {values.shape[0]} input dimensions but layer-1 "
            f"feature count is {n_input_dims}."
        )
    if values.shape[1] != n_features:
        raise ValueError(
            f"{path.name} has {values.shape[1]} features but expected {n_features}."
        )
    basis = torch.from_numpy(np.array(values, dtype=np.float32, copy=True))
    return ops.normalise_real_basis(basis)


def _load_layer2_energy(path: Path) -> np.ndarray | None:
    """Extract energy history from a layer-2 ``_last.pt`` checkpoint."""
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    history = state.get("energy_history")
    if history is None:
        return None
    return np.asarray(history, dtype=np.float64)


def make_model(
    basis: torch.Tensor,
    whitening: Whitening,
    device: torch.device,
    seed: int,
    *,
    constant_amplitude: bool = False,
    all_pairs_amplitude_consistency: bool = False,
    lambda_inv: float = config.LAYER1_LAMBDA_INV,
    spatial_amplitude_consistency: bool = False,
    lambda_spatial: float = config.LAYER1_LAMBDA_SPATIAL,
    phase_linearity: bool = False,
    beta_phi: float = config.LAYER1_BETA_PHI,
    complex_winding: bool = False,
    fixed_winding: bool = False,
    lambda_winding: float = config.LAYER1_LAMBDA_WINDING,
    lambda_a: float = config.LAYER1_LAMBDA_A,
    sparse_prior: str = config.LAYER1_SPARSE_PRIOR,
    circular_mask: bool = False,
    mask_radius: float = config.LAYER1_MASK_RADIUS,
) -> Layer1:
    w_mask: torch.Tensor | None = None
    mask_sum: float = 1.0

    if circular_mask:
        m_flat = make_circular_mask(whitening.patch_size, mask_radius).reshape(
            -1
        ).astype(np.float64)
        m_t = torch.from_numpy(m_flat).to(
            device=whitening.image_mean.device,
            dtype=whitening.image_mean.dtype,
        )
        D = whitening.dewhiten_matrix  # (P^2, M)
        W = whitening.whiten_matrix    # (M, P^2)
        # w_mask = D^T @ diag(m) @ W^T  -> masked residual in whitened space
        w_mask = (D.T * m_t[None, :]) @ W.T

    model = Layer1(
        n_input_dims=whitening.M,
        n_features=basis.shape[1],
        config=Layer1Config(
            all_pairs_amplitude_consistency=all_pairs_amplitude_consistency,
            lambda_inv=lambda_inv,
            spatial_amplitude_consistency=spatial_amplitude_consistency,
            lambda_spatial=lambda_spatial,
            phase_linearity=phase_linearity,
            beta_phi=beta_phi,
            complex_winding=complex_winding,
            fixed_winding=fixed_winding,
            lambda_winding=lambda_winding,
            lambda_a=lambda_a,
            sparse_prior=sparse_prior,
            winding_K=config.LAYER1_WINDING_K,
        ),
        noise_weights=whitening.I_noise_factors,
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(seed),
        w_mask=w_mask,
        mask_sum=mask_sum,
    ).to(device)
    model.set_basis_(basis.to(device))
    model.normalise_()
    model.eval()
    return model


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_whitening_patches(
    raw: np.ndarray,
    whitening: Whitening,
    output_path: Path,
    n_patches: int,
    rng: np.random.Generator,
    margins: CropMargins,
) -> None:
    """Raw patches (top) versus zero-phase whitened patches (bottom)."""
    if n_patches <= 0:
        return

    patch_size = whitening.patch_size
    chunk = raw[int(rng.integers(0, raw.shape[0]))]
    patches = sample_patches_from_chunk(
        chunk,
        n_patches,
        patch_size,
        rng,
        margins=margins,
    ).reshape(n_patches, patch_size, patch_size)

    whitened = whitening.zerophase(torch.from_numpy(patches))
    whitened = whitened.detach().cpu().numpy()

    fig, axes = plt.subplots(2, n_patches, figsize=(2 * n_patches, 4))
    axes = np.atleast_2d(axes)
    for i in range(n_patches):
        axes[0, i].imshow(patches[i], cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(whitened[i], cmap="gray")
        axes[1, i].axis("off")

    axes[0, 0].set_title("raw", fontsize=9)
    axes[1, 0].set_title("whitened (zero-phase)", fontsize=9)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_whitening_spectrum(
    whitening: Whitening,
    output_path: Path,
) -> None:
    """Eigenvalue spectrum with the noise cutoff and first-layer weights."""
    eig_vals = whitening.eig_vals.detach().cpu().numpy()
    noise_factors = whitening.I_noise_factors.detach().cpu().numpy()
    cutoff = (
        whitening.settings[3] * whitening.pixel_noise_variance
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].semilogy(
        np.maximum(eig_vals, 1e-12),
        label="eigenvalues",
    )
    axes[0].axhline(cutoff, color="r", ls="--", label="noise cutoff")
    axes[0].axvline(
        whitening.M,
        color="k",
        ls=":",
        label=f"M = {whitening.M}",
    )
    axes[0].set_xlabel("eigen index")
    axes[0].set_ylabel("variance")
    axes[0].legend()

    axes[1].plot(noise_factors)
    axes[1].set_xlabel("whitened dimension")
    axes[1].set_ylabel("I_noise_factors (weight)")

    fig.tight_layout()
    save_figure(fig, output_path)


def plot_basis_grid(
    basis: np.ndarray,
    output_path: Path,
    *,
    n_show: int = 64,
    n_cols: int = 8,
    phase_style: str = "alpha",
    phase_gray_thresh: float = 0.1,
    phase_gray_level: float = 0.75,
    phase_cmap: str = "hsv",
    title: str = "First-layer complex basis functions",
) -> None:
    """Show complex basis functions as real/imag/amplitude/phase groups."""
    basis = np.asarray(basis)
    n_show = min(n_show, basis.shape[2])
    n_rows = int(np.ceil(n_show / n_cols))

    fig = plt.figure(figsize=(1.5 * 2 * n_cols, 1.5 * 2 * n_rows))
    outer = fig.add_gridspec(n_rows, n_cols, wspace=0.18, hspace=0.22)

    cmap_phase = plt.get_cmap(phase_cmap)
    norm_phase = plt.Normalize(-np.pi, np.pi)

    for i in range(n_show):
        row, col = divmod(i, n_cols)
        sub = outer[row, col].subgridspec(2, 2, wspace=0.05, hspace=0.10)
        ax_real = fig.add_subplot(sub[0, 0])
        ax_imag = fig.add_subplot(sub[0, 1])
        ax_amp = fig.add_subplot(sub[1, 0])
        ax_phase = fig.add_subplot(sub[1, 1])

        values = basis[:, :, i]
        values = values / (np.max(np.abs(values)) + 1e-12)
        amplitude = np.abs(values)
        phase = np.angle(values)

        ax_real.imshow(values.real, cmap="gray", vmin=-1, vmax=1)
        ax_imag.imshow(values.imag, cmap="gray", vmin=-1, vmax=1)
        ax_amp.imshow(amplitude, cmap="gray", vmin=0, vmax=1)

        rgba = cmap_phase(norm_phase(phase))
        if phase_style == "alpha":
            rgba[..., 3] = np.clip(amplitude, 0.0, 1.0)
        else:
            low = amplitude < phase_gray_thresh * amplitude.max()
            rgba[low] = (
                phase_gray_level,
                phase_gray_level,
                phase_gray_level,
                1.0,
            )
        ax_phase.imshow(rgba)

        ax_real.set_title(str(i), fontsize=7, pad=1)
        for axis in (ax_real, ax_imag, ax_amp, ax_phase):
            axis.axis("off")

        if i == 0:
            for axis, text in (
                (ax_real, "real"),
                (ax_imag, "imag"),
                (ax_amp, "amp"),
                (ax_phase, "phase"),
            ):
                axis.text(
                    0.5,
                    -0.04,
                    text,
                    transform=axis.transAxes,
                    ha="center",
                    va="top",
                    fontsize=7,
                )

    scalar_map = cm.ScalarMappable(norm=norm_phase, cmap=cmap_phase)
    colorbar = fig.colorbar(
        scalar_map,
        ax=fig.axes,
        orientation="horizontal",
        fraction=0.02,
        pad=0.02,
        aspect=40,
    )
    if phase_style == "gray":
        colorbar.set_label(
            f"Phase (rad) - grey = |A| < {phase_gray_thresh:.0%} max"
        )
    else:
        colorbar.set_label("Phase (rad)")

    fig.suptitle(title)
    save_figure(fig, output_path)


def build_basis_mosaic(
    basis: np.ndarray,
    n_cols: int,
    *,
    border: int = 1,
) -> np.ndarray:
    """Tile complex basis functions into one complex image.

    Each filter is normalised by its own maximum complex magnitude, filters
    are placed column-first, and a one-pixel ``-1 - 1j`` border separates them.
    """
    basis = np.asarray(basis)
    if basis.ndim != 3:
        raise ValueError(
            f"Expected basis with shape (H, W, N), got {basis.shape}."
        )
    height, width, n_filters = basis.shape
    if height != width:
        raise ValueError("Basis patches must be square.")
    if n_filters == 0:
        raise ValueError("No basis functions to display.")

    n_cols = min(max(int(n_cols), 1), n_filters)
    n_rows = int(np.ceil(n_filters / n_cols))

    canvas = np.full(
        (
            border + n_rows * (height + border),
            border + n_cols * (width + border),
        ),
        -1.0 - 1.0j,
        dtype=np.complex64,
    )
    for index in range(n_filters):
        # Filters fill one column at a time (c outer, r inner).
        column, row = divmod(index, n_rows)
        row_start = border + row * (height + border)
        col_start = border + column * (width + border)
        values = basis[:, :, index]
        scale = float(np.max(np.abs(values)))
        if scale > 0:
            values = values / scale
        canvas[
            row_start : row_start + height,
            col_start : col_start + width,
        ] = values
    return canvas


def plot_basis_mosaic(
    basis: np.ndarray,
    output_path: Path,
    *,
    n_cols: int = 0,
    components: tuple[str, ...] = ("real", "imag", "abs", "angle"),
    title: str = "First-layer complex basis functions",
) -> None:
    """Show all basis functions tiled into a mosaic.

    ``components`` selects which panels to draw. Passing a single component
    writes one large grid; the default writes the real/imag/abs/angle figure.
    """
    basis = np.asarray(basis)
    if basis.ndim != 3:
        raise ValueError(
            f"Expected basis with shape (H, W, N), got {basis.shape}."
        )
    n_filters = basis.shape[2]
    if n_cols <= 0:
        n_cols = int(np.ceil(np.sqrt(n_filters)))

    canvas = build_basis_mosaic(basis, n_cols)
    magnitude = np.abs(canvas)
    magnitude_max = float(magnitude.max()) if magnitude.size else 1.0

    specs = {
        "real": (canvas.real, "gray", -1.0, 1.0, None),
        "imag": (canvas.imag, "gray", -1.0, 1.0, None),
        "abs": (magnitude, "gray", 0.0, magnitude_max, None),
        "angle": (
            np.angle(canvas),
            "hsv",
            -np.pi,
            np.pi,
            magnitude / (magnitude_max + 1e-12),
        ),
    }
    unknown = sorted(set(components) - set(specs))
    if unknown:
        raise ValueError(
            f"Unknown mosaic component(s): {', '.join(unknown)}; "
            f"choose from {', '.join(specs)}."
        )
    if not components:
        raise ValueError("At least one mosaic component is required.")

    n_rows = int(np.ceil(n_filters / n_cols))
    if len(components) == 1:
        fig, axes = plt.subplots(figsize=(0.55 * n_cols, 0.55 * n_rows))
        axes = [axes]
    else:
        fig, axes = plt.subplots(
            1,
            len(components),
            figsize=(3.4 * len(components), 3.4),
        )

    for axis, name in zip(axes, components):
        data, cmap, vmin, vmax, alpha = specs[name]
        kwargs = {}
        if alpha is not None:
            kwargs["alpha"] = alpha
        axis.imshow(
            data,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            **kwargs,
        )
        axis.set_title(name)
        axis.axis("off")

    fig.suptitle(f"{title} ({n_filters} filters, {n_rows} x {n_cols} grid)")
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_real_basis_grid(
    basis: np.ndarray,
    output_path: Path,
    *,
    n_show: int = 64,
    n_cols: int = 8,
    title: str = "Real basis functions",
) -> None:
    """Show real basis functions as grayscale patches, one panel per filter."""
    basis = np.asarray(basis)
    n_show = min(n_show, basis.shape[2])
    n_rows = int(np.ceil(n_show / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(1.5 * n_cols, 1.5 * n_rows)
    )
    axes = np.atleast_2d(axes)

    for i in range(n_show):
        row, col = divmod(i, n_cols)
        ax = axes[row, col]
        values = basis[:, :, i]
        vmax = float(np.max(np.abs(values))) if values.size else 1.0
        ax.imshow(values, cmap="gray", vmin=-vmax, vmax=vmax)
        ax.set_title(str(i), fontsize=7, pad=1)
        ax.axis("off")

    # Hide unused axes.
    for i in range(n_show, n_rows * n_cols):
        row, col = divmod(i, n_cols)
        axes[row, col].axis("off")

    fig.suptitle(title)
    save_figure(fig, output_path)


def plot_real_basis_mosaic(
    basis: np.ndarray,
    output_path: Path,
    *,
    n_cols: int = 0,
    border: int = 1,
    title: str = "Real basis functions",
) -> None:
    """Tile all real basis functions into one grayscale mosaic image."""
    basis = np.asarray(basis)
    if basis.ndim != 3:
        raise ValueError(
            f"Expected basis with shape (H, W, N), got {basis.shape}."
        )
    height, width, n_filters = basis.shape
    if height != width:
        raise ValueError("Basis patches must be square.")
    if n_filters == 0:
        raise ValueError("No basis functions to display.")

    n_cols = min(max(int(n_cols), 1), n_filters)
    n_rows = int(np.ceil(n_filters / n_cols))

    canvas = np.full(
        (
            border + n_rows * (height + border),
            border + n_cols * (width + border),
        ),
        -1.0,
        dtype=np.float32,
    )
    for index in range(n_filters):
        column, row = divmod(index, n_rows)
        row_start = border + row * (height + border)
        col_start = border + column * (width + border)
        values = basis[:, :, index]
        scale = float(np.max(np.abs(values)))
        if scale > 0:
            values = values / scale
        canvas[
            row_start : row_start + height,
            col_start : col_start + width,
        ] = values

    magnitude_max = float(np.abs(canvas).max()) if canvas.size else 1.0

    fig, axis = plt.subplots(figsize=(0.55 * n_cols, 0.55 * n_rows))
    axis.imshow(
        canvas,
        cmap="gray",
        vmin=-1.0,
        vmax=1.0,
        interpolation="nearest",
    )
    axis.set_title(title)
    axis.axis("off")

    fig.suptitle(f"{title} ({n_filters} filters, {n_rows} x {n_cols} grid)")
    fig.tight_layout()
    save_figure(fig, output_path)


def compute_fourier_spectra(
    basis_pixels: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Compute log power spectra ``log1p(|F|^2)`` for each basis function.

    Applies a 2D Hann window to reduce boundary leakage, computes the 2D FFT,
    shifts DC to the centre, and returns spectra with shape
    ``(patch_size, patch_size, N)``.
    """
    basis_pixels = np.asarray(basis_pixels)
    if basis_pixels.ndim != 3:
        raise ValueError(
            f"Expected basis_pixels with shape (H, W, N), got "
            f"{basis_pixels.shape}."
        )
    height, width, n_filters = basis_pixels.shape
    if height != patch_size or width != patch_size:
        raise ValueError(
            f"Expected patches of size {patch_size}x{patch_size}, "
            f"got {height}x{width}."
        )

    hann_1d = np.hanning(patch_size)
    window = np.outer(hann_1d, hann_1d)

    spectra = np.empty((height, width, n_filters), dtype=np.float64)
    for i in range(n_filters):
        f = np.fft.fft2(basis_pixels[:, :, i] * window)
        f = np.fft.fftshift(f)
        power = np.abs(f) ** 2
        spectra[:, :, i] = np.log1p(power)

    return spectra


def plot_basis_fourier_grid(
    power_spectra: np.ndarray,
    output_path: Path,
    *,
    n_show: int = 64,
    n_cols: int = 8,
    title: str = "Layer-1 basis functions: Fourier power spectra",
) -> None:
    """Show Fourier power spectra as grayscale images, one panel per filter."""
    power_spectra = np.asarray(power_spectra)
    n_show = min(n_show, power_spectra.shape[2])
    n_rows = int(np.ceil(n_show / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(1.5 * n_cols, 1.5 * n_rows)
    )
    axes = np.atleast_2d(axes)

    vmin = float(power_spectra.min())
    vmax = float(power_spectra.max())

    for i in range(n_show):
        row, col = divmod(i, n_cols)
        ax = axes[row, col]
        values = power_spectra[:, :, i]
        ax.imshow(values, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(str(i), fontsize=7, pad=1)
        ax.axis("off")

    for i in range(n_show, n_rows * n_cols):
        row, col = divmod(i, n_cols)
        axes[row, col].axis("off")

    fig.suptitle(title)
    save_figure(fig, output_path)


def plot_basis_fourier_mosaic(
    power_spectra: np.ndarray,
    output_path: Path,
    *,
    n_cols: int = 0,
    border: int = 1,
    title: str = "Layer-1 basis functions: Fourier power spectra",
) -> None:
    """Tile all Fourier power spectra into one grayscale mosaic image."""
    power_spectra = np.asarray(power_spectra)
    height, width, n_filters = power_spectra.shape
    if n_filters == 0:
        raise ValueError("No power spectra to display.")

    if n_cols <= 0:
        n_cols = int(np.ceil(np.sqrt(n_filters)))
    n_cols = min(max(int(n_cols), 1), n_filters)
    n_rows = int(np.ceil(n_filters / n_cols))

    canvas = np.full(
        (
            border + n_rows * (height + border),
            border + n_cols * (width + border),
        ),
        1.0,
        dtype=np.float64,
    )
    for index in range(n_filters):
        column, row = divmod(index, n_rows)
        row_start = border + row * (height + border)
        col_start = border + column * (width + border)
        values = power_spectra[:, :, index]
        scale = float(np.max(values))
        if scale > 0:
            values = values / scale
        canvas[
            row_start : row_start + height,
            col_start : col_start + width,
        ] = values

    vmin = 0.0
    vmax = 1.0

    fig, axis = plt.subplots(figsize=(0.55 * n_cols, 0.55 * n_rows))
    axis.imshow(
        canvas,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    axis.set_title(title)
    axis.axis("off")

    fig.suptitle(
        f"{title} ({n_filters} filters, {n_rows} x {n_cols} grid)"
    )
    fig.tight_layout()
    save_figure(fig, output_path)


def compute_tuning_stats(
    power_spectra: np.ndarray,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute preferred orientation and frequency for each filter.

    Returns ``(orientations, frequencies)``, each of shape ``(N,)``.
    Filters with no well-defined peak yield NaN.

    Orientations are in radians in ``[0, 2*pi)``. Frequencies are in
    cycles/pixel.
    """
    power_spectra = np.asarray(power_spectra)
    height, width, n_filters = power_spectra.shape

    cy, cx = height // 2, width // 2
    yy, xx = np.ogrid[:height, :width]
    dy = yy - cy
    dx = xx - cx
    radius = np.sqrt(dy ** 2 + dx ** 2)
    angle = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)

    max_radius = float(radius.max())

    orientations = np.full(n_filters, np.nan, dtype=np.float64)
    frequencies = np.full(n_filters, np.nan, dtype=np.float64)

    for i in range(n_filters):
        power = power_spectra[:, :, i]

        mask_nonzero = radius > 0.5
        if not np.any(mask_nonzero):
            continue

        # --- Preferred orientation: angular power profile ---
        n_bins = 36
        bin_edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
        bin_idx = np.digitize(angle.ravel(), bin_edges) - 1
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
        angular_power = np.bincount(
            bin_idx.ravel(), weights=power.ravel(), minlength=n_bins
        )
        if angular_power.max() <= 0:
            continue
        peak_bin = int(np.argmax(angular_power))
        orientations[i] = (peak_bin + 0.5) * (2.0 * np.pi / n_bins)

        # --- Preferred frequency: radial power profile ---
        n_radii = int(np.floor(max_radius)) + 1
        radius_idx = np.round(radius).astype(int)
        radius_idx = np.clip(radius_idx, 0, n_radii - 1)
        radial_power = np.bincount(
            radius_idx.ravel(), weights=power.ravel(), minlength=n_radii
        )
        radial_power[0] = 0.0  # exclude DC
        if radial_power.max() <= 0:
            continue
        peak_radius = float(np.argmax(radial_power))
        frequencies[i] = peak_radius / float(patch_size)  # cycles/pixel

    return orientations, frequencies


def plot_orientation_histogram(
    orientations: np.ndarray,
    output_path: Path,
    *,
    title: str = "Preferred orientation of layer-1 basis functions",
) -> None:
    """Histogram of preferred orientation across all filters."""
    values = orientations[~np.isnan(orientations)]
    if values.size == 0:
        print("Skipping orientation histogram: no valid orientation data.")
        return

    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(values, bins=36, range=(0.0, 2.0 * np.pi), edgecolor="black")
    axis.set_xlabel("Preferred orientation (radians)")
    axis.set_ylabel("Number of filters")
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_frequency_histogram(
    frequencies: np.ndarray,
    output_path: Path,
    *,
    title: str = "Preferred spatial frequency of layer-1 basis functions",
) -> None:
    """Histogram of preferred spatial frequency across all filters."""
    values = frequencies[~np.isnan(frequencies)]
    if values.size == 0:
        print("Skipping frequency histogram: no valid frequency data.")
        return

    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(values, bins=30, edgecolor="black")
    axis.set_xlabel("Preferred spatial frequency (cycles/pixel)")
    axis.set_ylabel("Number of filters")
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_layer1_energy(
    history: np.ndarray,
    output_path: Path,
    window: int = 100,
) -> None:
    """Plot energy history with a moving-average smoothed curve.

    If ``history`` is a 1D array (legacy total-energy history, or layer-2
    energy history) a single total-energy panel is drawn. If ``history`` is a
    2D array of shape ``(n, 4)`` (legacy, all coefficient-weighted) or
    ``(n, 5)`` with columns
    ``(total_weighted, recon_raw, sparse_raw, amplitude_raw, phase_raw)``
    (new format), a weighted total panel is drawn plus one panel per raw
    component; any term column that is all zeros is omitted.
    """
    history = np.asarray(history, dtype=np.float64)
    if history.size == 0:
        return

    def _moving_average(values: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
        kernel = np.ones(max(1, int(win))) / max(1, int(win))
        if values.size >= kernel.size:
            smoothed = np.convolve(values, kernel, mode="valid")
            smooth_xs = np.arange(kernel.size, len(values) + 1)
        else:
            smoothed = values.copy()
            smooth_xs = np.arange(1, len(values) + 1)
        return smoothed, smooth_xs

    xs = np.arange(1, len(history) + 1)

    # Legacy single-panel total-energy plot (layer-2 reuse / old .npy files).
    if history.ndim == 1:
        smoothed, smooth_xs = _moving_average(history, window)
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.plot(
            xs,
            history,
            color="gray",
            alpha=0.35,
            linewidth=0.8,
            label="raw",
        )
        axis.plot(
            smooth_xs,
            smoothed,
            color="tab:blue",
            linewidth=1.8,
            label=f"smoothed (window={int(window)})",
        )
        axis.set_xlabel("Basis update")
        axis.set_ylabel("Energy per clip-frame")
        axis.set_title("Layer-1 basis training")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8, loc="best")
        fig.tight_layout()
        save_figure(fig, output_path)
        return

    if history.ndim != 2 or history.shape[1] not in (4, 5, 6):
        raise ValueError(
            f"Unsupported energy history shape {history.shape}; "
            "expected 1D, (n, 4) legacy, (n, 5) layer-1 history, or "
            "(n, 6) layer-1 history with winding."
        )

    weighted_total = history[:, 0]

    def _panel(ax, label, values, color, weighted: bool) -> None:
        smoothed, smooth_xs = _moving_average(values, window)
        ax.plot(
            xs,
            values,
            color="gray",
            alpha=0.35,
            linewidth=0.8,
            label="raw",
        )
        ax.plot(
            smooth_xs,
            smoothed,
            color=color,
            linewidth=1.8,
            label=f"smoothed (window={int(window)})",
        )
        ax.set_xlabel("Basis update")
        suffix = " (weighted)" if weighted else " (raw)"
        ax.set_ylabel(f"Energy per clip-frame{suffix}")
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    # Build the list of component columns, normalized across the legacy
    # (n, 4), (n, 5) and (n, 6) formats. Omit any column that is all zeros
    # (i.e. the term was not logged / not used in that run).
    if history.shape[1] == 4:
        # Legacy format: all four columns are coefficient-weighted.
        component_cols = [
            ("Reconstruction", history[:, 1], "tab:orange", True),
            ("Sparsity", history[:, 2], "tab:green", True),
            ("Slowness", history[:, 3], "tab:red", True),
        ]
    elif history.shape[1] == 5:
        # (n, 5) format: col 0 weighted total, cols 1-4 raw components.
        component_cols = [
            ("Reconstruction", history[:, 1], "tab:orange", False),
            ("Sparsity", history[:, 2], "tab:green", False),
            ("Amplitude", history[:, 3], "tab:red", False),
            ("Phase-linearity", history[:, 4], "tab:purple", False),
        ]
    else:
        # (n, 6) format: col 0 weighted total, cols 1-5 raw components
        # (reconstruction, winding, amplitude sparsity, amplitude/slowness,
        # phase-linearity).
        component_cols = [
            ("Reconstruction", history[:, 1], "tab:orange", False),
            ("Winding", history[:, 2], "tab:green", False),
            ("Amplitude sparsity", history[:, 3], "tab:red", False),
            ("Amplitude", history[:, 4], "tab:purple", False),
            ("Phase-linearity", history[:, 5], "tab:brown", False),
        ]

    components = [
        (label, values, color, weighted)
        for label, values, color, weighted in component_cols
        if bool((values != 0).any())
    ]

    n_panels = 1 + len(components)

    fig = plt.figure(figsize=(10, 3.2 * n_panels))
    gs = fig.add_gridspec(n_panels, 1, hspace=0.45)

    axes = []
    # Total panel spans the top row.
    ax_total = fig.add_subplot(gs[0, 0])
    _panel(ax_total, "Total energy (weighted)", weighted_total, "tab:blue", True)
    axes.append(ax_total)

    # Component panels below (one per row).
    for idx, (label, values, color, weighted) in enumerate(components):
        ax = fig.add_subplot(gs[idx + 1, 0])
        _panel(ax, label, values, color, weighted)
        axes.append(ax)

    fig.suptitle("Layer-1 basis training energy components")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_figure(fig, output_path)


def reconstruct(
    model: Layer1,
    x: torch.Tensor,
    a: torch.Tensor,
    phi: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        reconstruction = model.terms(x, a, phi).reconstruction
    if reconstruction.ndim == 3 and reconstruction.shape[0] == 1:
        reconstruction = reconstruction[0]
    return reconstruction


def reconstruct_two_layer(
    layer1: Layer1,
    form_model: FormModel,
    motion_model: MotionModel,
    loga_means: torch.Tensor,
    loga_factors: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    phi: torch.Tensor,
) -> torch.Tensor:
    """Full two-layer reconstruction.

    Maps ``x`` -> layer-1 ``(a, phi)`` -> layer-2 ``(v, w)`` ->
    reconstructed ``(a_hat, phi_hat)`` -> layer-1 reconstruction ``x_hat``.

    Returns ``x_hat`` in whitened space with the same leading dimensions as
    ``x`` (single clip ``(T, M)`` when ``x`` is unbatched).
    """
    with torch.no_grad():
        # ---- Layer-2 form: infer v from standardised loga ----------------
        loga = Layer2.loga_from_a(
            a,
            config.LAYER2_A_THRESH,
            means=loga_means,
            factors=loga_factors,
        )
        v = form_model.infer_lbfgs(loga)

        # Reconstruct loga from v, then unstandardise and exponentiate.
        loga_hat = v @ form_model.B.transpose(0, 1)
        loga_unstd = loga_hat / loga_factors + loga_means
        a_min = math.log(config.LAYER2_A_THRESH)
        a_hat = torch.exp(torch.clamp(loga_unstd, min=a_min))

        # ---- Layer-2 motion: infer w from phase differences --------------
        phi_dot = torch.cat(
            (
                phi.narrow(-2, 0, 1),
                ops.wrap_phase(
                    phi.narrow(-2, 1, phi.size(-2) - 1)
                    - phi.narrow(-2, 0, phi.size(-2) - 1)
                ),
            ),
            dim=-2,
        )
        base = (a[..., 1:, :] > config.LAYER2_MOTION_A_THRESH) & (
            a[..., :-1, :] > config.LAYER2_MOTION_A_THRESH
        )
        zeros = a.new_zeros((*a.shape[:-2], 1, a.shape[-1]), dtype=torch.bool)
        active = torch.cat((zeros, base), dim=-2).to(phi_dot.dtype)

        w = motion_model.infer_lbfgs(phi_dot, active)

        # Reconstruct phi_dot from w, then integrate to get phi_hat.
        phi_dot_hat = w @ motion_model.D.transpose(0, 1)
        n_time = phi_dot_hat.shape[-2]
        phi_hat = torch.empty_like(phi_dot_hat)
        phi_hat.narrow(-2, 0, 1).copy_(phi_dot_hat.narrow(-2, 0, 1))
        for t in range(1, n_time):
            phi_hat.narrow(-2, t, 1).copy_(
                ops.wrap_phase(
                    phi_hat.narrow(-2, t - 1, 1)
                    + phi_dot_hat.narrow(-2, t, 1)
                )
            )

        # ---- Layer-1 reconstruction from (a_hat, phi_hat) ----------------
        x_hat = layer1.terms(x, a_hat, phi_hat).reconstruction

    if x_hat.ndim == 3 and x_hat.shape[0] == 1:
        x_hat = x_hat[0]
    return x_hat


def save_reconstruction_gif(
    original: np.ndarray,
    reconstruction: np.ndarray,
    output_path: Path,
    *,
    left_title: str,
    right_title: str,
    duration_ms: int = 100,
) -> None:
    vmin = float(min(original.min(), reconstruction.min()))
    vmax = float(max(original.max(), reconstruction.max()))

    frames: list[Image.Image] = []
    for frame in range(original.shape[0]):
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(
            original[frame],
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
        )
        axes[0].set_title(f"{left_title} - frame {frame}")
        axes[0].axis("off")

        axes[1].imshow(
            reconstruction[frame],
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
        )
        axes[1].set_title(f"{right_title} - frame {frame}")
        axes[1].axis("off")

        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        plt.close(fig)
        buffer.seek(0)
        with Image.open(buffer) as image:
            frames.append(image.convert("RGB"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"Saved {output_path}")


def save_reconstruction_quad_gif(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    *,
    left_title: str,
    right_title: str,
    duration_ms: int = 100,
) -> None:
    """Save four (original, reconstruction) video pairs as one quad GIF.

    ``pairs`` must contain four entries, each ``(original, reconstruction)``
    with shape ``(T, H, W)``. The figure is a 4x2 grid: rows are videos,
    columns are original vs reconstruction. One GIF frame per time step.
    """
    if len(pairs) != 4:
        raise ValueError(
            f"Expected 4 (original, reconstruction) pairs, got {len(pairs)}."
        )
    n_frames = pairs[0][0].shape[0]
    all_originals = np.stack([p[0] for p in pairs])
    all_reconstructions = np.stack([p[1] for p in pairs])
    vmin = float(min(all_originals.min(), all_reconstructions.min()))
    vmax = float(max(all_originals.max(), all_reconstructions.max()))

    frames: list[Image.Image] = []
    for frame in range(n_frames):
        fig, axes = plt.subplots(4, 2, figsize=(8, 8))
        axes = np.atleast_2d(axes)
        for j, (orig, recon) in enumerate(pairs):
            axes[j, 0].imshow(
                orig[frame], cmap="gray", vmin=vmin, vmax=vmax
            )
            axes[j, 0].axis("off")
            axes[j, 1].imshow(
                recon[frame], cmap="gray", vmin=vmin, vmax=vmax
            )
            axes[j, 1].axis("off")
        axes[0, 0].set_title(left_title, fontsize=9)
        axes[0, 1].set_title(right_title, fontsize=9)
        for j in range(4):
            axes[j, 0].set_ylabel(
                f"Video {j + 1}", rotation=0, labelpad=45, fontsize=9
            )
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        plt.close(fig)
        buffer.seek(0)
        with Image.open(buffer) as image:
            frames.append(image.convert("RGB"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"Saved {output_path}")


# ============================================================================
# New analyses: Figure 7-style phase-shift components, motion vector fields,
# video trajectories, motion activations, BSD500 support.
# ============================================================================


def basis_spatial_locations(dewhitened_pixels: np.ndarray) -> np.ndarray:
    """Amplitude-weighted centroid of each dewhitened basis filter.

    Returns ``(N, 2)`` float array of ``(y, x)`` patch-pixel coordinates.
    Filters with near-zero amplitude yield NaN.
    """
    basis = np.asarray(dewhitened_pixels)
    if basis.ndim != 3:
        raise ValueError(
            f"Expected dewhitened_pixels with shape (H, W, N), got "
            f"{basis.shape}."
        )
    height, width, n_filters = basis.shape
    yy, xx = np.mgrid[:height, :width]
    locations = np.full((n_filters, 2), np.nan, dtype=np.float64)
    for i in range(n_filters):
        amp = np.abs(basis[:, :, i])
        total = float(amp.sum())
        if total <= 1e-12:
            continue
        locations[i, 0] = float((amp * yy).sum() / total)
        locations[i, 1] = float((amp * xx).sum() / total)
    return locations


def basis_fourier_peaks(
    spectra: np.ndarray, patch_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dominant Fourier peak per filter.

    Reuses the log-power spectra from :func:`compute_fourier_spectra`.
    For each filter, finds the max-power pixel outside a small DC exclusion
    region and reports its radius (cycles/pixel), angle (radians), peak
    power, conjugate-symmetry ratio, and validity flag.

    Returns ``(radii, angles, peak_powers, conjugate_ratios, valid)``, each
    of shape ``(N,)``. Invalid filters have NaN radii and angles.
    """
    spectra = np.asarray(spectra)
    if spectra.ndim != 3:
        raise ValueError(
            f"Expected spectra with shape (H, W, N), got {spectra.shape}."
        )
    height, width, n_filters = spectra.shape
    cy, cx = height // 2, width // 2
    yy, xx = np.mgrid[:height, :width]
    dy = yy - cy
    dx = xx - cx
    radius = np.sqrt(dy ** 2 + dx ** 2)
    angle = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)

    radii = np.full(n_filters, np.nan, dtype=np.float64)
    angles = np.full(n_filters, np.nan, dtype=np.float64)
    peak_powers = np.full(n_filters, -np.inf, dtype=np.float64)
    conjugate_ratios = np.full(n_filters, np.nan, dtype=np.float64)
    valid = np.zeros(n_filters, dtype=bool)

    dc_radius = max(1.0, 0.05 * patch_size)

    for i in range(n_filters):
        power = spectra[:, :, i].copy()
        power[radius <= dc_radius] = -np.inf
        if not np.any(np.isfinite(power)):
            continue
        peak_idx = np.unravel_index(np.argmax(power), power.shape)
        pr, pc = peak_idx
        peak_power = float(power[pr, pc])
        if not np.isfinite(peak_power) or peak_power <= 0:
            continue

        conj_pr = int(np.clip(2 * cy - pr, 0, height - 1))
        conj_pc = int(np.clip(2 * cx - pc, 0, width - 1))
        conj_power = float(power[conj_pr, conj_pc])
        conj_ratio = conj_power / (peak_power + 1e-12)

        radii[i] = float(radius[pr, pc]) / float(patch_size)
        angles[i] = float(angle[pr, pc])
        peak_powers[i] = peak_power
        conjugate_ratios[i] = conj_ratio
        valid[i] = True

    return radii, angles, peak_powers, conjugate_ratios, valid


def select_motion_components(D: np.ndarray, n_components: int) -> list[int]:
    """Rank motion components by weight structure strength.

    Components are ranked by the standard deviation of ``D[:, k]`` (strong,
    structured weights) with a fallback to maximum absolute weight.
    """
    D = np.asarray(D)
    n_components = int(n_components)
    n_available = D.shape[1]
    if n_components <= 0 or n_available == 0:
        return []
    n_components = min(n_components, n_available)

    stds = D.std(axis=0)
    max_abs = np.abs(D).max(axis=0)
    scores = stds * (1.0 + max_abs)
    order = np.argsort(-scores)
    return [int(k) for k in order[:n_components]]


def plot_phase_shift_component(
    D: np.ndarray,
    k: int,
    locations: np.ndarray,
    peaks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    output_path: Path,
) -> None:
    """Side-by-side spatial and frequency scatter panels for component ``k``."""
    D = np.asarray(D)
    weights = D[:, k]
    vmax = float(np.max(np.abs(weights))) if weights.size else 1.0
    if vmax <= 0:
        vmax = 1.0

    n_filters = D.shape[0]
    if peaks is None:
        radii = np.full(n_filters, np.nan)
        angles = np.full(n_filters, np.nan)
        valid = np.zeros(n_filters, dtype=bool)
    else:
        radii, angles, peak_powers, conjugate_ratios, valid = peaks

    fig, (ax_spatial, ax_freq) = plt.subplots(
        1, 2, figsize=(10, 5), gridspec_kw={"width_ratios": [1, 1.15]}
    )

    # ---- Spatial panel: points at filter locations -----------------------
    xs = locations[:, 1]
    ys = locations[:, 0]
    valid_spatial = valid & np.isfinite(xs) & np.isfinite(ys)
    ax_spatial.scatter(
        xs[valid_spatial],
        ys[valid_spatial],
        c=weights[valid_spatial],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=30,
        edgecolors="k",
        linewidths=0.4,
    )
    ax_spatial.set_xlabel("x (patch pixels)")
    ax_spatial.set_ylabel("y (patch pixels)")
    ax_spatial.set_title(f"Component {k}: spatial weights")
    ax_spatial.set_aspect("equal")
    ax_spatial.invert_yaxis()  # image convention: y down

    # ---- Frequency panel: points at (angle, radius) ----------------------
    valid_freq = valid & np.isfinite(radii) & np.isfinite(angles)
    ax_freq.scatter(
        angles[valid_freq],
        radii[valid_freq],
        c=weights[valid_freq],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=30,
        edgecolors="k",
        linewidths=0.4,
    )
    ax_freq.set_xlabel("Orientation (radians)")
    ax_freq.set_ylabel("Spatial frequency (cycles/pixel)")
    ax_freq.set_title(f"Component {k}: frequency weights")
    ax_freq.set_xlim(0, 2 * np.pi)
    ax_freq.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax_freq.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"])

    # Shared colour bar.
    sc = ax_freq.collections[0] if ax_freq.collections else None
    cbar = fig.colorbar(sc, ax=[ax_spatial, ax_freq], orientation="vertical")
    cbar.set_label("Signed phase-shift weight")

    n_valid = int(valid.sum())
    fig.suptitle(
        f"Phase-shift component {k} of {D.shape[1]} "
        f"(vmax={vmax:.3f}, {n_valid}/{D.shape[0]} filters with valid peak)"
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_figure(fig, output_path)


# ---------------------------------------------------------------------------
# Reference pattern and phase-shifted reconstruction
# ---------------------------------------------------------------------------


def make_reference_pattern(
    patch_size: int,
    n_gratings: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic broadband reference image.

    Superposes cosine gratings across orientations and spatial frequencies so
    the spectrum is roughly flat across the patch. Values in [0, 1].
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:patch_size, :patch_size].astype(np.float64)
    cy = (patch_size - 1) / 2.0
    cx = (patch_size - 1) / 2.0
    y = (yy - cy) / cx
    x = (xx - cx) / cx

    image = np.zeros((patch_size, patch_size), dtype=np.float64)
    for _ in range(n_gratings):
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        freq = float(rng.uniform(0.05, 0.25))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        kx = freq * np.cos(angle)
        ky = freq * np.sin(angle)
        image += np.cos(2.0 * np.pi * (kx * x + ky * y) + phase)

    image /= n_gratings
    image = (image - image.min()) / (image.max() - image.min() + 1e-12)
    return image.astype(np.float32)


def infer_layer1_coefficients(
    model: Layer1,
    x: torch.Tensor,
    n_iters: int,
    constant_amplitude: bool,
    complex_winding: bool,
    fixed_winding: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer layer-1 coefficients, matching the train_layer1.py inference mode.

    When ``complex_winding`` is True, uses :meth:`Layer1.infer_lbfgs_complex`
    (complex coefficients directly). When ``constant_amplitude`` is True, uses
    :meth:`Layer1.infer_lbfgs_constant_amplitude` (one shared amplitude per
    video, time-dependent phase). When ``fixed_winding`` is True, uses
    :meth:`Layer1.infer_lbfgs_fixed_winding` (one complex coefficient per
    video and basis function with prescribed fixed temporal winding).
    Otherwise uses the existing frame-dependent
    :meth:`Layer1.infer_lbfgs`. Returns ``(a, phi)`` both with leading
    dimensions matching ``x``.
    """
    if complex_winding:
        a, phi, _ = model.infer_lbfgs_complex(x, n_iters=n_iters)
        return a, phi
    if fixed_winding:
        c = model.infer_lbfgs_fixed_winding(x, n_iters=n_iters)
        # c is (B, N) batched or (N,) unbatched; broadcast to (..., T, N)
        if c.ndim == 1:
            c = c.unsqueeze(0)
            unbatched = True
        else:
            unbatched = False
        T = x.shape[-2]
        z = model._generate_z(c, T)  # (B, T, N)
        # a is constant across t by construction; phi evolves linearly with t.
        a = z.abs()
        phi = ops.wrap_phase(torch.angle(z))
        if unbatched:
            return a[0], phi[0]
        return a, phi
    if constant_amplitude:
        return model.infer_lbfgs_constant_amplitude(x, n_iters=n_iters)
    return model.infer_lbfgs(x, n_iters=n_iters)


def shifted_reconstruction(
    model: Layer1,
    whitening: Whitening,
    image: np.ndarray,
    D: np.ndarray,
    k: int,
    s: float,
    infer_iters: int = 100,
    constant_amplitude: bool = False,
    complex_winding: bool = False,
    fixed_winding: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer (a, phi) for ``image``, shift phi by ``s * D[:, k]``, reconstruct.

    Returns ``(original_px, shifted_px)`` both in pixel space (dewhitened).
    """
    patch_size = whitening.patch_size
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (patch_size, patch_size):
        raise ValueError(
            f"Expected image {(patch_size, patch_size)}, got {image.shape}."
        )

    x = whitening.whiten(image[None, None, :])  # (1, 1, M)
    a, phi = infer_layer1_coefficients(
        model, x, infer_iters, constant_amplitude, complex_winding, fixed_winding
    )  # (1, 1, N)

    D = np.asarray(D, dtype=np.float32)
    weights = torch.from_numpy(D[:, k]).to(a.device, dtype=a.dtype)
    phi_tilde = phi + s * weights.reshape(1, 1, -1)

    with torch.no_grad():
        shifted = model.terms(x, a, phi_tilde).reconstruction

    orig_px = whitening.dewhiten(x).detach().cpu().numpy()[0, 0]
    shifted_px = whitening.dewhiten(shifted).detach().cpu().numpy()[0, 0]
    return orig_px, shifted_px


# ---------------------------------------------------------------------------
# Motion vector field estimation
# ---------------------------------------------------------------------------


def _bilinear_sample(image: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Bilinear-sample ``image`` at float coords, edge-clamped."""
    h, w = image.shape
    sy = np.clip(sy, 0.0, h - 1)
    sx = np.clip(sx, 0.0, w - 1)
    y0 = np.floor(sy).astype(np.int64)
    x0 = np.floor(sx).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = sy - y0
    wx = sx - x0
    Ia = image[y0, x0]
    Ib = image[y0, x1]
    Ic = image[y1, x0]
    Id = image[y1, x1]
    wa = (1 - wy) * (1 - wx)
    wb = (1 - wy) * wx
    wc = wy * (1 - wx)
    wd = wy * wx
    return wa * Ia + wb * Ib + wc * Ic + wd * Id


def estimate_displacement_field(
    orig: np.ndarray,
    shifted: np.ndarray,
    spacing: int = 4,
    match_patch: int = 6,
    search_range: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate local displacement from ``orig`` to ``shifted``.

    Block matching with MSE over an integer displacement search range,
    bilinear sampling at subpixel offsets, and parabolic subpixel refinement.

    Returns ``(gy, gx, dx, dy, valid, mse)`` where ``dx, dy`` are the
    estimated displacements (in pixels) at each grid point ``(gy, gx)``.
    """
    orig = np.asarray(orig, dtype=np.float64)
    shifted = np.asarray(shifted, dtype=np.float64)
    h, w = orig.shape
    half = match_patch // 2

    ys = np.arange(half, h - half, spacing)
    xs = np.arange(half, w - half, spacing)

    n_y = len(ys)
    n_x = len(xs)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    dx = np.zeros((n_y, n_x), dtype=np.float64)
    dy = np.zeros((n_y, n_x), dtype=np.float64)
    valid = np.zeros((n_y, n_x), dtype=bool)
    mse_field = np.full((n_y, n_x), np.inf, dtype=np.float64)

    search_offsets = np.arange(-search_range, search_range + 1, dtype=np.float64)

    py = np.arange(-half, half + 1, dtype=np.float64)
    px = np.arange(-half, half + 1, dtype=np.float64)
    pyy, pxx = np.meshgrid(py, px, indexing="ij")

    for iy in range(n_y):
        for ix in range(n_x):
            cy0 = int(gy[iy, ix])
            cx0 = int(gx[iy, ix])

            ref = _bilinear_sample(orig, cy0 + pyy, cx0 + pxx)

            best_mse = np.inf
            best_dy = 0.0
            best_dx = 0.0

            for dy_s in search_offsets:
                for dx_s in search_offsets:
                    cand = _bilinear_sample(
                        shifted, cy0 + dy_s + pyy, cx0 + dx_s + pxx
                    )
                    mse = float(np.mean((ref - cand) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_dy = float(dy_s)
                        best_dx = float(dx_s)

            # Subpixel refinement: parabolic interpolation on 3x3 MSE.
            if (
                search_range >= 1
                and -search_range < best_dy < search_range
                and -search_range < best_dx < search_range
            ):
                mse_local = np.zeros((3, 3), dtype=np.float64)
                for r in range(3):
                    for c in range(3):
                        oy = best_dy + (r - 1)
                        ox = best_dx + (c - 1)
                        cand = _bilinear_sample(
                            shifted, cy0 + oy + pyy, cx0 + ox + pxx
                        )
                        mse_local[r, c] = float(np.mean((ref - cand) ** 2))

                denom_y = (
                    mse_local[0, 1] - 2 * mse_local[1, 1] + mse_local[2, 1]
                )
                denom_x = (
                    mse_local[1, 0] - 2 * mse_local[1, 1] + mse_local[1, 2]
                )
                if abs(denom_y) > 1e-12:
                    sub_dy = 0.5 * (mse_local[0, 1] - mse_local[2, 1]) / denom_y
                else:
                    sub_dy = 0.0
                if abs(denom_x) > 1e-12:
                    sub_dx = 0.5 * (mse_local[1, 0] - mse_local[1, 2]) / denom_x
                else:
                    sub_dx = 0.0

                sub_dy = float(np.clip(sub_dy, -1.0, 1.0))
                sub_dx = float(np.clip(sub_dx, -1.0, 1.0))
                best_dy += sub_dy
                best_dx += sub_dx
                best_mse = float(mse_local[1, 1])

            dx[iy, ix] = best_dx
            dy[iy, ix] = best_dy
            mse_field[iy, ix] = best_mse
            valid[iy, ix] = True

    # Ambiguity: mark invalid where MSE is flat (poor match).
    if mse_field.size > 0 and np.any(np.isfinite(mse_field)):
        finite_mse = mse_field[np.isfinite(mse_field)]
        if finite_mse.size > 1:
            mse_median = float(np.median(finite_mse))
            mse_std = float(np.std(finite_mse))
            threshold = mse_median + 3.0 * mse_std
            valid &= mse_field <= threshold

    return gy, gx, dx, dy, valid, mse_field


def plot_motion_vector_field(
    orig_px: np.ndarray,
    shifted_px: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    valid: np.ndarray,
    k: int,
    direction: str,
    output_path: Path,
    scale_px_per_frame: float = 1.0,
    quiver_scale: float = 1.0,
) -> None:
    """Reference image with quiver overlay of estimated motion vectors."""
    fig, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(orig_px, cmap="gray", vmin=0, vmax=1, origin="upper")

    yy_plot, xx_plot = np.meshgrid(
        np.arange(dx.shape[0]), np.arange(dx.shape[1]), indexing="ij"
    )

    dx_plot = np.where(valid, dx, np.nan) * quiver_scale
    dy_plot = np.where(valid, dy, np.nan) * quiver_scale

    axis.quiver(
        xx_plot,
        yy_plot,
        dx_plot,
        dy_plot,
        color="red",
        angles="xy",
        scale_units="xy",
        scale=scale_px_per_frame,
        width=0.006,
        headwidth=5,
        headlength=7,
    )

    axis.set_xlabel("x (patch pixels)")
    axis.set_ylabel("y (patch pixels)")
    axis.set_title(
        f"Motion vector field — component {k}, direction={direction}"
    )
    axis.set_aspect("equal")
    axis.invert_yaxis()
    fig.tight_layout()
    save_figure(fig, output_path)


# ---------------------------------------------------------------------------
# Video trajectories (first layer)
# ---------------------------------------------------------------------------


def load_example_video(
    raw: np.ndarray,
    video_index: int | None,
    seed: int,
) -> np.ndarray:
    """Select one ``(64, 20, 20)`` clip from the raw dataset.

    If ``video_index`` is given, uses that chunk; otherwise samples a random
    chunk via ``sample_clips`` with the provided seed.
    """
    # BSD500: raw is already a rotating clip (T, P, P).
    if raw.ndim == 3:
        return raw.astype(np.float32)

    if video_index is not None:
        video_index = int(video_index)
        if video_index < 0 or video_index >= raw.shape[0]:
            raise ValueError(
                f"video_index={video_index} out of range [0, {raw.shape[0]})."
            )
        clip = raw[video_index]  # (64, 128, 128)
        patch_size = 20
        top = 15
        left = 4
        clip = clip[:, top : top + patch_size, left : left + patch_size]
        return clip.astype(np.float32)

    rng = np.random.default_rng(seed)
    margins = CropMargins(top=15, left=4, right=4, bottom=4)
    clips = sample_clips(raw, 1, 64, 20, rng, margins=margins)[0]
    return clips


def infer_video(
    model: Layer1,
    clip: np.ndarray,
    whitening: Whitening,
    infer_iters: int,
    constant_amplitude: bool = False,
    complex_winding: bool = False,
    fixed_winding: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run layer-1 inference on a clip; return wrapped ``(a, phi)``."""
    clip = np.asarray(clip, dtype=np.float32)
    x = whitening.whiten(clip[None, :, :])  # (1, T, M)
    a, phi = infer_layer1_coefficients(
        model, x, infer_iters, constant_amplitude, complex_winding, fixed_winding
    )
    return a[0].detach().cpu().numpy(), phi[0].detach().cpu().numpy()


def sample_batch_clips(
    raw: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
    margins: CropMargins,
    patch_size: int,
    stills: np.ndarray | None = None,
) -> np.ndarray:
    """Sample a batch of random video clips ``(n, T, P, P)`` from ``raw``.

    For ``natural_movies``, clips are drawn from the 4D ``raw`` array via
    :func:`data.sampling.sample_clips`. For ``bsd500`` without
    ``--sliding-window``, ``raw`` is a single rotating clip, so stills are
    re-loaded from ``--bsd500-root`` and clips are generated at sampling time
    via :func:`data.bsd500_video.sample_bsd500_clips`. For ``bsd500`` with
    ``--sliding-window``, sliding-window videos are generated from the stills
    via :func:`data.sliding_window.sample_sliding_window_videos`.
    """
    n_videos = int(args.n_batch_videos)
    clip_length = int(args.clip_length)

    if args.sliding_window:
        if stills is None:
            stills = load_bsd500_npy_dir(args.bsd500_root)
        bsd500_margins = BSD500CropMargins(
            top=config.CROP_MARGIN_TOP,
            left=config.CROP_MARGIN_LR,
            right=config.CROP_MARGIN_LR,
            bottom=config.CROP_MARGIN_BOTTOM,
        )
        return sample_sliding_window_videos(
            stills,
            n_videos,
            source_patch_size=config.LAYER1_SLIDING_SOURCE_PATCH,
            window_size=patch_size,
            stride=config.LAYER1_SLIDING_STRIDE,
            rng=rng,
            margins=bsd500_margins,
        )

    if args.dataset == "bsd500":
        if stills is None:
            stills = load_bsd500_npy_dir(args.bsd500_root)
        bsd500_margins = BSD500CropMargins(
            top=config.CROP_MARGIN_TOP,
            left=config.CROP_MARGIN_LR,
            right=config.CROP_MARGIN_LR,
            bottom=config.CROP_MARGIN_BOTTOM,
        )
        return sample_bsd500_clips(
            stills,
            n_videos,
            clip_length,
            patch_size,
            rng,
            margins=bsd500_margins,
        )[0]

    # natural_movies: raw has shape (n_chunks, T, H, W).
    return sample_clips(
        raw,
        n_videos,
        clip_length,
        patch_size,
        rng,
        margins=margins,
    )[0]


def _laplacian_pdf(a: np.ndarray, b: float) -> np.ndarray:
    """Half-Laplacian PDF for non-negative amplitudes ``exp(-a/b) / b``."""
    return np.exp(-np.maximum(a, 0.0) / b) / max(b, 1e-12)


def _cauchy_pdf(a: np.ndarray, sigma: float) -> np.ndarray:
    """Half-Cauchy PDF for non-negative amplitudes ``2 / (pi * sigma * (1 + (a/sigma)^2))``.

    Matches the layer-1 Cauchy sparsity penalty ``log(1 + (a/sigma)^2)`` (its
    negative log is proportional to this kernel), normalized over ``a >= 0``.
    """
    sigma = max(sigma, 1e-12)
    a = np.maximum(a, 0.0)
    return 2.0 / (math.pi * sigma * (1.0 + (a / sigma) ** 2))


def plot_amplitude_distribution(
    a: np.ndarray,
    output_path: Path,
    *,
    n_videos: int,
    title: str = "Average layer-1 amplitude distribution",
    sigma_c: float | None = None,
) -> None:
    """Histogram of flattened amplitudes vs. fitted half-Laplacian and half-Cauchy.

    ``a`` is flattened over batch, time and features so the figure shows the
    average amplitude distribution across the whole batch.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        print("Skipping amplitude distribution plot: no finite amplitude samples.")
        return

    total = int(a.size)
    mean = float(a.mean())
    std = float(a.std())
    frac_zero = float((a == 0.0).mean())
    frac_active = float((a > 0.2).mean())
    b_scale = float(config.LAYER1_SIGMA_SP_A)
    if sigma_c is None:
        sigma_c = float(config.LAYER1_SIGMA_SP_A)

    hist_bins = np.linspace(0.0, a.max(), 60)
    hist, bin_edges = np.histogram(a, bins=hist_bins, density=True)
    keep = hist > 0
    hist = hist[keep]
    bin_centers = 0.5 * (bin_edges[:-1][keep] + bin_edges[1:][keep])
    widths = np.diff(bin_edges)[keep]

    xs = np.linspace(0.0, a.max() + 1e-9, 400)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(
        bin_centers,
        hist,
        width=widths * 0.9,
        align="center",
        alpha=0.6,
        color="tab:blue",
        edgecolor="k",
        linewidth=0.4,
        label="empirical",
    )

    if np.isfinite(b_scale) and b_scale > 0:
        axis.plot(
            xs,
            _laplacian_pdf(xs, b_scale),
            color="tab:red",
            linewidth=2,
            label=f"half-Laplacian b={b_scale:.3f}",
        )
    axis.plot(
        xs,
        _cauchy_pdf(xs, sigma_c),
        color="tab:purple",
        ls=":",
        linewidth=2,
        label=f"half-Cauchy sigma_c={sigma_c:.3f}",
    )

    axis.set_xlabel("Amplitude a")
    axis.set_ylabel("Probability density")
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, loc="best")

    stats = (
        f"videos={n_videos}\n"
        f"samples={total:,}\n"
        f"mean={mean:.4f}\n"
        f"std={std:.4f}\n"
        f"frac zero={frac_zero:.3f}\n"
        f"frac active (>0.2)={frac_active:.3f}\n"
        f"Laplacian b={b_scale:.4f}\n"
        f"Cauchy sigma_c={sigma_c:.4f}"
    )
    axis.text(
        0.98,
        0.02,
        stats,
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
    )

    fig.tight_layout()
    save_figure(fig, output_path)


def infer_batch_amplitudes(
    model: Layer1,
    whitening: Whitening,
    clips: np.ndarray,
    device: torch.device,
    n_iters: int,
    constant_amplitude: bool = False,
    complex_winding: bool = False,
    fixed_winding: bool = False,
) -> np.ndarray:
    """Whiten ``clips`` and infer layer-1 amplitudes; return flattened ``a``."""
    x = whitening.whiten(torch.from_numpy(clips.astype(np.float32)))  # (B, T, M)
    x = x.to(device)
    with torch.no_grad():
        a, _ = infer_layer1_coefficients(
            model, x, n_iters, constant_amplitude, complex_winding, fixed_winding
        )
    return a.detach().cpu().numpy().ravel()


def select_trajectory_coefficients(
    a: np.ndarray,
    phi: np.ndarray,
    peaks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n: int,
) -> list[int]:
    """Select active coefficients with orientation/frequency diversity."""
    a = np.asarray(a)
    T, N = a.shape
    n = int(n)
    if n <= 0 or N == 0:
        return []
    n = min(n, N)

    mean_amp = a.mean(axis=0)
    active_fraction = (a > 0.2).mean(axis=0)

    candidates = [
        i for i in range(N) if active_fraction[i] >= 0.25
    ]
    candidates.sort(key=lambda i: -mean_amp[i])

    angles = None
    valid = None
    if peaks is not None:
        _, angles, _, _, valid = peaks
    selected: list[int] = []
    orientation_bins = np.zeros(8, dtype=int)

    for i in candidates:
        if len(selected) >= n:
            break
        if valid is not None and valid[i] and angles is not None and np.isfinite(angles[i]):
            bin_idx = int(angles[i] / (2 * np.pi) * 8) % 8
        else:
            bin_idx = -1
        if bin_idx >= 0 and orientation_bins[bin_idx] >= 2:
            if len(selected) >= n // 2:
                continue
        selected.append(i)
        if bin_idx >= 0:
            orientation_bins[bin_idx] += 1

    if len(selected) < n:
        for i in candidates:
            if i not in selected:
                selected.append(i)
                if len(selected) >= n:
                    break

    return selected


def unwrap_trajectories(
    phi: np.ndarray,
    a: np.ndarray,
    thresh: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap phase along time; mask where amplitude <= thresh."""
    phi = np.asarray(phi)
    a = np.asarray(a)
    phi_unwrapped = np.unwrap(phi, axis=0)
    valid = a > thresh
    phi_masked = np.where(valid, phi_unwrapped, np.nan)
    return phi_masked, valid


def plot_trajectories(
    a: np.ndarray,
    phi: np.ndarray,
    indices: list[int],
    peaks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    output_path: Path,
) -> None:
    """Figure: amplitude / unwrapped phase rows."""
    a = np.asarray(a)
    phi = np.asarray(phi)
    T = a.shape[0]
    frames = np.arange(T)
    angles = None
    valid = None
    if peaks is not None:
        _, angles, _, _, valid = peaks

    n = len(indices)
    if n == 0:
        return

    colors = plt.cm.tab10(np.linspace(0, 1, max(n, 1)))

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax_amp, ax_phase = axes

    for idx, i in enumerate(indices):
        color = colors[idx % len(colors)]
        label = f"{i}"
        if valid is not None and valid[i] and angles is not None and np.isfinite(angles[i]):
            label += f" (θ={angles[i]:.2f})"

        ax_amp.plot(frames, a[:, i], color=color, label=label, linewidth=1.5)

        phase = phi[:, i]
        finite = np.isfinite(phase)
        if np.any(finite):
            # Centre each trajectory at its first active frame so trajectories
            # with different gradients share one readable axis (all start at 0).
            phase = phase - phase[finite][0]
        ax_phase.plot(frames, phase, color=color, label=label, linewidth=1.5)

    ax_amp.set_ylabel("Amplitude")
    ax_amp.set_title("First-layer amplitude trajectories")
    ax_amp.grid(True, alpha=0.3)
    ax_amp.legend(fontsize=8, ncol=2, loc="best")

    ax_phase.set_ylabel("Unwrapped phase (rad, centred at start)")
    ax_phase.set_title("Unwrapped phase trajectories")
    ax_phase.grid(True, alpha=0.3)
    ax_phase.legend(fontsize=8, ncol=2, loc="best")

    ax_phase.set_xlabel("Frame index")

    fig.tight_layout()
    save_figure(fig, output_path)


# ---------------------------------------------------------------------------
# Motion activations
# ---------------------------------------------------------------------------


def infer_motion_activations(
    layer1: Layer1,
    motion_model: MotionModel,
    a: np.ndarray,
    phi: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Infer second-layer motion activations ``w`` using Layer2 conventions.

    Builds wrapped phase differences and activity mask from ``(a, phi)``,
    then infers ``w`` with ``motion_model.infer_lbfgs``.
    """
    a_t = torch.from_numpy(a).to(device, dtype=torch.float32)
    phi_t = torch.from_numpy(phi).to(device, dtype=torch.float32)

    phi_dot = torch.cat(
        (
            phi_t.narrow(-2, 0, 1),
            ops.wrap_phase(
                phi_t.narrow(-2, 1, phi_t.size(-2) - 1)
                - phi_t.narrow(-2, 0, phi_t.size(-2) - 1)
            ),
        ),
        dim=-2,
    )
    base = (a_t[..., 1:, :] > config.LAYER2_MOTION_A_THRESH) & (
        a_t[..., :-1, :] > config.LAYER2_MOTION_A_THRESH
    )
    zeros = a_t.new_zeros((*a_t.shape[:-2], 1, a_t.shape[-1]), dtype=torch.bool)
    active = torch.cat((zeros, base), dim=-2).to(phi_dot.dtype)

    with torch.no_grad():
        w = motion_model.infer_lbfgs(phi_dot, active)
    return w.detach().cpu().numpy()  # (T, L)


def select_activation_components(w: np.ndarray, n: int) -> list[int]:
    """Rank motion components by total activation energy."""
    w = np.asarray(w)
    L = w.shape[1]
    n = int(n)
    if n <= 0 or L == 0:
        return []
    n = min(n, L)
    energy = (w ** 2).sum(axis=0)
    order = np.argsort(-energy)
    return [int(k) for k in order[:n]]


def plot_motion_activations(
    w: np.ndarray,
    indices: list[int],
    ground_truth_omega: float | None,
    output_path: Path,
) -> None:
    """Plot each selected motion component's activation over time."""
    w = np.asarray(w)
    T = w.shape[0]
    frames = np.arange(T)
    n = len(indices)
    if n == 0:
        return

    colors = plt.cm.tab10(np.linspace(0, 1, max(n, 1)))

    fig, axis = plt.subplots(figsize=(10, 4))
    for idx, k in enumerate(indices):
        color = colors[idx % len(colors)]
        axis.plot(frames, w[:, k], color=color, label=f"k={k}", linewidth=1.5)

    if ground_truth_omega is not None:
        axis.axhline(
            ground_truth_omega,
            color="k",
            ls="--",
            label=f"ground truth ω={ground_truth_omega:.3f}",
        )

    axis.set_xlabel("Frame index")
    axis.set_ylabel("Motion activation w[k, t]")
    axis.set_title("Second-layer motion activations over time")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    save_figure(fig, output_path)


def main() -> None:
    args = parse_args()
    if args.n_show <= 0:
        raise SystemExit("--n-show must be positive.")
    if args.n_cols <= 0:
        raise SystemExit("--n-cols must be positive.")
    if args.mosaic_cols < 0:
        raise SystemExit("--mosaic-cols must be non-negative.")
    if args.n_whitened_patches < 0:
        raise SystemExit("--n-whitened-patches must be non-negative.")
    if args.clip_length <= 0:
        raise SystemExit("--clip-length must be positive.")
    if args.infer_iters < 0:
        raise SystemExit("--infer-iters must be non-negative.")
    if args.n_components < 0:
        raise SystemExit("--n-components must be non-negative.")
    if args.n_trajectories < 0:
        raise SystemExit("--n-trajectories must be non-negative.")
    if args.n_batch_videos <= 0:
        raise SystemExit("--n-batch-videos must be positive.")
    if args.quiver_spacing <= 0:
        raise SystemExit("--quiver-spacing must be positive.")
    if args.match_patch <= 0:
        raise SystemExit("--match-patch must be positive.")
    if args.search_range < 0:
        raise SystemExit("--search-range must be non-negative.")

    if args.sliding_window and args.dataset != "bsd500":
        raise SystemExit("--sliding-window requires --dataset bsd500.")

    if args.constant_amplitude and (
        args.all_pairs_amplitude_consistency
        or args.spatial_amplitude_consistency
    ):
        raise SystemExit(
            "--constant-amplitude is mutually exclusive with "
            "--all-pairs-amplitude-consistency and "
            "--spatial-amplitude-consistency."
        )

    if args.complex_winding and (
        args.phase_linearity
        or args.all_pairs_amplitude_consistency
        or args.spatial_amplitude_consistency
        or args.sliding_window
    ):
        raise SystemExit(
            "--complex-winding is mutually exclusive with --phase-linearity, "
            "--all-pairs-amplitude-consistency, "
            "--spatial-amplitude-consistency and --sliding-window."
        )

    if args.fixed_winding and (
        args.complex_winding
        or args.constant_amplitude
        or args.phase_linearity
        or args.all_pairs_amplitude_consistency
        or args.spatial_amplitude_consistency
        or args.sliding_window
    ):
        raise SystemExit(
            "--fixed-winding is mutually exclusive with --complex-winding, "
            "--constant-amplitude, --phase-linearity, "
            "--all-pairs-amplitude-consistency, --spatial-amplitude-consistency "
            "and --sliding-window."
        )

    if args.spatial_amplitude_consistency and not args.sliding_window:
        raise SystemExit("--spatial-amplitude-consistency requires --sliding-window.")

    if args.spatial_amplitude_consistency and args.all_pairs_amplitude_consistency:
        raise SystemExit(
            "--spatial-amplitude-consistency is mutually exclusive with "
            "--all-pairs-amplitude-consistency."
        )

    if args.sliding_window and args.circular_mask:
        raise SystemExit("--sliding-window is incompatible with --circular-mask.")

    checkpoints = args.checkpoints
    basis_path = checkpoints / "A.npy"
    if not basis_path.is_file():
        raise SystemExit(
            f"Could not find {basis_path}. Copy the trained A.npy into "
            f"{checkpoints}."
        )

    args.output.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    whitening_path = find_whitening_path(checkpoints, args.whitening)
    whitening = load_whitening(whitening_path).to(device)
    basis = load_basis(basis_path, whitening.M).to(device)

    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}")
    print(f"Checkpoints: {checkpoints}")
    print(f"Output: {args.output}")
    print(f"Whitening: {whitening_path} (patch={whitening.patch_size}, M={whitening.M})")
    print(f"Basis: {tuple(basis.shape)} complex")

    if whitening.patch_size != config.PATCH_SIZE:
        print(
            f"Warning: whitening patch_size={whitening.patch_size} differs "
            f"from config.PATCH_SIZE={config.PATCH_SIZE}."
        )

    # Inference starts from random coefficients, so seed Torch to keep repeated
    # analyses of the same checkpoint deterministic.
    torch.manual_seed(args.seed)
    model = make_model(
        basis,
        whitening,
        device,
        args.seed,
        constant_amplitude=args.constant_amplitude,
        all_pairs_amplitude_consistency=args.all_pairs_amplitude_consistency,
        lambda_inv=args.lambda_inv,
        spatial_amplitude_consistency=args.spatial_amplitude_consistency,
        lambda_spatial=args.lambda_spatial,
        phase_linearity=args.phase_linearity,
        beta_phi=args.beta_phi,
        complex_winding=args.complex_winding,
        fixed_winding=args.fixed_winding,
        lambda_winding=args.lambda_winding,
        lambda_a=args.lambda_a,
        sparse_prior=args.sparse_prior,
        circular_mask=args.circular_mask,
        mask_radius=args.mask_radius,
    )

    plot_whitening_spectrum(
        whitening,
        args.output / "whitening_spectrum.png",
    )

    dewhiten = whitening.dewhiten_matrix.detach().cpu().numpy()
    dewhitened_flat = dewhiten @ basis.detach().cpu().numpy()
    pixel_shape = (
        whitening.patch_size,
        whitening.patch_size,
        basis.shape[1],
    )
    dewhitened_pixels = dewhitened_flat.reshape(pixel_shape)

    plot_basis_grid(
        dewhitened_pixels,
        args.output / "basis_grid.png",
        n_show=args.n_show,
        n_cols=args.n_cols,
        phase_style="alpha",
    )
    plot_basis_grid(
        dewhitened_pixels,
        args.output / "basis_grid_paper.png",
        n_show=args.n_show,
        n_cols=args.n_cols,
        phase_style="gray",
        title="First-layer complex basis functions (paper style)",
    )
    plot_basis_mosaic(
        dewhitened_pixels,
        args.output / "basis_grid_full_dewhitened.png",
        n_cols=args.mosaic_cols,
        components=("real",),
        title="Dewhitened first-layer basis functions (real part)",
    )

    # ---- Fourier power-spectrum analysis of layer-1 basis functions -------
    fourier_spectra = None
    orientations = None
    frequencies = None
    if not args.no_fourier:
        patch_size = whitening.patch_size
        fourier_spectra = compute_fourier_spectra(
            dewhitened_pixels, patch_size
        )
        plot_basis_fourier_mosaic(
            fourier_spectra,
            args.output / "basis_fourier_mosaic.png",
            n_cols=args.mosaic_cols,
            title="Layer-1 basis functions: Fourier power spectra (dewhitened)",
        )
        orientations, frequencies = compute_tuning_stats(
            fourier_spectra, patch_size
        )
        n_valid_orient = int((~np.isnan(orientations)).sum())
        n_valid_freq = int((~np.isnan(frequencies)).sum())
        print(
            f"Fourier tuning: {n_valid_orient}/{orientations.size} filters "
            f"with valid orientation, {n_valid_freq}/{frequencies.size} with "
            f"valid frequency."
        )
        plot_orientation_histogram(
            orientations,
            args.output / "basis_orientation_histogram.png",
            title="Preferred orientation of layer-1 basis functions",
        )
        plot_frequency_histogram(
            frequencies,
            args.output / "basis_frequency_histogram.png",
            title="Preferred spatial frequency of layer-1 basis functions",
        )

    energy_history = load_energy_history(checkpoints)
    if energy_history is not None:
        plot_layer1_energy(
            energy_history,
            args.output / "layer1_energy_history.png",
        )
    else:
        print("Skipping layer-1 energy plot: no energy history found.")

    # ---- Spatial locations and Fourier peaks (for phase-shift components) --
    locations = basis_spatial_locations(dewhitened_pixels)
    peaks = None
    if fourier_spectra is not None:
        peaks = basis_fourier_peaks(fourier_spectra, whitening.patch_size)
        n_single_peak = int(peaks[4].sum())
        print(
            f"Fourier peaks: {n_single_peak}/{peaks[4].size} filters with a "
            f"single dominant peak."
        )

    # ---- Layer-2 basis and energy figures --------------------------------
    patch_size = whitening.patch_size
    layer1_n_features = int(basis.shape[1])
    b_path = checkpoints / "B.npy"
    d_path = checkpoints / "D.npy"
    stats_path = checkpoints / "loga_stats.npz"

    form_model = None
    motion_model = None
    loga_means = None
    loga_factors = None
    D_np = None

    if b_path.is_file():
        B = _load_real_basis(
            b_path, layer1_n_features, config.LAYER2_K
        ).to(device)
        B_pixels = (
            B.detach().cpu().numpy().reshape(
                patch_size, patch_size, config.LAYER2_K
            )
        )
        form_energy = _load_layer2_energy(
            checkpoints / "layer2_form_last.pt"
        )
        if form_energy is not None:
            plot_layer1_energy(
                form_energy,
                args.output / "layer2_form_energy.png",
            )
        else:
            print("Skipping layer-2 form energy plot: no energy history found.")

        form_config = FormConfig()
        form_model = FormModel(
            n_input_dims=layer1_n_features,
            n_features=config.LAYER2_K,
            config=form_config,
            dtype=torch.float32,
            generator=torch.Generator().manual_seed(args.seed),
        ).to(device)
        form_model.set_basis_(B)
        form_model.eval()

    motion_available = False
    if d_path.is_file() and not args.no_motion:
        D = _load_real_basis(
            d_path, layer1_n_features, config.LAYER2_L
        ).to(device)
        D_pixels = (
            D.detach().cpu().numpy().reshape(
                patch_size, patch_size, config.LAYER2_L
            )
        )
        motion_energy = _load_layer2_energy(
            checkpoints / "layer2_motion_last.pt"
        )
        if motion_energy is not None:
            plot_layer1_energy(
                motion_energy,
                args.output / "layer2_motion_energy.png",
            )
        else:
            print("Skipping layer-2 motion energy plot: no energy history found.")

        motion_config = MotionConfig()
        motion_model = MotionModel(
            n_input_dims=layer1_n_features,
            n_features=config.LAYER2_L,
            config=motion_config,
            dtype=torch.float32,
            generator=torch.Generator().manual_seed(args.seed),
        ).to(device)
        motion_model.set_basis_(D)
        motion_model.eval()
        D_np = D.detach().cpu().numpy()
        motion_available = True
    elif args.no_motion:
        print("Motion analyses disabled via --no-motion.")
    else:
        print("Skipping motion analyses: D.npy not found in checkpoints.")

    if stats_path.is_file():
        stats = np.load(stats_path)
        loga_means = torch.from_numpy(stats["loga_means"]).to(device)
        loga_factors = torch.from_numpy(stats["loga_factors"]).to(device)

    # ---- Dataset resolution ----------------------------------------------
    raw = None
    stills = None
    rng = np.random.default_rng(args.seed)
    if args.dataset == "natural_movies":
        try:
            raw = load_raw_dataset(args.data_root, n_chunks=args.n_chunks)
        except FileNotFoundError as exc:
            print(f"Skipping raw-data analysis: {exc}")
    elif args.dataset == "bsd500":
        try:
            stills = load_bsd500_npy_dir(args.bsd500_root)
        except FileNotFoundError as exc:
            raise SystemExit(
                f"BSD500 npy stills not found: {exc}. Run "
                f"`scripts/convert_bsd500.py` to generate them first."
            )
        bsd500_margins = BSD500CropMargins(
            top=config.CROP_MARGIN_TOP,
            left=config.CROP_MARGIN_LR,
            right=config.CROP_MARGIN_LR,
            bottom=config.CROP_MARGIN_BOTTOM,
        )
        if args.sliding_window:
            if whitening.patch_size != config.LAYER1_SLIDING_WINDOW:
                raise SystemExit(
                    f"--sliding-window requires whitening patch_size="
                    f"{config.LAYER1_SLIDING_WINDOW}, got "
                    f"whitening.patch_size={whitening.patch_size}."
                )
            raw = sample_sliding_window_videos(
                stills,
                1,
                source_patch_size=config.LAYER1_SLIDING_SOURCE_PATCH,
                window_size=config.LAYER1_SLIDING_WINDOW,
                stride=config.LAYER1_SLIDING_STRIDE,
                rng=rng,
                margins=bsd500_margins,
            )[0]
            print(
                f"BSD500 sliding-window clip: shape={raw.shape} "
                f"(static {config.LAYER1_SLIDING_SOURCE_PATCH}x"
                f"{config.LAYER1_SLIDING_SOURCE_PATCH} source patch, "
                f"{config.LAYER1_SLIDING_WINDOW}x{config.LAYER1_SLIDING_WINDOW} "
                f"window, raster-scan order)."
            )
        else:
            raw = sample_bsd500_clips(
                stills,
                1,
                args.clip_length,
                whitening.patch_size,
                rng,
                margins=bsd500_margins,
            )[0]
            print(
                f"BSD500 rotating clip: shape={raw.shape} "
                f"(one 360-degree rotation over {args.clip_length} frames)."
            )

    # ---- Figure 7 left: phase-shift components ---------------------------
    if D_np is not None and motion_available and not args.no_motion:
        comp_dir = args.output / "phase_shift_components"
        comp_dir.mkdir(parents=True, exist_ok=True)
        components = select_motion_components(D_np, args.n_components)

        vec_dir = args.output / "motion_vectors"
        vec_dir.mkdir(parents=True, exist_ok=True)

        reference_image = make_reference_pattern(
            whitening.patch_size, seed=args.seed
        )

        directions = []
        if args.directions in ("both", "positive"):
            directions.append("positive")
        if args.directions in ("both", "negative"):
            directions.append("negative")

        max_abs = float(np.abs(D_np).max())
        if max_abs <= 0:
            max_abs = 1.0
        phase_shift_scale = args.phase_shift_max / max_abs

        for k in components:
            plot_phase_shift_component(
                D_np, k, locations, peaks,
                comp_dir / f"component_{k:03d}.png",
            )
            for direction in directions:
                comp_max = float(np.abs(D_np[:, k]).max())
                if comp_max <= 0:
                    comp_max = 1.0
                s_signed = args.phase_shift_max / comp_max
                if direction == "negative":
                    s_signed = -s_signed
                orig_px, shifted_px = shifted_reconstruction(
                    model,
                    whitening,
                    reference_image,
                    D_np,
                    k,
                    s_signed,
                    infer_iters=args.infer_iters,
                    constant_amplitude=args.constant_amplitude,
                    complex_winding=args.complex_winding,
                    fixed_winding=args.fixed_winding,
                )
                gy, gx, dx, dy, valid, mse = estimate_displacement_field(
                    orig_px,
                    shifted_px,
                    spacing=args.quiver_spacing,
                    match_patch=args.match_patch,
                    search_range=args.search_range,
                )
                plot_motion_vector_field(
                    orig_px,
                    shifted_px,
                    dx,
                    dy,
                    valid,
                    k,
                    direction,
                    vec_dir / f"component_{k:03d}_{direction}.png",
                    quiver_scale=args.quiver_scale,
                )

    # ---- Raw-data analysis --------------------------------------
    if raw is None:
        return

    margins = CropMargins(
        top=config.CROP_MARGIN_TOP,
        left=config.CROP_MARGIN_LR,
        right=config.CROP_MARGIN_LR,
        bottom=config.CROP_MARGIN_BOTTOM,
    )

    # ---- Amplitude distribution over a batch of random videos --------------
    # Always produced when data is available (flag removed; the amplitude
    # distribution is core output, not optional).
    patch_size = int(whitening.patch_size)
    try:
        batch_clips = sample_batch_clips(
            raw,
            args,
            rng,
            margins,
            patch_size,
            stills=stills,
        )
    except FileNotFoundError as exc:
        print(f"Skipping amplitude distribution: {exc}")
        batch_clips = None
    if batch_clips is not None:
        print(
            f"Amplitude distribution: inferring {args.n_batch_videos} random "
            f"videos (clip_length={args.clip_length}, patch={patch_size})..."
        )
        a_batch = infer_batch_amplitudes(
            model,
            whitening,
            batch_clips,
            device,
            args.infer_iters,
            args.constant_amplitude,
            args.complex_winding,
            args.fixed_winding,
        )
        plot_amplitude_distribution(
            a_batch,
            args.output / "amplitude_distribution.png",
            n_videos=args.n_batch_videos,
            title="Average layer-1 amplitude distribution",
        )
        print(
            f"Saved {args.output / 'amplitude_distribution.png'} "
            f"({a_batch.size:,} amplitude samples)."
        )

    is_natural_movies = args.dataset == "natural_movies"

    if raw is not None:
        if is_natural_movies:
            plot_whitening_patches(
                raw,
                whitening,
                args.output / "whitening_patches.png",
                args.n_whitened_patches,
                rng,
                margins,
            )

            if args.clip_length > raw.shape[1]:
                print(
                    f"Skipping reconstruction: clip length {args.clip_length} exceeds "
                    f"the {raw.shape[1]} frames per chunk."
                )
                return

            clip = sample_clips(
                raw,
                1,
                args.clip_length,
                whitening.patch_size,
                rng,
                margins=margins,
            )[0]
        else:
            # BSD500: raw is already a rotating clip (T, P, P).
            clip = raw

        x = whitening.whiten(torch.from_numpy(clip))
        a, phi = infer_layer1_coefficients(
            model, x, args.infer_iters, args.constant_amplitude,
            args.complex_winding, args.fixed_winding,
        )
        reconstruction = reconstruct(model, x, a, phi)

        x_np = x.detach().cpu().numpy()
        reconstruction_np = reconstruction.detach().cpu().numpy()
        mse = float(np.mean((x_np - reconstruction_np) ** 2))
        mean_amplitude = float(a.mean())
        active_fraction = float((a > 0.2).sum()) / a.numel()

        print(f"Layer-1-only MSE (whitened space): {mse:.4f}")
        print(
            f"Mean amplitude: {mean_amplitude:.4f}, fraction active (a > 0.2): "
            f"{active_fraction:.3f}"
        )

        original_video = (
            whitening.dewhiten(x).detach().cpu().numpy()
        )
        reconstruction_video = (
            whitening.dewhiten(reconstruction).detach().cpu().numpy()
        )
        save_reconstruction_gif(
            original_video,
            reconstruction_video,
            args.output / "reconstruction_layer1_only.gif",
            left_title="Original",
            right_title="Layer-1-only reconstruction",
        )

        # ---- Figure 7 right / trajectories / activations -----------------
        video_index_display = (
            args.video_index if args.video_index is not None else "random"
        )

        # Video trajectories (first layer).
        if args.n_trajectories > 0:
            video_clip = load_example_video(
                raw, args.video_index, args.seed
            )
            a_vid, phi_vid = infer_video(
                model, video_clip, whitening, args.infer_iters,
                args.constant_amplitude, args.complex_winding,
                args.fixed_winding,
            )
            phi_unwrapped, _ = unwrap_trajectories(phi_vid, a_vid)
            indices = select_trajectory_coefficients(
                a_vid, phi_vid, peaks, args.n_trajectories
            )

            traj_dir = args.output / "phase_trajectories"
            traj_dir.mkdir(parents=True, exist_ok=True)
            plot_trajectories(
                a_vid,
                phi_unwrapped,
                indices,
                peaks,
                traj_dir / f"video_{video_index_display}.png",
            )

            # Population heatmap: amplitude for all coefficients across time.
            heat_dir = traj_dir
            fig_hm, ax_hm = plt.subplots(figsize=(10, 4))
            im = ax_hm.imshow(
                a_vid.T,
                aspect="auto",
                origin="lower",
                cmap="viridis",
                vmin=0,
                vmax=float(np.percentile(a_vid, 99)),
            )
            ax_hm.set_xlabel("Frame index")
            ax_hm.set_ylabel("Layer-1 coefficient")
            ax_hm.set_title("Population amplitude across time")
            fig_hm.colorbar(im, ax=ax_hm, label="Amplitude")
            fig_hm.tight_layout()
            save_figure(fig_hm, heat_dir / f"video_{video_index_display}_heatmap.png")

        # Motion activations (second layer).
        if motion_available:
            # Re-infer on the trajectory clip for consistency.
            a_vid, phi_vid = infer_video(
                model, video_clip if args.n_trajectories > 0 else load_example_video(raw, args.video_index, args.seed),
                whitening,
                args.infer_iters,
                args.constant_amplitude, args.complex_winding,
                args.fixed_winding,
            )
            w = infer_motion_activations(
                model, motion_model, a_vid, phi_vid, device
            )

            act_dir = args.output / "motion_activations"
            act_dir.mkdir(parents=True, exist_ok=True)
            act_indices = select_activation_components(w, args.n_components)

            ground_truth_omega = 2.0 * math.pi / 64.0
            plot_motion_activations(
                w,
                act_indices,
                ground_truth_omega,
                act_dir / "activations.png",
            )

            for k in act_indices:
                fig_k, ax_k = plt.subplots(figsize=(6, 3))
                ax_k.plot(
                    np.arange(w.shape[0]),
                    w[:, k],
                    color="tab:blue",
                    linewidth=1.5,
                )
                ax_k.axhline(0, color="k", ls=":", linewidth=0.8)
                ax_k.set_xlabel("Frame index")
                ax_k.set_ylabel(f"w[{k}, t]")
                ax_k.set_title(f"Motion component {k} activation")
                ax_k.grid(True, alpha=0.3)
                fig_k.tight_layout()
                save_figure(fig_k, act_dir / f"component_{k:03d}.png")

        # ---- Full two-layer reconstruction ---------------------------------
        if (
            form_model is not None
            and motion_model is not None
            and loga_means is not None
            and loga_factors is not None
        ):
            x_hat = reconstruct_two_layer(
                model,
                form_model,
                motion_model,
                loga_means,
                loga_factors,
                x,
                a,
                phi,
            )

            x_np = x.detach().cpu().numpy()
            x_hat_np = x_hat.detach().cpu().numpy()
            mse = float(np.mean((x_np - x_hat_np) ** 2))
            print(f"Two-layer MSE (whitened space): {mse:.4f}")

            original_video = (
                whitening.dewhiten(x).detach().cpu().numpy()
            )
            reconstruction_video = (
                whitening.dewhiten(x_hat).detach().cpu().numpy()
            )
            save_reconstruction_gif(
                original_video,
                reconstruction_video,
                args.output / "reconstruction_two_layer.gif",
                left_title="Original",
                right_title="Two-layer reconstruction",
            )


if __name__ == "__main__":
    main()
