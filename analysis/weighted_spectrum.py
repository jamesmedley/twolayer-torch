"""Layer-1 amplitude-weighted power-spectrum analysis.

For sampled BSD500 rotating videos, infer layer-1 amplitudes per basis
function, then form an amplitude-weighted sum of the basis functions' linear
Fourier power spectra. Investigate whether this weighted sum spans the full
frequency spectrum, how it compares to the average power spectrum of the input
(masked) images, and whether it is stable across rotation.

Run from the ``twolayer-torch`` directory:

    python -m analysis.weighted_spectrum
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from analysis.analyse import (
    find_whitening_path,
    load_basis,
    load_whitening,
    make_model,
    resolve_device,
    save_figure,
)
from data.bsd500_io import load_bsd500_npy_dir
from data.bsd500_video import (
    BSD500CropMargins,
    make_circular_mask,
    sample_bsd500_clips,
)
from models.layer1 import Layer1


def parse_args() -> argparse.Namespace:
    analysis_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Analyse amplitude-weighted power spectra of layer-1 basis functions.",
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
        help="Directory for generated PNG files.",
    )
    parser.add_argument(
        "--bsd500-root",
        type=Path,
        default=config.BSD500_NPY_DIR,
        help="Directory containing BSD500 .npy stills.",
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
        "--n-videos",
        type=int,
        default=32,
        help="Number of randomly sampled rotating videos.",
    )
    parser.add_argument(
        "--clip-length",
        type=int,
        default=config.CLIP_LENGTH,
        help="Frames per rotating video.",
    )
    parser.add_argument(
        "--circular-mask",
        action="store_true",
        default=True,
        help="Apply a circular mask to sampled patches and reference images.",
    )
    parser.add_argument(
        "--no-circular-mask",
        action="store_false",
        dest="circular_mask",
        help="Disable the circular mask.",
    )
    parser.add_argument(
        "--mask-radius",
        type=float,
        default=config.LAYER1_MASK_RADIUS,
        help="Radius of the circular mask in pixels.",
    )
    parser.add_argument(
        "--infer-iters",
        type=int,
        default=config.LAYER1_INFER_ITERS,
        help="Layer-1 inference iterations.",
    )
    parser.add_argument(
        "--weight-mode",
        type=str,
        default="amplitude",
        choices=("amplitude", "amplitude_squared", "normalized_amplitude"),
        help="How to weight basis power spectra by inferred amplitudes.",
    )
    parser.add_argument(
        "--coverage-eps",
        type=float,
        default=1e-3,
        help="Relative threshold for spectral coverage fraction.",
    )
    parser.add_argument(
        "--n-radial-bins",
        type=int,
        default=32,
        help="Number of radial bins for the radial power profile.",
    )
    parser.add_argument(
        "--n-orientation-bins",
        type=int,
        default=36,
        help="Number of orientation bins for the angular power profile.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help="Random seed for sampling and inference initialisation.",
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save combined spectrum and metrics to "
        "output/weighted_spectrum_results.npz.",
    )
    return parser.parse_args()


def linear_power_spectra(pixels: np.ndarray) -> np.ndarray:
    """Linear power spectra |F|^2 with Hann window + fftshift.

    Accepts (H, W), (H, W, N) or (B, H, W). Leading batch dims are flattened.
    Returns spectra with DC shifted to the centre:
      (H, W)        -> (H, W)
      (H, W, N)     -> (H, W, N)
      (B, H, W)     -> (B, H, W)   (one spectrum per frame)
    Complex input is supported (imaginary part retained for the FFT).
    """
    pixels = np.asarray(pixels)

    def _spectrum_2d(img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        hann_1d = np.hanning(h)
        window = np.outer(hann_1d, hann_1d)
        f = np.fft.fft2(img * window)
        f = np.fft.fftshift(f)
        return np.abs(f) ** 2

    if pixels.ndim == 2:
        return _spectrum_2d(pixels)
    if pixels.ndim == 3:
        height, width, n_filters = pixels.shape
        spectra = np.empty((height, width, n_filters), dtype=np.float64)
        for i in range(n_filters):
            spectra[:, :, i] = _spectrum_2d(pixels[:, :, i])
        return spectra
    if pixels.ndim == 4:
        # (B, T, H, W) -> flatten to (B*T, H, W), one spectrum per frame.
        b, t, h, w = pixels.shape
        flat = pixels.reshape(b * t, h, w)
        out = np.empty((b * t, h, w), dtype=np.float64)
        for i in range(b * t):
            out[i] = _spectrum_2d(flat[i])
        return out
    raise ValueError(
        f"pixels must have shape (H, W), (H, W, N) or (B, H, W), "
        f"got {pixels.shape}."
    )


def radial_profile(
    spectrum: np.ndarray, n_bins: int, patch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power profile.

    Returns ``(radii, mean_power)`` with ``radii`` in cycles/pixel.
    """
    height, width = spectrum.shape
    cy, cx = height // 2, width // 2
    yy, xx = np.ogrid[:height, :width]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_radius = float(radius.max())
    bin_edges = np.linspace(0.0, max_radius, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_idx = np.digitize(radius.ravel(), bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    flat = spectrum.ravel()
    power = np.bincount(bin_idx, weights=flat, minlength=n_bins)
    count = np.bincount(bin_idx, minlength=n_bins)
    mean_power = np.where(count > 0, power / np.maximum(count, 1), np.nan)
    radii = bin_centers / float(patch_size)
    return radii, mean_power


def orientation_profile(
    spectrum: np.ndarray, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Angularly averaged power profile.

    Returns ``(angles, mean_power)`` with angles in radians [0, 2*pi).
    """
    height, width = spectrum.shape
    cy, cx = height // 2, width // 2
    yy, xx = np.ogrid[:height, :width]
    dy = yy - cy
    dx = xx - cx
    angle = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    bin_edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_idx = np.digitize(angle.ravel(), bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    flat = spectrum.ravel()
    power = np.bincount(bin_idx, weights=flat, minlength=n_bins)
    count = np.bincount(bin_idx, minlength=n_bins)
    mean_power = np.where(count > 0, power / np.maximum(count, 1), np.nan)
    return bin_centers, mean_power


def _normalize(v: np.ndarray) -> np.ndarray:
    m = float(np.nanmax(v))
    return v / m if m > 0 else v


def main() -> None:
    args = parse_args()
    if args.n_videos <= 0:
        raise SystemExit("--n-videos must be positive.")
    if args.clip_length <= 0:
        raise SystemExit("--clip-length must be positive.")
    if args.infer_iters < 0:
        raise SystemExit("--infer-iters must be non-negative.")
    if args.coverage_eps <= 0:
        raise SystemExit("--coverage-eps must be positive.")
    if args.n_radial_bins <= 0:
        raise SystemExit("--n-radial-bins must be positive.")
    if args.n_orientation_bins <= 0:
        raise SystemExit("--n-orientation-bins must be positive.")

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

    torch.manual_seed(args.seed)
    model = make_model(basis, whitening, device, args.seed)
    model.eval()

    patch_size = whitening.patch_size
    n_features = int(basis.shape[1])

    try:
        images = load_bsd500_npy_dir(args.bsd500_root)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"BSD500 npy stills not found: {exc}. Run "
            f"`scripts/convert_bsd500.py` to generate them first."
        )

    mask = None
    if args.circular_mask:
        mask = make_circular_mask(patch_size, args.mask_radius)

    rng = np.random.default_rng(args.seed)

    print(
        f"Device: {device}\n"
        f"Checkpoints: {checkpoints}\n"
        f"Whitening: {whitening_path} (patch={whitening.patch_size}, M={whitening.M})\n"
        f"Basis: {tuple(basis.shape)} complex, N={n_features}\n"
        f"Dataset: BSD500 stills ({images.shape[0]} images)\n"
        f"Output: {args.output}"
    )

    print(
        f"Sampling {args.n_videos} rotating videos "
        f"(clip_length={args.clip_length}, patch={patch_size})..."
    )
    clips = sample_bsd500_clips(
        images,
        args.n_videos,
        args.clip_length,
        patch_size,
        rng,
        margins=BSD500CropMargins(),
        enlarged_patch_size=None,
        mask=mask,
        supersample_factor=config.BSD500_SUPER_SAMPLE_FACTOR,
    )

    B, T, P, _ = clips.shape

    # Whiten and infer amplitudes (keep only a).
    x = whitening.whiten(torch.from_numpy(clips.astype(np.float32)))
    x = x.to(device)
    with torch.no_grad():
        a, _ = model.infer_lbfgs(x, n_iters=args.infer_iters)
    a = a.detach().cpu().numpy()  # (B, T, N)

    # Dewhitened basis pixels -> (P, P, N).
    dewhiten = whitening.dewhiten_matrix.detach().cpu().numpy()
    basis_np = basis.detach().cpu().numpy()  # (M, N) complex
    dewhitened_flat = dewhiten @ basis_np  # (P*P, N) complex
    dewhitened_pixels = dewhitened_flat.reshape(P, P, n_features)

    # Linear power spectra of basis functions -> (P, P, N).
    basis_power = linear_power_spectra(dewhitened_pixels)
    power_flat = basis_power.reshape(P * P, n_features)  # (P*P, N)

    # Per-frame combined spectrum: S_t = sum_n w[t,n] * power[:,:,n].
    a_flat = a.reshape(B * T, n_features)  # (B*T, N)
    if args.weight_mode == "amplitude_squared":
        weights = a_flat ** 2
    elif args.weight_mode == "normalized_amplitude":
        denom = a_flat.sum(axis=1, keepdims=True)
        weights = np.where(
            denom > 0, a_flat / np.maximum(denom, 1e-12), 0.0
        )
    else:  # "amplitude"
        weights = a_flat

    combined_flat = weights @ power_flat.T  # (B*T, P*P)
    combined_frames = combined_flat.reshape(B, T, P, P)

    combined_mean = combined_frames.mean(axis=(0, 1))  # (P, P)
    combined_std = combined_frames.std(axis=(0, 1))  # (P, P)

    # Reference spectrum: average linear power of masked input images (raw clips).
    # clips has shape (B, T, P, P); linear_power_spectra flattens to (B*T, P, P).
    reference_power = linear_power_spectra(clips.astype(np.float64))  # (B*T, P, P)
    reference_mean = reference_power.mean(axis=0)  # (P, P)

    # ---- Metrics ----
    cy, cx = P // 2, P // 2
    yy, xx = np.ogrid[:P, :P]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    non_dc = radius > 0.5
    max_combined = float(combined_mean.max())
    coverage = (
        float((combined_mean[non_dc] > args.coverage_eps * max_combined).mean())
        if max_combined > 0
        else 0.0
    )

    # Log-log Pearson correlation between combined and data spectra (non-DC).
    c = combined_mean[non_dc].astype(np.float64)
    d = reference_mean[non_dc].astype(np.float64)
    c_log = np.log(np.maximum(c, 1e-12))
    d_log = np.log(np.maximum(d, 1e-12))
    c_c = c_log - c_log.mean()
    d_c = d_log - d_log.mean()
    denom_r = math.sqrt((c_c * c_c).sum() * (d_c * d_c).sum())
    ll_corr = float((c_c * d_c).sum() / denom_r) if denom_r > 0 else 0.0

    # Radial profiles.
    radii_r, radial_combined = radial_profile(
        combined_mean, args.n_radial_bins, P
    )
    _, radial_data = radial_profile(reference_mean, args.n_radial_bins, P)
    radii_safe = np.maximum(radii_r, 1e-3)
    radial_one_over_f = 1.0 / (radii_safe ** 2)

    # Orientation profile.
    angles, orient_combined = orientation_profile(
        combined_mean, args.n_orientation_bins
    )
    _, orient_data = orientation_profile(reference_mean, args.n_orientation_bins)

    # Cumulative energy curve of combined spectrum.
    flat_combined = np.sort(combined_mean.ravel())[::-1]
    cum_energy = np.cumsum(flat_combined) / (flat_combined.sum() + 1e-12)

    # Per-frame statistics across rotation (std across videos per frame).
    std_across_videos = combined_frames.std(axis=0)  # (T, P, P)
    std_curve = std_across_videos.mean(axis=(1, 2))  # (T,)
    mean_curve = combined_frames.mean(axis=(0, 2, 3))  # (T,)

    print(f"\nInferred {B} videos x {T} frames, {n_features} basis functions.")
    print(f"Weight mode: {args.weight_mode}")
    print(
        f"Spectral coverage (non-DC bins > {args.coverage_eps} x max): {coverage:.4f}"
    )
    print(f"Log-log correlation (combined vs data): {ll_corr:+.4f}")
    print(
        f"Combined spectrum: max={combined_mean.max():.4g}, "
        f"mean={combined_mean.mean():.4g}"
    )
    print(
        f"Reference data spectrum: max={reference_mean.max():.4g}, "
        f"mean={reference_mean.mean():.4g}"
    )

    # ---- Figures ----
    _plot_spectrum_2d(
        combined_mean,
        args.output / "weighted_spectrum_combined.png",
        title="Amplitude-weighted combined power spectrum",
    )
    _plot_spectrum_2d(
        reference_mean,
        args.output / "weighted_spectrum_data.png",
        title="Average power spectrum of masked input images",
    )
    ratio = combined_mean / (reference_mean + 1e-12)
    _plot_ratio_2d(
        ratio,
        args.output / "weighted_spectrum_ratio.png",
        title="Ratio: combined spectrum / data spectrum",
    )
    _plot_radial_profile(
        radii_r,
        _normalize(radial_combined),
        _normalize(radial_data),
        _normalize(radial_one_over_f),
        args.output / "weighted_spectrum_radial.png",
    )
    _plot_orientation_profile(
        angles,
        _normalize(orient_combined),
        _normalize(orient_data),
        args.output / "weighted_spectrum_orientation.png",
    )
    _plot_cumulative_energy(
        cum_energy,
        args.output / "weighted_spectrum_cumulative_energy.png",
    )
    _plot_std_curve(
        np.arange(T),
        mean_curve,
        std_curve,
        args.output / "weighted_spectrum_std_curve.png",
    )
    _plot_std_map(
        combined_std,
        args.output / "weighted_spectrum_std_map.png",
        title="Per-frame std of combined spectrum across rotation",
    )

    if args.save_results:
        out_npz = args.output / "weighted_spectrum_results.npz"
        np.savez(
            out_npz,
            combined_mean=combined_mean,
            combined_std=combined_std,
            reference_mean=reference_mean,
            ratio=ratio,
            radii=radii_r,
            radial_combined=radial_combined,
            radial_data=radial_data,
            angles=angles,
            orient_combined=orient_combined,
            orient_data=orient_data,
            cum_energy=cum_energy,
            std_curve=std_curve,
            mean_curve=mean_curve,
            coverage=np.array([coverage]),
            ll_corr=np.array([ll_corr]),
            patch_size=np.array([P]),
            n_videos=np.array([B]),
            clip_length=np.array([T]),
            weight_mode=np.array([args.weight_mode], dtype="U32"),
        )
        print(f"Saved results to {out_npz}")

    print(f"\nAll figures written to {args.output}")


# ----- Figure helpers -----

def _plot_spectrum_2d(
    spectrum: np.ndarray, output_path: Path, *, title: str
) -> None:
    spectrum = np.asarray(spectrum, dtype=np.float64)
    log_spec = np.log1p(spectrum)
    fig, axis = plt.subplots(figsize=(5, 5))
    im = axis.imshow(
        log_spec,
        cmap="magma",
        origin="lower",
        interpolation="nearest",
    )
    axis.set_title(title)
    axis.axis("off")
    fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04, label="log1p(power)")
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_ratio_2d(
    ratio: np.ndarray, output_path: Path, *, title: str
) -> None:
    ratio = np.asarray(ratio, dtype=np.float64)
    log_ratio = np.log10(np.maximum(ratio, 1e-6))
    vmax = float(np.nanpercentile(np.abs(log_ratio), 98))
    if vmax <= 0:
        vmax = 1.0
    fig, axis = plt.subplots(figsize=(5, 5))
    im = axis.imshow(
        log_ratio,
        cmap="RdBu_r",
        origin="lower",
        interpolation="nearest",
        vmin=-vmax,
        vmax=vmax,
    )
    axis.set_title(title)
    axis.axis("off")
    fig.colorbar(
        im, ax=axis, fraction=0.046, pad=0.04, label="log10(combined / data)"
    )
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_radial_profile(
    radii: np.ndarray,
    radial_combined: np.ndarray,
    radial_data: np.ndarray,
    radial_one_over_f: np.ndarray,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(
        radii, radial_combined, color="tab:blue",
        label="combined (amplitude-weighted)",
    )
    axis.plot(
        radii, radial_data, color="tab:orange",
        label="data (masked input)", alpha=0.8,
    )
    axis.plot(
        radii, radial_one_over_f, color="tab:green", ls="--",
        label="1/f^2 reference",
    )
    axis.set_xlabel("Spatial frequency (cycles/pixel)")
    axis.set_ylabel("Normalized power")
    axis.set_title("Radial power profile")
    axis.set_xlim(0, radii.max())
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, loc="best")
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_orientation_profile(
    angles: np.ndarray,
    orient_combined: np.ndarray,
    orient_data: np.ndarray,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(
        angles, orient_combined, color="tab:blue",
        label="combined (amplitude-weighted)",
    )
    axis.plot(
        angles, orient_data, color="tab:orange",
        label="data (masked input)", alpha=0.8,
    )
    axis.set_xlabel("Orientation (radians)")
    axis.set_ylabel("Normalized power")
    axis.set_title("Orientation power profile")
    axis.set_xlim(0, 2 * np.pi)
    axis.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    axis.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"])
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, loc="best")
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_cumulative_energy(cum_energy: np.ndarray, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(
        np.arange(1, len(cum_energy) + 1), cum_energy, color="tab:blue",
    )
    axis.set_xlabel("Fourier bin (ranked by power, desc)")
    axis.set_ylabel("Cumulative fraction of total power")
    axis.set_title("Cumulative energy curve (combined spectrum)")
    axis.set_ylim(0, 1)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_std_curve(
    frames: np.ndarray, mean_curve: np.ndarray, std_curve: np.ndarray, output_path: Path
) -> None:
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(frames, mean_curve, color="tab:blue", label="mean power")
    axis.fill_between(
        frames,
        mean_curve - std_curve,
        mean_curve + std_curve,
        color="tab:blue",
        alpha=0.25,
        label="±1 std across videos",
    )
    axis.set_xlabel("Frame index")
    axis.set_ylabel("Mean spatial power")
    axis.set_title("Combined spectrum power across frames (rotation stability)")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, loc="best")
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_std_map(std_map: np.ndarray, output_path: Path, *, title: str) -> None:
    std_map = np.asarray(std_map, dtype=np.float64)
    fig, axis = plt.subplots(figsize=(5, 5))
    im = axis.imshow(
        np.log1p(std_map),
        cmap="magma",
        origin="lower",
        interpolation="nearest",
    )
    axis.set_title(title)
    axis.axis("off")
    fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04, label="log1p(std)")
    fig.tight_layout()
    save_figure(fig, output_path)


if __name__ == "__main__":
    main()
