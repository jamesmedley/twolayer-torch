"""Layer-1 rotation-phase generalisation analysis.

Tests whether learned layer-1 basis functions generalise image rotation as a
phase shift: for sampled BSD500 rotating-image videos, amplitudes should stay
constant while phase changes linearly with rotation angle.

Run from the ``twolayer-torch`` directory:

    python -m analysis.rotation_phase

Inputs:
- ``analysis/checkpoints/A.npy`` (shape ``(M, 1, N)`` complex64)
- ``analysis/checkpoints/whitening_patch*.npz``
- BSD500 npy stills (``--bsd500-root``, default ``config.BSD500_NPY_DIR``)

Outputs: figures to ``--output`` (default ``analysis/output``), optional
``--save-results`` ``.npz`` with per-basis regression results.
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
        description="Analyse layer-1 phase response to image rotation.",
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
        help="Frames per rotating video (full 360 degrees over the clip).",
    )
    parser.add_argument(
        "--circular-mask",
        action="store_true",
        default=True,
        help="Apply a circular mask to sampled patches (matches training).",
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
        "--top-k",
        type=int,
        default=8,
        help="Number of top basis functions (by |r|) to plot as trajectories.",
    )
    parser.add_argument(
        "--angle-bins",
        type=int,
        default=12,
        help="Number of angle bins for the population derivative curve.",
    )
    parser.add_argument(
        "--amp-thresh",
        type=float,
        default=None,
        help="Amplitude threshold for treating a coefficient as active "
        "(default: config.LAYER2_MOTION_A_THRESH=0.2).",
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
        help="Save per-basis regression results to output/rotation_phase_results.npz.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_videos <= 0:
        raise SystemExit("--n-videos must be positive.")
    if args.clip_length <= 0:
        raise SystemExit("--clip-length must be positive.")
    if args.infer_iters < 0:
        raise SystemExit("--infer-iters must be non-negative.")
    if args.top_k < 0:
        raise SystemExit("--top-k must be non-negative.")
    if args.angle_bins <= 0:
        raise SystemExit("--angle-bins must be positive.")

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
    step_deg = 360.0 / args.clip_length
    theta = np.arange(args.clip_length, dtype=np.float64) * step_deg

    x = whitening.whiten(torch.from_numpy(clips.astype(np.float32)))
    x = x.to(device)

    with torch.no_grad():
        a, phi = model.infer_lbfgs(x, n_iters=args.infer_iters)
    a = a.detach().cpu().numpy()
    phi = phi.detach().cpu().numpy()

    amp_thresh = (
        config.LAYER2_MOTION_A_THRESH if args.amp_thresh is None else args.amp_thresh
    )

    phi_unwrapped = np.unwrap(phi, axis=1)

    X = np.tile(theta, B)
    Y = phi_unwrapped.reshape(B * T, n_features)

    x_mean = float(X.mean())
    xc = X - x_mean
    xc_dot_xc = float(xc @ xc)

    slopes = np.zeros(n_features, dtype=np.float64)
    intercepts = np.zeros(n_features, dtype=np.float64)
    rs = np.zeros(n_features, dtype=np.float64)
    r_squareds = np.zeros(n_features, dtype=np.float64)

    y_means = Y.mean(axis=0)
    yc = Y - y_means[None, :]
    yc_dot_yc = (yc * yc).sum(axis=0)
    xc_dot_yc = xc @ yc

    for i in range(n_features):
        denom = xc_dot_xc
        if denom <= 1e-12:
            slopes[i] = 0.0
            intercepts[i] = y_means[i]
            rs[i] = 0.0
            r_squareds[i] = 0.0
            continue
        slope = float(xc_dot_yc[i] / denom)
        intercept = float(y_means[i] - slope * x_mean)
        slopes[i] = slope
        intercepts[i] = intercept
        denom_r = math.sqrt(max(denom * yc_dot_yc[i], 1e-12))
        r = float(xc_dot_yc[i] / denom_r) if denom_r > 0 else 0.0
        rs[i] = r
        r_squareds[i] = r * r

    active = a > amp_thresh
    amp_cv = np.full((B, n_features), np.nan, dtype=np.float64)
    for b in range(B):
        for i in range(n_features):
            ab = a[b, :, i]
            act = active[b, :, i]
            if act.sum() >= 2:
                amp_cv[b, i] = float(ab[act].std() / max(ab[act].mean(), 1e-12))

    dphi = np.diff(phi_unwrapped, axis=1)
    deriv = dphi / step_deg

    act_interval = active[:, :-1, :] & active[:, 1:, :]

    bin_edges = np.linspace(0.0, 360.0, args.angle_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    theta_start = np.tile(theta[:-1], B)
    deriv_flat = deriv.reshape(B * (T - 1), n_features)
    act_flat = act_interval.reshape(B * (T - 1), n_features)

    deriv_binned = np.full((args.angle_bins, n_features), np.nan, dtype=np.float64)
    for bi in range(args.angle_bins):
        lo = bin_edges[bi]
        hi = bin_edges[bi + 1]
        if bi == args.angle_bins - 1:
            in_bin = (theta_start >= lo) & (theta_start <= hi)
        else:
            in_bin = (theta_start >= lo) & (theta_start < hi)
        if not np.any(in_bin):
            continue
        for i in range(n_features):
            vals = deriv_flat[in_bin, i][act_flat[in_bin, i]]
            if vals.size > 0:
                deriv_binned[bi, i] = float(vals.mean())

    deriv_mean = np.nanmean(deriv_binned, axis=1)
    deriv_std = np.nanstd(deriv_binned, axis=1)

    top_k = min(max(int(args.top_k), 0), n_features)
    top_order = np.argsort(-np.abs(rs))

    print(f"\nInferred {B} videos x {T} frames, {n_features} basis functions.")
    print(f"Amplitude threshold for activity: {amp_thresh}")
    n_fit = int(np.isfinite(r_squareds).sum())
    print(f"Per-basis regression (phi vs rotation angle):")
    print(f"  Basis functions with fit: {n_fit}/{n_features}")
    if top_k > 0:
        print(f"  Top {top_k} by |r|:")
        for rank in range(top_k):
            i = int(top_order[rank])
            print(
                f"    rank {rank + 1}: basis={i:4d}  "
                f"slope={slopes[i]:+.4f} rad/deg  "
                f"r={rs[i]:+.3f}  R^2={r_squareds[i]:.3f}  "
                f"intercept={intercepts[i]:+.3f}"
            )
    print(
        f"  Amplitude constancy (std/mean over active frames): "
        f"median={np.nanmedian(amp_cv):.3f}, "
        f"mean={np.nanmean(amp_cv):.3f}"
    )
    print(
        f"  Population mean |d(phi)/dtheta| over angle: "
        f"{float(np.nanmean(np.abs(deriv_mean))):.4f} rad/degree"
    )

    _plot_r_histogram(rs, args.output / "rotation_phase_r_histogram.png")
    _plot_slope_histogram(slopes, args.output / "rotation_phase_slope_histogram.png")
    _plot_r_squared_histogram(
        r_squareds, args.output / "rotation_phase_r_squared_histogram.png"
    )
    _plot_amplitude_constancy(
        amp_cv, args.output / "rotation_phase_amplitude_constancy.png"
    )
    _plot_derivative_vs_angle(
        bin_centers,
        deriv_mean,
        deriv_std,
        args.output / "rotation_phase_derivative_vs_angle.png",
    )
    if top_k > 0:
        _plot_top_trajectories(
            phi_unwrapped,
            a,
            theta,
            top_order,
            top_k,
            slopes,
            intercepts,
            rs,
            args.output / "rotation_phase_top_trajectories.png",
        )

    if args.save_results:
        out_npz = args.output / "rotation_phase_results.npz"
        np.savez(
            out_npz,
            slopes=slopes,
            intercepts=intercepts,
            rs=rs,
            r_squareds=r_squareds,
            amp_cv=amp_cv,
            bin_centers=bin_centers,
            deriv_mean=deriv_mean,
            deriv_std=deriv_std,
            theta=theta,
            step_deg=np.array([step_deg]),
            n_videos=np.array([B]),
            clip_length=np.array([T]),
            patch_size=np.array([patch_size]),
        )
        print(f"Saved results to {out_npz}")

    print(f"\nAll figures written to {args.output}")


def _plot_r_histogram(rs: np.ndarray, output_path: Path) -> None:
    values = rs[np.isfinite(rs)]
    if values.size == 0:
        print("Skipping r histogram: no finite data.")
        return
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(values, bins=36, range=(-1.0, 1.0), edgecolor="black", alpha=0.7)
    axis.axvline(0, color="k", ls=":", linewidth=0.8)
    axis.set_xlabel("Pearson r (phase vs rotation angle)")
    axis.set_ylabel("Number of basis functions")
    axis.set_title("Phase-rotation correlation across layer-1 basis functions")
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_slope_histogram(slopes: np.ndarray, output_path: Path) -> None:
    values = slopes[np.isfinite(slopes)]
    if values.size == 0:
        print("Skipping slope histogram: no finite data.")
        return
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(values, bins=36, edgecolor="black", alpha=0.7)
    axis.axvline(0, color="k", ls=":", linewidth=0.8)
    axis.set_xlabel("Slope (rad per degree of rotation)")
    axis.set_ylabel("Number of basis functions")
    axis.set_title("Phase-rotation slope across layer-1 basis functions")
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_r_squared_histogram(r_squareds: np.ndarray, output_path: Path) -> None:
    values = r_squareds[np.isfinite(r_squareds)]
    if values.size == 0:
        print("Skipping R^2 histogram: no finite data.")
        return
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(values, bins=36, range=(0.0, 1.0), edgecolor="black", alpha=0.7)
    axis.set_xlabel("R^2 (phase vs rotation angle)")
    axis.set_ylabel("Number of basis functions")
    axis.set_title("Phase-rotation R^2 across layer-1 basis functions")
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_amplitude_constancy(amp_cv: np.ndarray, output_path: Path) -> None:
    values = amp_cv[np.isfinite(amp_cv)]
    if values.size == 0:
        print("Skipping amplitude constancy plot: no finite data.")
        return
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(values, bins=40, edgecolor="black", alpha=0.7, log=True)
    axis.set_xlabel(
        "std(amplitude) / mean(amplitude) over frames "
        "(per video, per basis)"
    )
    axis.set_ylabel("Count (log)")
    axis.set_title("Amplitude constancy across rotating videos")
    axis.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_derivative_vs_angle(
    bin_centers: np.ndarray,
    deriv_mean: np.ndarray,
    deriv_std: np.ndarray,
    output_path: Path,
) -> None:
    valid = np.isfinite(deriv_mean)
    if not np.any(valid):
        print("Skipping derivative plot: no finite data.")
        return
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.errorbar(
        bin_centers[valid],
        deriv_mean[valid],
        yerr=deriv_std[valid],
        fmt="-o",
        color="tab:blue",
        ecolor="gray",
        alpha=0.7,
        capsize=3,
        markersize=4,
    )
    axis.axhline(0, color="k", ls=":", linewidth=0.8)
    axis.set_xlabel("Rotation angle (degrees)")
    axis.set_ylabel("Mean d(phase)/d(theta) (rad/degree)")
    axis.set_title(
        "Population-average phase derivative vs rotation angle "
        "(flat => phase-shift generalisation)"
    )
    axis.set_xlim(0, 360)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output_path)


def _plot_top_trajectories(
    phi_unwrapped: np.ndarray,
    a: np.ndarray,
    theta: np.ndarray,
    top_order: np.ndarray,
    top_k: int,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    rs: np.ndarray,
    output_path: Path,
) -> None:
    B, T, N = phi_unwrapped.shape
    n = min(top_k, N)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.2 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for rank in range(n):
        i = int(top_order[rank])
        ax = axes[rank]
        for b in range(B):
            ax.plot(
                theta,
                phi_unwrapped[b, :, i],
                color="tab:blue",
                alpha=0.35,
                linewidth=1.0,
            )
        mean_traj = phi_unwrapped[:, :, i].mean(axis=0)
        ax.plot(
            theta,
            mean_traj,
            color="tab:red",
            linewidth=2.0,
            label="mean across videos",
        )
        fit = slopes[i] * theta + intercepts[i]
        ax.plot(
            theta,
            fit,
            color="tab:green",
            ls="--",
            linewidth=1.8,
            label=f"fit: slope={slopes[i]:+.3f}, r={rs[i]:+.3f}",
        )
        ax.set_ylabel(f"Basis {i}\nunwrapped phase (rad)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    axes[-1].set_xlabel("Rotation angle (degrees)")
    fig.suptitle(
        f"Top {n} basis functions by |r|: unwrapped phase vs rotation angle"
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_figure(fig, output_path)


if __name__ == "__main__":
    main()
