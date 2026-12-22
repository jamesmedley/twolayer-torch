"""Train the first-layer complex basis on whitened natural-movie clips.

Run from the ``twolayer-torch`` directory:

    python train_layer1.py

The raw chunks are expected in ``twolayer-torch/natural-movies``. Whitening is
learned from the current dataset on every run. Trained basis functions and
training state are written to ``twolayer-torch/output``.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import torch

import config
from data import (
    BSD500ClipStream,
    BSD500CropMargins,
    CropMargins,
    Layer1ClipStream,
    PrefetchStream,
    WhiteningParams,
    make_circular_mask,
    bsd500_to_whitening_input,
    learn_whitening,
    load_bsd500_npy_dir,
    load_raw_dataset,
    raster_discontinuity_mask,
    SlidingWindowStream,
    get_window_positions,
)
from models.layer1 import Layer1, Layer1Config, fixed_winding_assignment
from models import ops
from models.ops import build_overlap_laplacian, winding_energy


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the layer-1 complex basis.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=config.DATA_ROOT,
        help="Directory containing vid075-chunks/chunkN or chunkN files.",
    )
    parser.add_argument(
        "--gaussian-noise",
        action="store_true",
        default=False,
        help="Sample pure iid Gaussian noise images instead of BSD500 stills "
        "for layer-1 training. The same rotation+mask pipeline is applied to "
        "the noise images. Default off.",
    )
    parser.add_argument(
        "--gaussian-noise-pool-size",
        type=int,
        default=config.LAYER1_GAUSSIAN_NOISE_POOL_SIZE,
        help="Number of noise images pre-generated for the noise pool "
        "(BSD500 stills are not loaded when --gaussian-noise is set). "
        f"Default {config.LAYER1_GAUSSIAN_NOISE_POOL_SIZE}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUT_DIR,
        help="Directory for A.npy, whitening, and training state.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Torch device. 'auto' uses CUDA when available.",
    )
    parser.add_argument(
        "--total-iters",
        type=int,
        default=config.LAYER1_TOTAL_ITERS,
        help="Total number of basis-update iterations (one batch, one update per iteration).",
    )
    parser.add_argument(
        "--anneal-iters",
        type=int,
        default=config.LAYER1_ANNEAL_ITERS,
        help="Number of additional iterations at the reduced step target.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.LAYER1_BATCH_SIZE,
        help="Clips per basis update; one basis update per batch.",
    )
    parser.add_argument(
        "--infer-iters",
        type=int,
        default=config.LAYER1_LBFGS_ITERS,
        help="Max L-BFGS iterations per inference call.",
    )
    parser.add_argument(
        "--clip-length",
        type=int,
        default=config.CLIP_LENGTH,
        help="Frames per sampled clip.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=config.PATCH_SIZE,
        help="Spatial patch size for clips and whitening.",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=config.LAYER1_ETA,
        help="Initial basis learning rate.",
    )
    parser.add_argument(
        "--eta-target",
        type=float,
        default=config.LAYER1_ETA_TARGET,
        help="Maximum basis-step target for the adaptive schedule.",
    )
    parser.add_argument(
        "--anneal-factor",
        type=float,
        default=config.LAYER1_ETA_ANNEAL_FACTOR,
        help="Multiplier applied to eta-target during annealing.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help="Random seed for data sampling and basis initialisation.",
    )
    parser.add_argument(
        "--all-pairs-amplitude-consistency",
        action="store_true",
        help="Replace the adjacent-frame amplitude slowness penalty with the "
        "all-pairs amplitude consistency (within-video amplitude variance) "
        "penalty, weighted by --lambda-inv (Experiment 1). Default off: "
        "existing slowness behaviour is unchanged.",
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
        "--sliding-window",
        action="store_true",
        default=False,
        help="Train on BSD500-derived sliding-window videos (static 64x64 "
        "source patch, 32x32 window, stride 1, raster-scan order, 1089 "
        "frames/video) instead of rotating videos. Requires --patch-size 32. "
        "Incompatible with --gaussian-noise and --circular-mask. Default off.",
    )
    parser.add_argument(
        "--spatial-amplitude-consistency",
        action="store_true",
        default=False,
        help="Use the pixel-overlap-weighted spatial amplitude consistency "
        "penalty instead of the adjacent-frame slowness penalty. Couples the "
        "amplitudes of two sliding windows in proportion to their shared pixel "
        "fraction (spatial, symmetric; no temporal/raster dependence). Requires "
        "--sliding-window. Mutually exclusive with "
        "--all-pairs-amplitude-consistency and --local-amplitude-consistency. "
        "Default off: existing slowness behaviour is unchanged.",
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
        "--phase-linearity",
        action="store_true",
        default=False,
        help="Enable the phase-linearity prior Sl_phi on the Layer 1 "
        "coefficients, weighted by --beta-phi. Default off: existing "
        "behaviour is unchanged.",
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
        "--constant-amplitude",
        action="store_true",
        default=False,
        help="Infer one shared amplitude per video (constant across frames) "
        "with time-dependent phase, instead of per-frame amplitudes. Only "
        "sparsity and phase-linearity penalties apply; amplitude consistency "
        "penalties are disallowed in this mode.",
    )
    parser.add_argument(
        "--complex-winding",
        action="store_true",
        default=False,
        help="Enable the complex winding energy (normalised projection loss) "
        "operating directly on complex coefficients. Runs independently of the "
        "amplitude-sparsity penalty, which is controlled by --lambda-a and "
        "--sparse-prior. Mutually exclusive with --phase-linearity, "
        "--all-pairs-amplitude-consistency, --spatial-amplitude-consistency "
        "and --sliding-window. Compatible with --circular-mask. Default off.",
    )
    parser.add_argument(
        "--fixed-winding",
        action="store_true",
        default=False,
        help="Use the fixed-winding constant-amplitude latent model: one "
        "complex coefficient per video and basis function with a prescribed "
        "fixed temporal winding number per basis function. The energy contains "
        "only reconstruction error and amplitude sparsity; no winding, "
        "slowness or phase-linearity penalties are applied. Mutually exclusive "
        "with --complex-winding, --constant-amplitude, --phase-linearity, "
        "--all-pairs-amplitude-consistency, --spatial-amplitude-consistency "
        "and --sliding-window. Compatible with --circular-mask. Default off.",
    )
    parser.add_argument(
        "--lambda-winding",
        type=float,
        default=config.LAYER1_LAMBDA_WINDING,
        help="Weight lambda_winding for the normalised winding prior relative "
        "to reconstruction. Independent of the amplitude-sparsity weight "
        "--lambda-a. Only applies when --complex-winding is set "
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
        help="Apply a circular spatial mask to training data and basis "
        "functions (BSD500 only). Restricts training to a rotation-symmetric "
        "domain to remove boundary artefacts from rotated square patches.",
    )
    parser.add_argument(
        "--mask-radius",
        type=float,
        default=config.LAYER1_MASK_RADIUS,
        help="Radius of the circular mask in pixels (default 15 for a "
        "32x32 patch). Only applies with --circular-mask.",
    )
    parser.add_argument(
        "--enlarged-patch-size",
        type=int,
        default=None,
        help="Size of the enlarged patch extracted before rotation. If set "
        "and larger than --patch-size, an enlarged patch is rotated about its "
        "centre and the central --patch-size region is cropped. Defaults to "
        "patch_size + MASK_PADDING when --circular-mask is set; otherwise "
        "disabled.",
    )
    parser.add_argument(
        "--num-patches",
        type=int,
        default=None,
        help="Patches used to learn whitening (default: notebook value).",
    )
    parser.add_argument(
        "--n-chunks",
        type=int,
        default=None,
        help="Optional limit on raw chunks, useful for smoke tests.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=config.LAYER1_LOG_EVERY,
        help="Log every N updates within an epoch.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=config.LAYER1_SAVE_EVERY,
        help="Save every N epochs; the final epoch is always saved.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint directory, layer1_last.pt, or A.npy to resume from.",
    )
    parser.add_argument(
        "--init-a",
        type=Path,
        default=None,
        help="Initialise only the basis from an A.npy file.",
    )
    return parser.parse_args()


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA was requested but torch.cuda.is_available() is False."
        )
    return torch.device(name)


def _load_basis(model: Layer1, path: str | Path) -> None:
    basis = torch.from_numpy(np.load(path)).to(model.A_real.device)
    model.set_basis_(basis)


def _resolve_resume_path(path: Path) -> Path:
    if not path.is_dir():
        return path

    state_path = path / "layer1_last.pt"
    if state_path.exists():
        return state_path

    basis_path = path / "A.npy"
    if basis_path.exists():
        return basis_path

    raise FileNotFoundError(
        f"{path} contains neither layer1_last.pt nor A.npy."
    )


def _save_checkpoint(
    output_dir: Path,
    model: Layer1,
    eta: float,
    next_iter_index: int,
    energy_history: list[tuple[float, float, float, float, float, float]],
    data_rng: np.random.Generator,
    layer_config: Layer1Config,
    whitening,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    basis = model.A.detach().cpu().numpy().reshape(
        model.n_input_dims, 1, model.n_features
    )
    np.save(output_dir / "A.npy", basis.astype(np.complex64, copy=False))

    state = {
        "model_state": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "eta": float(eta),
        "next_iter_index": int(next_iter_index),
        "energy_history": list(energy_history),
        "config": dataclasses.asdict(layer_config),
        "whitening_settings": np.asarray(whitening.settings),
        "n_input_dims": int(model.n_input_dims),
        "n_features": int(model.n_features),
        "fixed_winding_k": fixed_winding_assignment(
            model.n_features, layer_config.winding_K
        ),
        "data_rng_state": data_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
    }
    torch.save(state, output_dir / "layer1_last.pt")
    np.save(
        output_dir / "layer1_energy.npy",
        np.asarray(energy_history, dtype=np.float64),
    )

def main() -> None:
    args = _parse_args()
    if args.total_iters <= 0:
        raise SystemExit("--total-iters must be positive.")
    if args.anneal_iters < 0:
        raise SystemExit("--anneal-iters must be non-negative.")
    if args.log_every <= 0:
        raise SystemExit("--log-every must be positive.")
    if args.save_every < 0:
        raise SystemExit("--save-every must be non-negative.")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive.")
    if args.gaussian_noise_pool_size <= 0:
        raise SystemExit("--gaussian-noise-pool-size must be positive.")
    if args.init_a is not None and args.resume is not None:
        raise SystemExit("Use only one of --init-a and --resume.")

    # Sliding-window mode constraints.
    if args.sliding_window and args.patch_size != config.LAYER1_SLIDING_WINDOW:
        raise SystemExit(
            f"--sliding-window requires --patch-size {config.LAYER1_SLIDING_WINDOW}."
        )
    if args.sliding_window and args.gaussian_noise:
        raise SystemExit("--sliding-window is incompatible with --gaussian-noise.")
    if args.sliding_window and args.circular_mask:
        raise SystemExit("--sliding-window is incompatible with --circular-mask.")
    if args.spatial_amplitude_consistency and not args.sliding_window:
        raise SystemExit("--spatial-amplitude-consistency requires --sliding-window.")
    if args.spatial_amplitude_consistency and args.all_pairs_amplitude_consistency:
        raise SystemExit(
            "--spatial-amplitude-consistency is mutually exclusive with "
            "--all-pairs-amplitude-consistency; "
            "set only one amplitude regularisation mode."
        )

    if args.complex_winding and (
        args.phase_linearity
        or args.all_pairs_amplitude_consistency
        or args.spatial_amplitude_consistency
        or args.sliding_window
    ):
        raise SystemExit(
            "--complex-winding is mutually exclusive with --phase-linearity, "
            "--all-pairs-amplitude-consistency, --spatial-amplitude-consistency "
            "and --sliding-window; set only one amplitude/phase regularisation mode."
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
            "and --sliding-window; set only one energy/latent formulation."
        )

    if args.constant_amplitude and (
        args.all_pairs_amplitude_consistency
        or args.spatial_amplitude_consistency
    ):
        raise SystemExit(
            "--constant-amplitude is mutually exclusive with "
            "--all-pairs-amplitude-consistency and "
            "--spatial-amplitude-consistency; "
            "shared video-level amplitudes are incompatible with "
            "within-video amplitude consistency penalties."
        )

    torch.manual_seed(args.seed)
    data_rng = np.random.default_rng(args.seed)
    device = _resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Data root: {args.data_root}")
    print(f"Output directory: {args.output_dir}")

    # Auto-detect data source: BSD500 npy stills (rotation at sampling time)
    # vs natural-movies chunk binaries (pre-baked video).
    data_root = Path(args.data_root)
    npy_files = sorted(data_root.glob("*.npy"))
    chunk_dir = data_root / "vid075-chunks"
    has_chunks = chunk_dir.is_dir() and any(
        p.is_file() for p in chunk_dir.iterdir()
    )

    # Circular mask operators (BSD500 only); None/1.0 for the natural-movies path.
    w_mask = None
    b_mask = None
    mask_sum = 1.0

    if args.gaussian_noise or (npy_files and not has_chunks):
        # BSD500 stills: rotation applied at sampling time via BSD500ClipStream.
        if args.gaussian_noise:
            print(
                f"Gaussian-noise mode: generating pool of {args.gaussian_noise_pool_size} "
                f"noise images ({config.BSD500_IMAGE_SIZE}x{config.BSD500_IMAGE_SIZE})."
            )
            images = data_rng.standard_normal(
                (
                    args.gaussian_noise_pool_size,
                    config.BSD500_IMAGE_SIZE,
                    config.BSD500_IMAGE_SIZE,
                )
            ).astype(np.float32)
        else:
            print(f"Detected BSD500 npy stills in {data_root} ({len(npy_files)} images).")
            images = load_bsd500_npy_dir(data_root)
        raw = bsd500_to_whitening_input(images)
        margins = BSD500CropMargins(
            top=config.CROP_MARGIN_TOP,
            left=config.CROP_MARGIN_LR,
            right=config.CROP_MARGIN_LR,
            bottom=config.CROP_MARGIN_BOTTOM,
        )

        mask_np = None
        if args.circular_mask:
            mask_np = make_circular_mask(args.patch_size, args.mask_radius)

        whitening = learn_whitening(
            raw,
            args.patch_size,
            params=WhiteningParams(),
            num_patches=args.num_patches,
            rng=data_rng,
            margins=margins,
            mask=mask_np,
        )
        whitening.save_npz(
            args.output_dir / f"whitening_patch{args.patch_size}.npz"
        )
        whitening.to(device)

        # Build whitening-space mask operators for the circular mask.
        w_mask = None
        b_mask = None
        enlarged_patch_size = args.enlarged_patch_size
        if args.circular_mask:
            m_flat = mask_np.reshape(-1).astype(np.float64)
            if enlarged_patch_size is None:
                enlarged_patch_size = (
                    args.patch_size + config.LAYER1_MASK_PADDING
                )
            m_t = torch.from_numpy(m_flat).to(
                device=whitening.image_mean.device,
                dtype=whitening.image_mean.dtype,
            )
            D = whitening.dewhiten_matrix  # (P^2, M)
            W = whitening.whiten_matrix    # (M, P^2)
            # w_mask = D^T @ diag(m) @ W^T  -> masked residual in whitened space
            w_mask = (D.T * m_t[None, :]) @ W.T
            # b_mask = W @ diag(m) @ D      -> constrain basis in whitened space
            b_mask = (W * m_t[None, :]) @ D

        if args.sliding_window:
            stream = SlidingWindowStream(
                images,
                whitening,
                source_patch_size=config.LAYER1_SLIDING_SOURCE_PATCH,
                window_size=config.LAYER1_SLIDING_WINDOW,
                stride=config.LAYER1_SLIDING_STRIDE,
                batch_size=args.batch_size,
                margins=margins,
                seed=args.seed,
                image_size=config.BSD500_IMAGE_SIZE,
            )
        else:
            stream = BSD500ClipStream(
                images,
                whitening,
                clip_length=args.clip_length,
                patch_size=args.patch_size,
                batch_size=args.batch_size,
                margins=margins,
                seed=args.seed,
                image_size=config.BSD500_IMAGE_SIZE,
                enlarged_patch_size=enlarged_patch_size,
                mask=mask_np,
            )
    elif has_chunks:
        # Natural-movies chunks: pre-baked video, rotation already baked in.
        print(f"Detected natural-movie chunks in {chunk_dir}.")
        raw = load_raw_dataset(args.data_root, n_chunks=args.n_chunks)
        margins = CropMargins(
            top=config.CROP_MARGIN_TOP,
            left=config.CROP_MARGIN_LR,
            right=config.CROP_MARGIN_LR,
            bottom=config.CROP_MARGIN_BOTTOM,
        )
        whitening = learn_whitening(
            raw,
            args.patch_size,
            params=WhiteningParams(),
            num_patches=args.num_patches,
            rng=data_rng,
            margins=margins,
        )
        whitening.save_npz(
            args.output_dir / f"whitening_patch{args.patch_size}.npz"
        )
        whitening.to(device)

        stream = Layer1ClipStream(
            raw,
            whitening,
            clip_length=args.clip_length,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            margins=margins,
            seed=args.seed,
        )
    else:
        raise SystemExit(
            f"No valid data source found in {args.data_root}. "
            "Expected either .npy stills (BSD500) or vid075-chunks/ (natural movies)."
        )

    layer_config = Layer1Config(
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
        winding_K=config.LAYER1_WINDING_K,
    )
    model = Layer1(
        n_input_dims=whitening.M,
        config=layer_config,
        noise_weights=whitening.I_noise_factors,
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(args.seed),
        w_mask=w_mask,
        mask_sum=mask_sum,
    ).to(device)

    # Sliding-window adjacent-frame slowness: mask the 32 raster-scan
    # discontinuities per 1089-frame video so they are not penalised.
    if (
        args.sliding_window
        and not args.all_pairs_amplitude_consistency
    ):
        discontinuity_mask = raster_discontinuity_mask(
            config.LAYER1_SLIDING_FRAMES,
            scanline=config.LAYER1_SLIDING_SCANLINE,
        )
        model.set_temporal_mask(
            torch.from_numpy(discontinuity_mask).to(
                device=device, dtype=torch.bool
            )
        )

    # Sliding-window spatial amplitude consistency: build the pixel-overlap
    # Laplacian from the 33x33 window geometry once and register it on the model.
    if args.spatial_amplitude_consistency:
        positions = get_window_positions(
            source_patch_size=config.LAYER1_SLIDING_SOURCE_PATCH,
            window_size=config.LAYER1_SLIDING_WINDOW,
            stride=config.LAYER1_SLIDING_STRIDE,
        )
        laplacian, normalisation = build_overlap_laplacian(
            positions,
            window_size=config.LAYER1_SLIDING_WINDOW,
        )
        model.set_spatial_laplacian(
            torch.from_numpy(laplacian).to(device=device, dtype=torch.float32),
            normalisation,
        )

    eta = float(args.eta)
    start_iter = 0
    energy_history: list[tuple[float, float, float, float, float, float]] = []

    if args.init_a is not None:
        _load_basis(model, args.init_a)
        print(f"Initialised basis from {args.init_a}")

    if args.resume is not None:
        resume_path = _resolve_resume_path(args.resume)
        if resume_path.suffix.lower() == ".npy":
            _load_basis(model, resume_path)
            print(f"Initialised basis from {resume_path}")
        else:
            state = torch.load(
                resume_path,
                map_location="cpu",
                weights_only=False,
            )
            state_dict = dict(state["model_state"])
            # The noise weights belong to the current whitening, not the old
            # checkpoint, because whitening is always re-learned.
            state_dict.pop("noise_weights", None)
            model.load_state_dict(state_dict, strict=False)
            model.noise_weights.copy_(
                whitening.I_noise_factors.to(model.noise_weights.device)
            )

            eta = float(state.get("eta", eta))
            start_iter = int(state.get("next_iter_index", 0))
            energy_history = list(state.get("energy_history", []))
            if "data_rng_state" in state:
                data_rng.bit_generator.state = state["data_rng_state"]
            if "torch_rng_state" in state:
                torch.set_rng_state(state["torch_rng_state"])
            print(
                f"Resumed from {resume_path} at iteration {start_iter} "
                f"(eta={eta:.3e})."
            )

    phases = [(args.total_iters, args.eta_target)]
    if args.anneal_iters > 0:
        phases.append(
            (args.anneal_iters, args.eta_target * args.anneal_factor)
        )

    iter_schedule: list[tuple[int, float]] = []
    for phase_index, (n_iters, target) in enumerate(phases):
        for _ in range(max(0, n_iters)):
            iter_schedule.append((phase_index, target))

    if not iter_schedule:
        raise SystemExit("No training iterations configured.")

    start_iter = min(start_iter, len(iter_schedule))
    if start_iter == len(iter_schedule):
        print("Checkpoint already covers the full training schedule.")
        return

    print(
        f"Training M={whitening.M} inputs with {model.n_features} basis "
        f"functions: {args.batch_size} clips per iteration, "
        f"{len(iter_schedule)} iterations."
    )
    if args.all_pairs_amplitude_consistency:
        print(
            f"Amplitude consistency mode: all-pairs variance penalty, "
            f"lambda_inv={args.lambda_inv}."
        )
    elif args.spatial_amplitude_consistency:
        print(
            f"Amplitude consistency mode: pixel-overlap-weighted spatial, "
            f"lambda_spatial={args.lambda_spatial}."
        )
    elif args.constant_amplitude:
        print(
            "Constant-amplitude mode: shared per-video amplitude, "
            "sparsity + phase-linearity only (no amplitude slowness)."
        )
    elif args.sliding_window:
        print(
            f"Amplitude slowness mode: adjacent-frame penalty on sliding "
            f"videos (raster-scan discontinuities masked), "
            f"beta_a={config.LAYER1_BETA_A}."
        )
    elif args.complex_winding:
        # Message printed below; skip the default slowness line.
        pass
    elif args.fixed_winding:
        print(
            "Fixed-winding mode: one complex coefficient per video and basis "
            "function, fixed temporal winding, reconstruction + amplitude "
            "sparsity only."
        )
    else:
        print(f"Amplitude slowness mode: adjacent-frame penalty, beta_a={config.LAYER1_BETA_A}.")

    if args.phase_linearity:
        print(
            f"Phase-linearity prior: enabled, beta_phi={args.beta_phi}."
        )

    if args.complex_winding:
        print(
            f"Complex winding prior: enabled, lambda_winding={args.lambda_winding}, "
            f"K={config.LAYER1_WINDING_K}."
        )

    if args.fixed_winding:
        k = fixed_winding_assignment(model.n_features, config.LAYER1_WINDING_K)
        counts = {int(k_val): int((np.array(k) == k_val).sum()) for k_val in config.LAYER1_WINDING_K}
        print(
            f"Fixed-winding energy: enabled, lambda_a={args.lambda_a}, "
            f"sparse_prior={args.sparse_prior}, sigma={config.LAYER1_SIGMA_SP_A}."
        )
        print(
            f"Fixed-winding assignment: N={model.n_features}, K={len(config.LAYER1_WINDING_K)}, "
            f"per-k counts={counts}."
        )

    if args.circular_mask:
        print(
            f"Circular mask: radius={args.mask_radius}px, "
            f"enlarged_patch={enlarged_patch_size}, mask_sum={mask_sum:.1f}."
        )

    start_time = time.perf_counter()

    # Per-term coefficient multipliers, used to recover raw term values for
    # logging (energy_history keeps the coefficient-multiplied values).
    lambda_a = layer_config.lambda_a
    phase_enabled = layer_config.phase_linearity
    beta_phi = layer_config.beta_phi
    if layer_config.all_pairs_amplitude_consistency:
        amplitude_coeff = layer_config.lambda_inv
    elif layer_config.spatial_amplitude_consistency:
        amplitude_coeff = (
            layer_config.lambda_spatial / float(model.spatial_normalisation)
        )
    else:
        amplitude_coeff = layer_config.beta_a

    prefetcher = PrefetchStream(stream)
    prefetcher.prefetch(args.batch_size)

    # Running-window accumulators for logging (reset every log_every iters).
    window_energies: list[float] = []
    window_recon_sum = 0.0
    window_sparse_sum = 0.0
    window_amplitude_sum = 0.0
    window_phase_sum = 0.0
    # Per-term coefficient-gradient magnitudes w.r.t. z (raw, unweighted) and
    # after applying their respective hyperparameters, plus basis gradient.
    window_grad_recon_sum = 0.0
    window_grad_sparse_sum = 0.0
    window_grad_wind_sum = 0.0
    window_grad_sparse_weighted_sum = 0.0
    window_grad_wind_weighted_sum = 0.0
    window_grad_A_sum = 0.0
    window_grad_count = 0
    window_clip_count = 0

    # Running-window winding accumulators (reset every save_every iters).
    window_wind_total_sum = 0.0
    window_wind_clip_count = 0
    window_wind_k_hist = np.zeros(len(config.LAYER1_WINDING_K), dtype=np.int64)

    for iter_index, (phase_index, target) in enumerate(iter_schedule):
        if iter_index < start_iter:
            continue

        x = prefetcher.fetch()
        n_in_batch = x.shape[0]
        T = x.shape[1]

        if iter_index + 1 < len(iter_schedule):
            prefetcher.prefetch(args.batch_size)

        # One batched inference for the whole batch, with the batch-start
        # basis. Coefficients are inferred once and then reused for every
        # clip in the batch.
        if layer_config.complex_winding:
            a, phi, z = model.infer_lbfgs_complex(
                x, n_iters=args.infer_iters
            )
        elif layer_config.fixed_winding:
            c = model.infer_lbfgs_fixed_winding(
                x, n_iters=args.infer_iters
            )
            z = model._generate_z(c, T)
            a = c.abs()
            phi = torch.angle(c)
        elif args.constant_amplitude:
            a, phi = model.infer_lbfgs_constant_amplitude(
                x, n_iters=args.infer_iters
            )
            z = None
        else:
            a, phi = model.infer_lbfgs(x, n_iters=args.infer_iters)
            z = None

        # Per-clip energies at the batch-start basis (before any update),
        # for logging only. Each entry is
        # (total_weighted, recon_raw, sparse_raw, amplitude_raw, phase_raw)
        # per clip-frame. Only the total is coefficient-weighted; every
        # component is stored raw (before term coefficients) so downstream
        # analysis can plot unweighted term scales.
        with torch.no_grad():
            if layer_config.complex_winding:
                terms = model._terms_complex(x, z)
                # per-clip reconstruction energy
                if model.w_mask is not None:
                    masked_residual = terms.residual @ model.w_mask
                    e_recon_per_clip = (
                        0.5
                        * (terms.weighted_residual * masked_residual).sum(
                            dim=(1, 2)
                        )
                        / T
                    )
                else:
                    e_recon_per_clip = (
                        0.5
                        * (terms.weighted_residual * terms.residual).sum(
                            dim=(1, 2)
                        )
                        / T
                    )
                # per-clip winding energy (batched, single call), raw (unweighted)
                V, k_values = model._winding_templates(T)
                wind = winding_energy(z, V, k_values=k_values)
                e_wind_raw_per_clip = wind["E_wind_per_clip"] / T
                # per-clip independent amplitude sparsity on a = |z|, raw (unweighted)
                if layer_config.sparse_prior == "cauchy":
                    sparse_pen = ops.cauchy_penalty(
                        z.abs(), layer_config.sigma_sp_a
                    )
                else:
                    sparse_pen = ops.laplace_penalty(
                        z.abs(), layer_config.sigma_sp_a
                    )
                e_sparse_raw_per_clip = sparse_pen.sum(dim=(1, 2)) / T
                e_sparse_per_clip = e_sparse_raw_per_clip
                e_amplitude_per_clip = x.new_zeros(n_in_batch)
                e_phase_per_clip = x.new_zeros(n_in_batch)
                e_total_per_clip = (
                    e_recon_per_clip
                    + layer_config.lambda_winding * e_wind_raw_per_clip
                    + layer_config.lambda_a * e_sparse_raw_per_clip
                )
            elif layer_config.fixed_winding:
                terms = model._terms_fixed_winding(x, c)
                # per-clip reconstruction energy
                if model.w_mask is not None:
                    masked_residual = terms.residual @ model.w_mask
                    e_recon_per_clip = (
                        0.5
                        * (terms.weighted_residual * masked_residual).sum(
                            dim=(1, 2)
                        )
                        / T
                    )
                else:
                    e_recon_per_clip = (
                        0.5
                        * (terms.weighted_residual * terms.residual).sum(
                            dim=(1, 2)
                        )
                        / T
                    )
                # per-clip amplitude sparsity on |c|, raw (unweighted). One
                # coefficient per video; the energy scales by T so the
                # per-clip-frame value equals the per-video sum over j.
                if layer_config.sparse_prior == "cauchy":
                    sparse_pen = ops.cauchy_penalty(
                        c.abs(), layer_config.sigma_sp_a
                    )
                else:
                    sparse_pen = ops.laplace_penalty(
                        c.abs(), layer_config.sigma_sp_a
                    )
                e_sparse_raw_per_clip = sparse_pen.sum(dim=1)
                e_sparse_per_clip = e_sparse_raw_per_clip
                e_amplitude_per_clip = x.new_zeros(n_in_batch)
                e_phase_per_clip = x.new_zeros(n_in_batch)
                e_total_per_clip = (
                    e_recon_per_clip
                    + layer_config.lambda_a * e_sparse_raw_per_clip
                )
            else:
                terms = model.terms(x, a, phi)
                e_recon_per_clip = (
                    0.5
                    * (terms.weighted_residual * terms.residual).sum(
                        dim=(1, 2)
                    )
                    / T
                )

                if layer_config.sparse_prior == "cauchy":
                    sparse_pen = ops.cauchy_penalty(
                        a, layer_config.sigma_sp_a
                    )
                else:
                    sparse_pen = ops.laplace_penalty(
                        a, layer_config.sigma_sp_a
                    )
                e_sparse_per_clip = sparse_pen.sum(dim=(1, 2)) / T

                if layer_config.all_pairs_amplitude_consistency:
                    e_amplitude_per_clip = (
                        ops.amplitude_consistency_penalty(a).sum(dim=(1, 2))
                        / T
                    )
                elif layer_config.spatial_amplitude_consistency:
                    A = a.transpose(1, 2)
                    lap_t = torch.as_tensor(
                        model.spatial_laplacian, dtype=a.dtype, device=a.device
                    )
                    e_amplitude_per_clip = (
                        (A * (A @ lap_t.t())).sum(dim=(1, 2)) / T
                    )
                else:
                    if model.temporal_mask is not None:
                        e_amplitude_per_clip = (
                            ops.slowness_penalty_masked(
                                a, model.temporal_mask
                            ).sum(dim=(1, 2))
                            / T
                        )
                    else:
                        e_amplitude_per_clip = (
                            ops.slowness_penalty(a).sum(dim=(1, 2)) / T
                        )

                if phase_enabled:
                    e_phase_per_clip = (
                        ops.sl_phi_penalty(phi).sum(dim=(1, 2)) / T
                    )
                else:
                    e_phase_per_clip = x.new_zeros(n_in_batch)

                e_total_per_clip = (
                    e_recon_per_clip
                    + e_sparse_per_clip
                    + e_amplitude_per_clip
                    + e_phase_per_clip
                )

            batch_energies = list(
                zip(
                    e_total_per_clip.tolist(),
                    e_recon_per_clip.tolist(),
                    e_sparse_per_clip.tolist(),
                    e_amplitude_per_clip.tolist(),
                    e_phase_per_clip.tolist(),
                )
            )
            window_recon_sum += float(e_recon_per_clip.sum().item())
            window_sparse_sum += float(e_sparse_per_clip.sum().item())
            window_amplitude_sum += float(e_amplitude_per_clip.sum().item())
            window_phase_sum += float(e_phase_per_clip.sum().item())
            window_clip_count += n_in_batch

        # Winding diagnostics for the full batch (computed once per batch,
        # not per clip). Operates on the actual complex coefficients z.
        # Normalize by n_in_batch so these are per-clip-frame, consistent
        # with recon/clip-frame and mean energy/clip-frame.
        if layer_config.complex_winding:
            V, k_values = model._winding_templates(T)
            wind = winding_energy(z, V, k_values=k_values)
            batch_wind_total = (
                float(wind["E_wind"].item()) / T / n_in_batch
            )
            selected_k = wind["selected_k"].detach().cpu().numpy().reshape(-1)
            window_wind_total_sum += batch_wind_total * n_in_batch
            window_wind_clip_count += n_in_batch
            # selected_k now holds actual winding numbers (not template-column
            # indices). Map each to its bucket in the full K list so the
            # histogram lines up with the printed k labels.
            k_to_index = {k: i for i, k in enumerate(config.LAYER1_WINDING_K)}
            for k_val in selected_k:
                window_wind_k_hist[k_to_index[int(k_val)]] += 1

        # Fully batched update: one gradient summed over B*T and one basis
        # step per batch, with a single swap per batch after the gradient
        # is computed (no parity correction needed).
        with torch.no_grad():
            if layer_config.complex_winding:
                grad_A = model.basis_gradient_from_z(x, z)
            elif layer_config.fixed_winding:
                grad_A = model.basis_gradient_from_z(x, z)
            else:
                grad_A = model.basis_gradient(x, a, phi)
        step_max = model.adapt_basis_(grad_A, eta=eta, n_frames=n_in_batch * T)
        if args.circular_mask:
            model.constrain_basis_with_mask_(b_mask)
        step_max_value = float(step_max)

        if step_max_value > target:
            eta *= 0.95
        else:
            eta *= 1.02

        batch_mean_energy = sum(e[0] for e in batch_energies) / len(batch_energies)
        for e in batch_energies:
            energy_history.append(e)
            window_energies.append(e[0])

        elapsed = time.perf_counter() - start_time
        grad_real_mag = float(grad_A.real.abs().mean().item())
        grad_imag_mag = float(grad_A.imag.abs().mean().item())
        grad_A_mag = float(grad_A.abs().mean().item())
        window_grad_A_sum += grad_A_mag * n_in_batch
        window_grad_count += n_in_batch
        if (iter_index + 1) % args.log_every == 0 or iter_index == len(iter_schedule) - 1:
            mean_energy = float(np.mean(window_energies))
            mean_recon = window_recon_sum / window_clip_count
            mean_sparse = window_sparse_sum / window_clip_count
            mean_amplitude = window_amplitude_sum / window_clip_count
            terms_str = (
                f"recon/clip-frame={mean_recon:.6f}, "
                f"sparse/clip-frame={mean_sparse:.6f}, "
                f"amplitude/clip-frame={mean_amplitude:.6f}"
            )
            if phase_enabled:
                mean_phase = window_phase_sum / window_clip_count
                terms_str += f", phase/clip-frame={mean_phase:.6f}"
            if layer_config.complex_winding:
                mean_wind_total = (
                    window_wind_total_sum / window_wind_clip_count
                    if window_wind_clip_count > 0
                    else 0.0
                )
                terms_str += f", wind/clip-frame={mean_wind_total:.6f}"
                k_hist_str = ", ".join(
                    f"k={k}:{int(c)}"
                    for k, c in zip(config.LAYER1_WINDING_K, window_wind_k_hist)
                )
                terms_str += f", k_hist=[{k_hist_str}]"

                # --- Per-term gradient magnitude diagnostics w.r.t. z ---
                # Computed on cloned, detached z so L-BFGS inference and the
                # basis update are unaffected. Each term's gradient is
                # calculated separately via autograd; raw (unweighted) and
                # lambda-weighted magnitudes are logged.
                lambda_winding = layer_config.lambda_winding
                lambda_a = layer_config.lambda_a

                with torch.enable_grad():
                    # Reconstruction gradient (recon has no lambda weight).
                    z_recon = z.detach().clone().requires_grad_(True)
                    e_recon_only = model._terms_complex(x, z_recon).e_recon
                    grad_recon = torch.autograd.grad(
                        e_recon_only, z_recon
                    )[0]
                    grad_recon_mag = float(grad_recon.abs().mean().item())

                    # Sparsity gradient on |z|, raw prior (without lambda_a).
                    z_sparse = z.detach().clone().requires_grad_(True)
                    if layer_config.sparse_prior == "cauchy":
                        raw_sparse = ops.cauchy_penalty(
                            z_sparse.abs(), layer_config.sigma_sp_a
                        ).sum()
                    else:
                        raw_sparse = ops.laplace_penalty(
                            z_sparse.abs(), layer_config.sigma_sp_a
                        ).sum()
                    grad_sparse_raw = torch.autograd.grad(
                        raw_sparse, z_sparse
                    )[0]
                    grad_sparse_mag = float(grad_sparse_raw.abs().mean().item())
                    grad_sparse_weighted_mag = lambda_a * grad_sparse_mag

                    # Winding gradient, raw E_wind (without lambda_winding).
                    z_wind = z.detach().clone().requires_grad_(True)
                    V_w, k_values_w = model._winding_templates(T)
                    wind_w = winding_energy(
                        z_wind, V_w, k_values=k_values_w
                    )
                    grad_wind_raw = torch.autograd.grad(
                        wind_w["E_wind"], z_wind
                    )[0]
                    grad_wind_mag = float(grad_wind_raw.abs().mean().item())
                    grad_wind_weighted_mag = lambda_winding * grad_wind_mag

                # Accumulate per-clip-frame, same convention as energy terms.
                window_grad_recon_sum += grad_recon_mag * n_in_batch
                window_grad_sparse_sum += grad_sparse_mag * n_in_batch
                window_grad_wind_sum += grad_wind_mag * n_in_batch
                window_grad_sparse_weighted_sum += (
                    grad_sparse_weighted_mag * n_in_batch
                )
                window_grad_wind_weighted_sum += (
                    grad_wind_weighted_mag * n_in_batch
                )

                terms_str += (
                    f", |grad_z_recon|={grad_recon_mag:.4g}, "
                    f"|grad_z_sparse|={grad_sparse_mag:.4g}, "
                    f"|grad_z_wind|={grad_wind_mag:.4g}, "
                    f"|grad_z_sparse_w|={grad_sparse_weighted_mag:.4g}, "
                    f"|grad_z_wind_w|={grad_wind_weighted_mag:.4g}, "
                    f"|grad_A|={grad_A_mag:.4g}"
                )
            print(
                f"phase {phase_index + 1} "
                f"iteration {iter_index + 1}/{len(iter_schedule)}: "
                f"energy/clip-frame={batch_mean_energy:.6f}, "
                f"mean energy/clip-frame={mean_energy:.6f}, {terms_str}, "
                f"eta={eta:.3e}, step_max={step_max_value:.4g}, "
                f"|grad_re|={grad_real_mag:.4g}, |grad_im|={grad_imag_mag:.4g}, "
                f"elapsed={elapsed:.1f}s"
            )
            # Reset logging-window accumulators after printing.
            window_energies = []
            window_recon_sum = 0.0
            window_sparse_sum = 0.0
            window_amplitude_sum = 0.0
            window_phase_sum = 0.0
            window_grad_recon_sum = 0.0
            window_grad_sparse_sum = 0.0
            window_grad_wind_sum = 0.0
            window_grad_sparse_weighted_sum = 0.0
            window_grad_wind_weighted_sum = 0.0
            window_grad_A_sum = 0.0
            window_grad_count = 0
            window_clip_count = 0

        should_save = (
            args.save_every > 0
            and (
                (iter_index + 1) % args.save_every == 0
                or iter_index == len(iter_schedule) - 1
            )
        )
        if should_save:
            _save_checkpoint(
                args.output_dir,
                model,
                eta,
                next_iter_index=iter_index + 1,
                energy_history=energy_history,
                data_rng=data_rng,
                layer_config=layer_config,
                whitening=whitening,
            )
            print(f"Saved basis to {args.output_dir / 'A.npy'}")

            if layer_config.complex_winding:
                winding_state = {
                    "iteration": iter_index + 1,
                    "wind_total_sum": float(window_wind_total_sum),
                    "wind_clip_count": int(window_wind_clip_count),
                    "k_hist": window_wind_k_hist,
                    "k_values": list(config.LAYER1_WINDING_K),
                }
                np.save(
                    args.output_dir / "layer1_winding.npy",
                    winding_state,
                    allow_pickle=True,
                )
                print(
                    f"Saved winding diagnostics to {args.output_dir / 'layer1_winding.npy'}"
                )
            # Reset winding accumulators after saving.
            window_wind_total_sum = 0.0
            window_wind_clip_count = 0
            window_wind_k_hist = np.zeros(
                len(config.LAYER1_WINDING_K), dtype=np.int64
            )

    print("Layer-1 training finished.")


if __name__ == "__main__":
    main()
