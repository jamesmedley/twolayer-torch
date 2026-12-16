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
import math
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
from models.layer1 import Layer1, Layer1Config
from models.ops import build_overlap_laplacian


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
        "--epochs",
        type=int,
        default=config.LAYER1_EPOCHS,
        help="Number of full-rate epochs.",
    )
    parser.add_argument(
        "--anneal-epochs",
        type=int,
        default=config.LAYER1_ANNEAL_EPOCHS,
        help="Number of additional epochs at the reduced step target.",
    )
    parser.add_argument(
        "--trials-per-epoch",
        type=int,
        default=config.LAYER1_TRIALS_PER_EPOCH,
        help="Clips sampled and basis updates per epoch.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.LAYER1_BATCH_SIZE,
        help="Clips per batched inference call; one basis update per batch.",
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
    next_epoch_index: int,
    energy_history: list[tuple[float, float, float, float]],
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
        "next_epoch_index": int(next_epoch_index),
        "energy_history": list(energy_history),
        "config": dataclasses.asdict(layer_config),
        "whitening_settings": np.asarray(whitening.settings),
        "n_input_dims": int(model.n_input_dims),
        "n_features": int(model.n_features),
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
    if args.log_every <= 0:
        raise SystemExit("--log-every must be positive.")
    if args.save_every < 0:
        raise SystemExit("--save-every must be non-negative.")
    if args.trials_per_epoch <= 0:
        raise SystemExit("--trials-per-epoch must be positive.")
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
    start_epoch = 0
    energy_history: list[tuple[float, float, float, float]] = []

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
            start_epoch = int(state.get("next_epoch_index", 0))
            energy_history = list(state.get("energy_history", []))
            if "data_rng_state" in state:
                data_rng.bit_generator.state = state["data_rng_state"]
            if "torch_rng_state" in state:
                torch.set_rng_state(state["torch_rng_state"])
            print(
                f"Resumed from {resume_path} at epoch {start_epoch} "
                f"(eta={eta:.3e})."
            )

    phases = [(args.epochs, args.eta_target)]
    if args.anneal_epochs > 0:
        phases.append(
            (args.anneal_epochs, args.eta_target * args.anneal_factor)
        )

    epoch_schedule: list[tuple[int, float]] = []
    for phase_index, (n_epochs, target) in enumerate(phases):
        for _ in range(max(0, n_epochs)):
            epoch_schedule.append((phase_index, target))

    if not epoch_schedule:
        raise SystemExit("No training epochs configured.")

    n_updates = args.trials_per_epoch
    n_batches = math.ceil(n_updates / args.batch_size)
    start_epoch = min(start_epoch, len(epoch_schedule))
    if start_epoch == len(epoch_schedule):
        print("Checkpoint already covers the full training schedule.")
        return

    print(
        f"Training M={whitening.M} inputs with {model.n_features} basis "
        f"functions: {n_updates} updates/epoch in {n_batches} inference "
        f"batches, {len(epoch_schedule)} epochs."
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
    elif args.sliding_window:
        print(
            f"Amplitude slowness mode: adjacent-frame penalty on sliding "
            f"videos (raster-scan discontinuities masked), "
            f"beta_a={config.LAYER1_BETA_A}."
        )
    else:
        print(f"Amplitude slowness mode: adjacent-frame penalty, beta_a={config.LAYER1_BETA_A}.")

    if args.phase_linearity:
        print(
            f"Phase-linearity prior: enabled, beta_phi={args.beta_phi}."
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

    for epoch_index, (phase_index, target) in enumerate(epoch_schedule):
        if epoch_index < start_epoch:
            continue

        epoch_start = time.perf_counter()
        epoch_energies: list[float] = []
        epoch_recon_sum = 0.0
        epoch_sparse_sum = 0.0
        epoch_amplitude_sum = 0.0
        epoch_phase_sum = 0.0
        epoch_clip_count = 0

        trial = 0
        prefetcher = PrefetchStream(stream)
        n_in_batch = min(args.batch_size, n_updates - trial)
        prefetcher.prefetch(n_in_batch)
        for batch_idx in range(n_batches):
            x = prefetcher.fetch()
            T = x.shape[1]

            # One batched inference for the whole batch, with the batch-start
            # basis. Coefficients are inferred once and then reused for every
            # clip in the batch.
            a, phi = model.infer_lbfgs(x, n_iters=args.infer_iters)

            # Per-clip energies at the batch-start basis (before any update),
            # for logging only. Each entry is
            # (total_weighted, recon_raw, sparse_raw, amplitude_raw, phase_raw)
            # per clip-frame. Only the total is coefficient-weighted; every
            # component is stored raw (before term coefficients) so downstream
            # analysis can plot unweighted term scales.
            with torch.no_grad():
                batch_energies = []
                for i in range(n_in_batch):
                    terms = model.terms(
                        x[i : i + 1], a[i : i + 1], phi[i : i + 1]
                    )
                    e_recon_raw = float(terms.e_recon.item()) / T
                    e_sparse_raw = float(terms.e_sparse.item()) / T / lambda_a
                    e_amplitude_raw = (
                        float(terms.e_slow.item()) / T / amplitude_coeff
                    )
                    e_phase_raw = (
                        float(terms.e_phase.item()) / T / beta_phi
                        if phase_enabled
                        else 0.0
                    )
                    batch_energies.append(
                        (
                            float(terms.energy.item()) / T,
                            e_recon_raw,
                            e_sparse_raw,
                            e_amplitude_raw,
                            e_phase_raw,
                        )
                    )
                    epoch_recon_sum += e_recon_raw
                    epoch_sparse_sum += e_sparse_raw
                    epoch_amplitude_sum += e_amplitude_raw
                    epoch_phase_sum += e_phase_raw
                    epoch_clip_count += 1

            # Fully batched update: one gradient summed over B*T and one basis
            # step per batch, with a single swap per batch after the gradient
            # is computed (no parity correction needed).
            with torch.no_grad():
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
                epoch_energies.append(e[0])

            trial_before = trial
            trial += n_in_batch
            n_in_batch = min(args.batch_size, n_updates - trial)
            if n_in_batch > 0:
                prefetcher.prefetch(n_in_batch)
            if (trial_before // args.log_every) != (trial // args.log_every):
                elapsed = time.perf_counter() - start_time
                grad_real_mag = float(grad_A.real.abs().mean().item())
                grad_imag_mag = float(grad_A.imag.abs().mean().item())
                print(
                    f"phase {phase_index + 1} "
                    f"epoch {epoch_index + 1}/{len(epoch_schedule)} "
                    f"trial {trial}/{n_updates}: "
                    f"energy/clip-frame={batch_mean_energy:.6f}, "
                    f"eta={eta:.3e}, step_max={step_max_value:.4g}, "
                    f"|grad_re|={grad_real_mag:.4g}, |grad_im|={grad_imag_mag:.4g}, "
                    f"elapsed={elapsed:.1f}s"
                )

        mean_energy = float(np.mean(epoch_energies))
        mean_recon = epoch_recon_sum / epoch_clip_count
        mean_sparse = epoch_sparse_sum / epoch_clip_count
        mean_amplitude = epoch_amplitude_sum / epoch_clip_count
        epoch_elapsed = time.perf_counter() - epoch_start
        terms_str = (
            f"recon/clip-frame={mean_recon:.6f}, "
            f"sparse/clip-frame={mean_sparse:.6f}, "
            f"amplitude/clip-frame={mean_amplitude:.6f}"
        )
        if phase_enabled:
            mean_phase = epoch_phase_sum / epoch_clip_count
            terms_str += f", phase/clip-frame={mean_phase:.6f}"
        print(
            f"Epoch {epoch_index + 1}/{len(epoch_schedule)} "
            f"(phase {phase_index + 1}) finished: "
            f"mean energy/clip-frame={mean_energy:.6f}, {terms_str}, "
            f"eta={eta:.3e}, time={epoch_elapsed:.1f}s"
        )

        should_save = (
            args.save_every > 0
            and (
                (epoch_index + 1) % args.save_every == 0
                or epoch_index == len(epoch_schedule) - 1
            )
        )
        if should_save:
            _save_checkpoint(
                args.output_dir,
                model,
                eta,
                next_epoch_index=epoch_index + 1,
                energy_history=energy_history,
                data_rng=data_rng,
                layer_config=layer_config,
                whitening=whitening,
            )
            print(f"Saved basis to {args.output_dir / 'A.npy'}")

    print("Layer-1 training finished.")


if __name__ == "__main__":
    main()
