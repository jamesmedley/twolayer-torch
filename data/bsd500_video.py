"""Rotation-only synthetic video sampler for BSD500 still images.

BSD500 contains still images, not video. This module synthesises a rotating
video clip from a single still by selecting a random patch within the image and
rotating the whole image about the centre of that patch, one frame at a time.
(Sliding-window videos live in the separate :mod:`data.sliding_window` module.)

Each video rotates through a full 360 degrees in a clockwise direction; the
per-frame step is 360 / clip_length degrees.

Rotation happens at sampling time (not baked into stored chunks), so each
training batch draws freshly randomized rotation videos. The output has the
same shape/dtype as the natural-movie clips consumed by the rest of the
pipeline:

    (n_clips, clip_length, patch_size, patch_size)  float32 on CPU

``BSD500ClipStream`` mirrors the interface of ``data.dataset.Layer1ClipStream``
(``sample_raw_batch`` / ``sample_batch``) so it is a drop-in replacement inside
the layer-1 / layer-2 training loops:

* ``sample_raw_batch(n_clips)`` -> ``(B, T, P, P)`` raw float32 on CPU.
* ``sample_batch(n_clips)`` -> whitened ``(B, T, M)`` on the whitening device.

Transformation semantics
------------------------
For each clip a single random patch origin is chosen. Every frame ``t`` of that
clip is the full image rotated about that patch centre by
``t * (360 / clip_length)`` degrees in a clockwise direction, so every frame of
a video rotates the same way and the clip completes its full 360-degree
rotation by the last frame. Rotation uses bicubic interpolation on GPU
(:func:`F.grid_sample` with ``mode='bicubic'``) and bilinear interpolation on
CPU (pure NumPy); out-of-bounds reads are edge-clamped.

There is no translation and no per-frame re-sampling: the rotation step and
total angle are constant for the whole video.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

import config
from . import transforms as _transforms
from .image_io import NpyImageCollection


@dataclass(frozen=True)
class BSD500CropMargins:
    """Spatial margins excluded when sampling patch origins."""

    top: int = 15
    left: int = 4
    right: int = 4
    bottom: int = 4


def _bilinear_sample(image: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Bilinear-sample ``image`` (H, W) at float coords (sy, sx), edge-clamped."""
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


def _bilinear_sample_batch(
    images: np.ndarray, sy: np.ndarray, sx: np.ndarray
) -> np.ndarray:
    """Batched bilinear-sample ``images`` (B, H, W) at coords (B, T, P, P)."""
    b, h, w = images.shape
    sy = np.clip(sy, 0.0, h - 1)
    sx = np.clip(sx, 0.0, w - 1)
    y0 = np.floor(sy).astype(np.int64)
    x0 = np.floor(sx).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = sy - y0
    wx = sx - x0
    batch_idx = np.arange(b)[:, None, None, None]
    Ia = images[batch_idx, y0, x0]
    Ib = images[batch_idx, y0, x1]
    Ic = images[batch_idx, y1, x0]
    Id = images[batch_idx, y1, x1]
    wa = (1 - wy) * (1 - wx)
    wb = (1 - wy) * wx
    wc = wy * (1 - wx)
    wd = wy * wx
    return wa * Ia + wb * Ib + wc * Ic + wd * Id


def _bicubic_sample_torch(image: Tensor, sy: Tensor, sx: Tensor) -> Tensor:
    """Bicubic-sample ``image`` (H, W) at float coords (sy, sx), edge-clamped.

    Uses ``grid_sample`` with ``align_corners=True`` and ``padding_mode='border'``
    so edge behaviour matches the NumPy :func:`_bilinear_sample`.
    """
    h, w = image.shape
    T, P, _ = sy.shape
    sy = sy.to(torch.float32)
    sx = sx.to(torch.float32)
    grid_y = (2.0 * sy / (h - 1) - 1.0).reshape(1, T * P, P)
    grid_x = (2.0 * sx / (w - 1) - 1.0).reshape(1, T * P, P)
    grid = torch.stack((grid_x, grid_y), dim=-1)  # (1, T*P, P, 2)
    out = F.grid_sample(
        image.unsqueeze(0).unsqueeze(0),  # (1, 1, H, W)
        grid,
        mode="bicubic",
        padding_mode="border",
        align_corners=True,
    )
    return out[0, 0].reshape(T, P, P)


def make_circular_mask(patch_size: int, radius: float) -> np.ndarray:
    """Binary circular mask ``(patch_size, patch_size)``.

    Returns ``1`` inside the circle of ``radius`` centred on the patch and
    ``0`` outside. Coordinates are relative to the patch centre ``(p-1)/2``.
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}.")
    half = (patch_size - 1) / 2.0
    dy = np.arange(patch_size, dtype=np.float64) - half
    dx = np.arange(patch_size, dtype=np.float64) - half
    dyy, dxx = np.meshgrid(dy, dx, indexing="ij")
    r2 = dyy * dyy + dxx * dxx
    mask = (r2 <= radius * radius).astype(np.float32)
    return mask


def sample_bsd500_clips(
    images: np.ndarray | NpyImageCollection,
    n_clips: int,
    clip_length: int,
    patch_size: int,
    rng: np.random.Generator,
    *,
    margins: BSD500CropMargins | None = None,
    enlarged_patch_size: int | None = None,
    mask: np.ndarray | None = None,
    supersample_factor: int = config.BSD500_SUPER_SAMPLE_FACTOR,
    device: torch.device | str | None = None,
) -> np.ndarray | Tensor:
    """Sample random synthetic video clips ``(n_clips, T, P, P)`` from stills.

    Rotation happens at sampling time. Each clip picks one still and a random
    patch origin within the margins. The full image is rotated about the patch
    centre by ``t * (360 / clip_length)`` degrees per frame in a clockwise
    direction, so every frame of a video rotates the same way and the clip
    completes a full 360-degree rotation by the last frame, then the PxP patch
    is cropped.

    Parameters
    ----------
    enlarged_patch_size
        If set and larger than ``patch_size``, an enlarged patch of this size is
        extracted, rotated about its centre, and the central ``patch_size``×``patch_size``
        region is cropped from each rotated frame. This provides surrounding
        image content so rotations do not introduce artificial padding inside the
        region of interest. If ``None`` or ``<= patch_size``, the original
        ``patch_size``-patch extraction is used unchanged.
    mask
        Optional binary ``(patch_size, patch_size)`` mask applied to every frame
        of every clip (element-wise). Used for circular masking of training data.
    supersample_factor
        Subpixel supersampling factor. Each output pixel is sampled at ``S×S``
        subpixel locations (``S`` = supersample_factor) within the pixel, each
        subpixel is bilinearly sampled from the original still image, and the
        results are averaged.

    Returns
    -------
    ``(n_clips, clip_length, patch_size, patch_size)`` float32 array.
    """
    if margins is None:
        margins = BSD500CropMargins()
    use_torch = device is not None and torch.device(device).type == "cuda"
    if not isinstance(images, NpyImageCollection):
        images = np.asarray(images, dtype=np.float32)
    if images.ndim != 3:
        raise ValueError(f"images must have shape (N, H, W), got {images.shape}.")
    if n_clips < 0:
        raise ValueError(f"n_clips must be non-negative, got {n_clips}.")
    if clip_length <= 0:
        raise ValueError(f"clip_length must be positive, got {clip_length}.")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}.")

    effective_patch_size = patch_size
    if enlarged_patch_size is not None:
        effective_patch_size = int(enlarged_patch_size)
        if effective_patch_size < patch_size:
            raise ValueError(
                f"enlarged_patch_size={effective_patch_size} must be >= "
                f"patch_size={patch_size}."
            )

    if not isinstance(supersample_factor, (int, np.integer)) or supersample_factor < 1:
        raise ValueError(
            f"supersample_factor must be an integer >= 1, got {supersample_factor!r}."
        )
    supersample_factor = int(supersample_factor)

    n_images, height, width = images.shape
    if effective_patch_size > height - margins.top - margins.bottom:
        raise ValueError(
            f"effective_patch_size={effective_patch_size} does not fit "
            f"cropped height ({height} - {margins.top} - {margins.bottom})."
        )
    if effective_patch_size > width - margins.left - margins.right:
        raise ValueError(
            f"effective_patch_size={effective_patch_size} does not fit "
            f"cropped width ({width} - {margins.left} - {margins.right})."
        )
    if n_clips == 0:
        return np.empty(
            (0, clip_length, patch_size, patch_size), dtype=np.float32
        )

    img_idx = rng.integers(0, n_images, size=n_clips)
    y0 = rng.integers(
        margins.top,
        height - margins.bottom - effective_patch_size + 1,
        size=n_clips,
    )
    x0 = rng.integers(
        margins.left,
        width - margins.right - effective_patch_size + 1,
        size=n_clips,
    )

    # Gather only the selected stills into one (n_clips, H, W) array. For a lazy
    # collection this memory-maps and loads just the touched pages; for an eager
    # ndarray it is the same fancy indexing as before.
    if hasattr(images, "load_batch"):
        batch_images = images.load_batch(img_idx)
    else:
        batch_images = images[img_idx]

    # Fixed rotation: full 360 degrees clockwise over the clip.
    # step_deg is degrees per frame = 360 / clip_length, constant per clip.
    step_deg = np.full(n_clips, 360.0 / clip_length, dtype=np.float64)

    if use_torch:
        step_deg_t = torch.from_numpy(step_deg).to(device)
        y0_t = torch.from_numpy(y0).to(device)
        x0_t = torch.from_numpy(x0).to(device)
        batch_images_t = torch.from_numpy(batch_images).to(device)

        half = (effective_patch_size - 1) / 2.0
        dy = torch.arange(
            effective_patch_size, dtype=torch.float64, device=device
        ) - half
        dx = torch.arange(
            effective_patch_size, dtype=torch.float64, device=device
        ) - half
        dyy, dxx = torch.meshgrid(dy, dx, indexing="ij")

        angles = (
            torch.arange(clip_length, dtype=torch.float64, device=device)[None, :]
            * step_deg_t[:, None]
        )
        angle_rad = torch.deg2rad(angles)
        c = torch.cos(angle_rad)[:, :, None, None]
        s = torch.sin(angle_rad)[:, :, None, None]

        delta = (
            torch.arange(
                supersample_factor, dtype=torch.float64, device=device
            )
            + 0.5
        ) / supersample_factor - 0.5
        dj, dk = torch.meshgrid(delta, delta, indexing="ij")

        # Small per-patch offset templates (E, E, S, S) - shared across all clips.
        dyy_exp = dyy[..., None, None] + dj[None, None, :, :]
        dxx_exp = dxx[..., None, None] + dk[None, None, :, :]

        eff = effective_patch_size
        d = 1.0
        chunk_size = 8
        rotated_chunks = []
        for chunk_start in range(0, n_clips, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_clips)
            chunk_n = chunk_end - chunk_start

            # Per-clip cos/sin for this chunk: (chunk_n, T, 1, 1)
            c_chunk = c[chunk_start:chunk_end]
            s_chunk = s[chunk_start:chunk_end]

            # Broadcast cos/sin over the patch/supersample grid:
            # (chunk_n, T, E, E, S, S) - big, but bounded by chunk_size.
            c_dyy = c_chunk[:, :, None, None] * dyy_exp[None, None, :, :, :, :]
            s_dxx = s_chunk[:, :, None, None] * dxx_exp[None, None, :, :, :, :]
            c_dxx = c_chunk[:, :, None, None] * dxx_exp[None, None, :, :, :, :]
            s_dyy = s_chunk[:, :, None, None] * dyy_exp[None, None, :, :, :, :]

            off_y = c_dyy + d * s_dxx  # (chunk_n, T, E, E, S, S)
            off_x = c_dxx - d * s_dyy  # (chunk_n, T, E, E, S, S)

            src_y = (
                y0_t[chunk_start:chunk_end][:, None, None, None, None, None]
                + half
                + off_y
            )  # (chunk_n, T, E, E, S, S)
            src_x = (
                x0_t[chunk_start:chunk_end][:, None, None, None, None, None]
                + half
                + off_x
            )  # (chunk_n, T, E, E, S, S)

            T_dim = src_y.shape[1]
            E_dim = src_y.shape[2]
            S_dim = supersample_factor
            src_y_flat = src_y.reshape(chunk_n, T_dim, E_dim * S_dim, E_dim * S_dim)
            src_x_flat = src_x.reshape(chunk_n, T_dim, E_dim * S_dim, E_dim * S_dim)

            src_y_flat = src_y_flat.reshape(chunk_n * T_dim, E_dim * S_dim, E_dim * S_dim)
            src_x_flat = src_x_flat.reshape(chunk_n * T_dim, E_dim * S_dim, E_dim * S_dim)

            grid_y = (2.0 * src_y_flat / (height - 1) - 1.0)  # (chunk_n*T, E*S, E*S)
            grid_x = (2.0 * src_x_flat / (width - 1) - 1.0)  # (chunk_n*T, E*S, E*S)
            grid = torch.stack((grid_x, grid_y), dim=-1).to(torch.float32)  # (chunk_n*T, E*S, E*S, 2)

            images_batched = (
                batch_images_t[chunk_start:chunk_end]
                .unsqueeze(1)
                .expand(-1, T_dim, -1, -1)
                .reshape(chunk_n * T_dim, 1, height, width)
            )

            out = F.grid_sample(
                images_batched,
                grid,
                mode="bicubic",
                padding_mode="border",
                align_corners=True,
            )
            rotated = (
                out[:, 0]
                .reshape(chunk_n, T_dim, E_dim, E_dim, S_dim, S_dim)
                .mean(dim=(-1, -2))
            )  # (chunk_n, T, E, E)

            if eff > patch_size:
                start = (eff - patch_size) // 2
                rotated = rotated[
                    :, :, start : start + patch_size, start : start + patch_size
                ]

            rotated_chunks.append(rotated)

        return torch.cat(rotated_chunks, dim=0)

    # Patch-local destination coords relative to the patch centre.
    half = (effective_patch_size - 1) / 2.0
    dy = np.arange(effective_patch_size, dtype=np.float64) - half   # (E,)
    dx = np.arange(effective_patch_size, dtype=np.float64) - half   # (E,)
    dyy, dxx = np.meshgrid(dy, dx, indexing="ij")                   # (E, E)

    # Fixed rotation: full 360 degrees clockwise over the clip.
    # angles: (n_clips, T); c/s: (n_clips, T, 1, 1) for per-clip steps.
    angles = np.arange(clip_length, dtype=np.float64)[None, :] * step_deg[:, None]  # (n_clips, T)
    angle_rad = np.deg2rad(angles)                                                     # (n_clips, T)
    c = np.cos(angle_rad)[:, :, None, None]                                            # (n_clips, T, 1, 1)
    s = np.sin(angle_rad)[:, :, None, None]                                            # (n_clips, T, 1, 1)

    delta = (np.arange(supersample_factor, dtype=np.float64) + 0.5) / supersample_factor - 0.5
    dj, dk = np.meshgrid(delta, delta, indexing="ij")
    dyy_exp = dyy[..., None, None] + dj[None, None, :, :]
    dxx_exp = dxx[..., None, None] + dk[None, None, :, :]
    c_dyy = c[:, :, None, None] * dyy_exp[None, None, :, :, :, :]
    s_dxx = s[:, :, None, None] * dxx_exp[None, None, :, :, :, :]
    c_dxx = c[:, :, None, None] * dxx_exp[None, None, :, :, :, :]
    s_dyy = s[:, :, None, None] * dyy_exp[None, None, :, :, :, :]

    eff = effective_patch_size
    # Batched computation across all clips
    # batch_images was gathered above (lazy or eager).

    d = 1.0
    off_y = c_dyy + d * s_dxx  # (n_clips, T, E, E, S, S)
    off_x = c_dxx - d * s_dyy  # (n_clips, T, E, E, S, S)
    src_y = (
        y0[:, None, None, None, None, None] + half + off_y
    )  # (n_clips, T, E, E, S, S)
    src_x = (
        x0[:, None, None, None, None, None] + half + off_x
    )  # (n_clips, T, E, E, S, S)

    n_clips_b, T_dim = src_y.shape[0], src_y.shape[1]
    E_dim = src_y.shape[2]
    S_dim = supersample_factor
    src_y_flat = src_y.reshape(n_clips_b, T_dim, E_dim * S_dim, E_dim * S_dim)
    src_x_flat = src_x.reshape(n_clips_b, T_dim, E_dim * S_dim, E_dim * S_dim)

    rotated = _bilinear_sample_batch(batch_images, src_y_flat, src_x_flat)
    rotated = rotated.reshape(
        n_clips_b, T_dim, E_dim, E_dim, S_dim, S_dim
    ).mean(axis=(-1, -2))
    if eff > patch_size:
        start = (eff - patch_size) // 2
        rotated = rotated[
            :, :, start : start + patch_size, start : start + patch_size
        ]
    clips = rotated

    if mask is not None:
        mask = np.asarray(mask, dtype=np.float32)
        if mask.shape != (patch_size, patch_size):
            raise ValueError(
                f"mask must have shape ({patch_size}, {patch_size}), "
                f"got {mask.shape}."
            )
        clips *= mask[None, None, :, :]
    return clips


class BSD500ClipStream:
    """Sample random synthetic BSD500 clips on demand.

    Mirrors :class:`data.dataset.Layer1ClipStream` so it can be swapped into
    the existing training loops unchanged:

    * ``sample_raw_batch(n_clips)`` -> ``(B, T, P, P)`` raw float32 (CPU or CUDA tensor).
    * ``sample_batch(n_clips)`` -> whitened ``(B, T, M)`` on the whitening device.

    Construction loads all stills into RAM once (BSD500 is small; ~500 images
    at 128x128 float32 is ~32 MB). When the whitening transform lives on CUDA,
    images are stored as a CUDA tensor and rotation is computed on the GPU.

    Each clip rotates through a full 360 degrees in a clockwise direction over
    ``clip_length`` frames.
    """

    def __init__(
        self,
        images: np.ndarray | str | Path,
        whitening: _transforms.Whitening,
        *,
        clip_length: int = config.CLIP_LENGTH,
        patch_size: int | None = None,
        batch_size: int = config.LAYER1_BATCH_SIZE,
        margins: BSD500CropMargins | None = None,
        seed: int = config.SEED,
        image_size: int = config.BSD500_IMAGE_SIZE,
        enlarged_patch_size: int | None = None,
        mask: np.ndarray | None = None,
        supersample_factor: int = config.BSD500_SUPER_SAMPLE_FACTOR,
    ) -> None:
        if isinstance(images, (str, Path)):
            # Lazy, memory-mapped access: nothing is loaded into RAM or GPU yet.
            images = NpyImageCollection(images)
        if not isinstance(images, NpyImageCollection):
            images = np.asarray(images, dtype=np.float32)
            if images.ndim != 3:
                raise ValueError(
                    f"images must have shape (N, H, W), got {images.shape}."
                )
        self.images = images
        self.device = whitening.image_mean.device
        self.whitening = whitening
        self.clip_length = int(clip_length)
        self.patch_size = int(
            whitening.patch_size if patch_size is None else patch_size
        )
        if self.patch_size != whitening.patch_size:
            raise ValueError(
                f"patch_size={self.patch_size} does not match the learned "
                f"whitening patch size {whitening.patch_size}."
            )
        self.batch_size = int(batch_size)
        self.margins = margins or BSD500CropMargins(
            top=config.CROP_MARGIN_TOP,
            left=config.CROP_MARGIN_LR,
            right=config.CROP_MARGIN_LR,
            bottom=config.CROP_MARGIN_BOTTOM,
        )
        self.rng = np.random.default_rng(seed)
        self.enlarged_patch_size = (
            int(enlarged_patch_size) if enlarged_patch_size is not None else None
        )
        self.mask = mask
        self.supersample_factor = int(supersample_factor)

    def sample_raw_batch(self, n_clips: int | None = None) -> np.ndarray | Tensor:
        """Return ``(B, T, patch, patch)`` raw clips (CPU or CUDA tensor)."""
        count = self.batch_size if n_clips is None else int(n_clips)
        if count <= 0:
            raise ValueError(f"n_clips must be positive, got {count}.")
        return sample_bsd500_clips(
            self.images,
            count,
            self.clip_length,
            self.patch_size,
            self.rng,
            margins=self.margins,
            enlarged_patch_size=self.enlarged_patch_size,
            mask=self.mask,
            supersample_factor=self.supersample_factor,
            device=self.device,
        )

    def sample_batch(self, n_clips: int | None = None) -> Tensor:
        """Return a whitened ``(B, T, M)`` batch on the whitening device."""
        clips = self.sample_raw_batch(n_clips)
        if isinstance(clips, np.ndarray):
            clips = torch.from_numpy(clips)
        return self.whitening.whiten(clips)
