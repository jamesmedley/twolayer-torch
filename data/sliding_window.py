"""Sliding-window synthetic video sampler for BSD500 still images.

BSD500 contains still images, not video. This module synthesises a video clip
from a single still by selecting a random static ``source_patch_size`` patch
within the image and sliding a smaller ``window_size`` window across it one
pixel at a time in raster-scan order. The source patch remains static; only the
window position changes.

The output has the same shape/dtype convention as the other clip streams:

    (n_videos, n_frames, window_size, window_size)  float32 on CPU

with ``n_frames = ((source_patch_size - window_size) / stride + 1) ** 2``.
For the standard configuration (64x64 source patch, 32x32 window, stride 1)
this is 33 x 33 = 1089 frames per video, ordered raster-scan: frame
``sy * scanline + sx`` is the window at vertical offset ``sy`` and horizontal
offset ``sx``.

``SlidingWindowStream`` mirrors :class:`data.dataset.Layer1ClipStream` and
:class:`data.bsd500_video.BSD500ClipStream` so it is a drop-in replacement
inside the layer-1 training loop:

* ``sample_raw_batch(n_videos)`` -> ``(B, T, W, W)`` raw float32 (CPU).
* ``sample_batch(n_videos)`` -> whitened ``(B, T, M)`` on the whitening device.

Whitening is learned independently of this module (from BSD500 stills via
``data.transforms.learn_whitening``) and applied to each 32x32 frame at
training time. The whitening patch size must equal ``window_size``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

import config
from . import transforms as _transforms
from .bsd500_video import BSD500CropMargins
from .bsd500_io import images_to_array


def sample_sliding_window_videos(
    images: np.ndarray,
    n_videos: int,
    *,
    source_patch_size: int = config.LAYER1_SLIDING_SOURCE_PATCH,
    window_size: int = config.LAYER1_SLIDING_WINDOW,
    stride: int = config.LAYER1_SLIDING_STRIDE,
    rng: np.random.Generator,
    margins: BSD500CropMargins | None = None,
) -> np.ndarray:
    """Sample synthetic sliding-window videos ``(B, T, W, W)`` from stills.

    Each video picks one still and a random ``source_patch_size`` patch origin
    within the margins. A ``window_size`` window is then slid across that
    static patch with the given stride in raster-scan order (top-left to
    bottom-right, both boundaries included). Every position yields one frame;
    frames are ordered ``sy * scanline + sx``.

    Parameters
    ----------
    images
        ``(N, H, W)`` float32 array of still images.
    n_videos
        Number of videos to sample.
    source_patch_size
        Size of the static source patch extracted from each still.
    window_size
        Size of the sliding window (must equal the whitening patch size).
    stride
        Window stride in pixels.
    rng
        Random number generator for image/patch selection.
    margins
        Crop margins applied when sampling the source patch origin.

    Returns
    -------
    ``(n_videos, n_frames, window_size, window_size)`` float32 array, where
    ``n_frames = scanline ** 2`` and
    ``scanline = (source_patch_size - window_size) // stride + 1``.
    """
    if margins is None:
        margins = BSD500CropMargins()
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 3:
        raise ValueError(f"images must have shape (N, H, W), got {images.shape}.")
    if n_videos < 0:
        raise ValueError(f"n_videos must be non-negative, got {n_videos}.")
    if source_patch_size <= 0:
        raise ValueError(f"source_patch_size must be positive, got {source_patch_size}.")
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}.")
    if window_size > source_patch_size:
        raise ValueError(
            f"window_size={window_size} must not exceed "
            f"source_patch_size={source_patch_size}."
        )
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}.")

    scanline = (source_patch_size - window_size) // stride + 1
    n_frames = scanline * scanline

    n_images, height, width = images.shape
    if source_patch_size > height - margins.top - margins.bottom:
        raise ValueError(
            f"source_patch_size={source_patch_size} does not fit cropped "
            f"height ({height} - {margins.top} - {margins.bottom})."
        )
    if source_patch_size > width - margins.left - margins.right:
        raise ValueError(
            f"source_patch_size={source_patch_size} does not fit cropped "
            f"width ({width} - {margins.left} - {margins.right})."
        )
    if n_videos == 0:
        return np.empty(
            (0, n_frames, window_size, window_size), dtype=np.float32
        )

    img_idx = rng.integers(0, n_images, size=n_videos)
    y0 = rng.integers(
        margins.top,
        height - margins.bottom - source_patch_size + 1,
        size=n_videos,
    )
    x0 = rng.integers(
        margins.left,
        width - margins.right - source_patch_size + 1,
        size=n_videos,
    )

    videos = np.empty(
        (n_videos, n_frames, window_size, window_size), dtype=np.float32
    )
    for i in range(n_videos):
        img = images[int(img_idx[i])]
        oy = int(y0[i])
        ox = int(x0[i])
        patch = img[oy : oy + source_patch_size, ox : ox + source_patch_size]
        # sliding_window_view always extracts windows at stride 1, yielding
        # ((source_patch_size - window_size + 1), ...) windows. Subsample by
        # the requested stride to obtain the desired grid; this keeps both
        # boundaries when (source_patch_size - window_size) is divisible by
        # stride.
        windows = np.lib.stride_tricks.sliding_window_view(
            patch, (window_size, window_size)
        )[::stride, ::stride]
        frames = windows.reshape(n_frames, window_size, window_size)
        videos[i] = frames

    return videos


def raster_discontinuity_mask(
    n_frames: int,
    scanline: int = config.LAYER1_SLIDING_SCANLINE,
) -> np.ndarray:
    """Boolean mask ``(T - 1,)`` marking valid adjacent-frame transitions.

    Transitions that jump back to the left-hand side of the patch (raster-scan
    discontinuities) are ``False``; all other consecutive-frame transitions are
    ``True``. A transition after frame index ``k`` (zero-based diff index) is
    excluded when the one-based frame number ``k + 1`` is a multiple of
    ``scanline`` (i.e. diff index ``scanline - 1, 2*scanline - 1, ...``).

    For example, with ``n_frames=1089`` and ``scanline=33`` (stride 1) this
    excludes exactly 32 transitions (diff indices 32, 65, ..., 1055).
    """
    if n_frames < 2:
        return np.ones((0,), dtype=bool)
    mask = np.ones((n_frames - 1,), dtype=bool)
    # Diff index k corresponds to transition frame (k+1) -> (k+2) one-based.
    # Exclude when (k + 1) is a multiple of scanline -> k = scanline - 1 mod scanline.
    excluded = np.arange(scanline - 1, n_frames - 1, scanline)
    mask[excluded] = False
    return mask


def get_window_positions(
    source_patch_size: int = config.LAYER1_SLIDING_SOURCE_PATCH,
    window_size: int = config.LAYER1_SLIDING_WINDOW,
    stride: int = config.LAYER1_SLIDING_STRIDE,
) -> np.ndarray:
    """Return the raster-scan top-left window positions ``(T, 2)``.

    Rows are ordered exactly as the frames produced by
    :func:`sample_sliding_window_videos`: frame index ``t = sy * scanline + sx``
    for scanline positions ``sy, sx`` in ``[0, scanline)``, matching the
    C-order flattening of ``np.lib.stride_tricks.sliding_window_view`` output.

    Parameters
    ----------
    source_patch_size
        Size of the static source patch.
    window_size
        Size of the sliding window.
    stride
        Window stride in pixels.

    Returns
    -------
    ``(n_frames, 2)`` float32 array where each row is ``(y, x)``, the top-left
    corner of the window within the source patch. ``n_frames = scanline**2``.
    """
    if source_patch_size <= 0:
        raise ValueError(f"source_patch_size must be positive, got {source_patch_size}.")
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}.")
    if window_size > source_patch_size:
        raise ValueError(
            f"window_size={window_size} must not exceed "
            f"source_patch_size={source_patch_size}."
        )
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}.")

    scanline = (source_patch_size - window_size) // stride + 1
    offsets = np.arange(scanline, dtype=np.float32) * stride
    sy, sx = np.meshgrid(offsets, offsets, indexing="ij")  # sy major, sx minor
    positions = np.stack((sy.ravel(), sx.ravel()), axis=-1)  # (scanline**2, 2)
    return positions.astype(np.float32)


@dataclass(frozen=True)
class SlidingWindowCropMargins:
    """Spatial margins excluded when sampling source-patch origins.

    Alias of :class:`BSD500CropMargins` kept for a self-contained API.
    """

    top: int = 15
    left: int = 4
    right: int = 4
    bottom: int = 4


class SlidingWindowStream:
    """Sample random whitened sliding-window videos on demand.

    Mirrors :class:`data.dataset.Layer1ClipStream` and
    :class:`data.bsd500_video.BSD500ClipStream`:

    * ``sample_raw_batch(n_videos)`` -> ``(B, T, W, W)`` raw float32 (CPU).
    * ``sample_batch(n_videos)`` -> whitened ``(B, T, M)`` on the whitening
      device.

    Construction loads all stills into RAM once (numpy, CPU). Whitening is
    applied per-frame in :meth:`sample_batch`; the whitening patch size must
    equal ``window_size``.
    """

    def __init__(
        self,
        images: np.ndarray | str | Path,
        whitening: _transforms.Whitening,
        *,
        source_patch_size: int = config.LAYER1_SLIDING_SOURCE_PATCH,
        window_size: int = config.LAYER1_SLIDING_WINDOW,
        stride: int = config.LAYER1_SLIDING_STRIDE,
        batch_size: int = config.LAYER1_BATCH_SIZE,
        margins: BSD500CropMargins | None = None,
        seed: int = config.SEED,
        image_size: int = config.BSD500_IMAGE_SIZE,
    ) -> None:
        if isinstance(images, (str, Path)):
            images = images_to_array(images, size=image_size)
        images = np.asarray(images, dtype=np.float32)
        if images.ndim != 3:
            raise ValueError(
                f"images must have shape (N, H, W), got {images.shape}."
            )
        self.images = images
        self.whitening = whitening
        if whitening.patch_size != window_size:
            raise ValueError(
                f"window_size={window_size} does not match the learned "
                f"whitening patch size {whitening.patch_size}."
            )
        self.source_patch_size = int(source_patch_size)
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.batch_size = int(batch_size)
        self.margins = margins or BSD500CropMargins(
            top=config.CROP_MARGIN_TOP,
            left=config.CROP_MARGIN_LR,
            right=config.CROP_MARGIN_LR,
            bottom=config.CROP_MARGIN_BOTTOM,
        )
        self.rng = np.random.default_rng(seed)
        self.image_size = int(image_size)

    def sample_raw_batch(self, n_videos: int | None = None) -> np.ndarray:
        """Return ``(B, T, window, window)`` raw videos (float32, CPU)."""
        count = self.batch_size if n_videos is None else int(n_videos)
        if count <= 0:
            raise ValueError(f"n_videos must be positive, got {count}.")
        return sample_sliding_window_videos(
            self.images,
            count,
            source_patch_size=self.source_patch_size,
            window_size=self.window_size,
            stride=self.stride,
            rng=self.rng,
            margins=self.margins,
        )

    def sample_batch(self, n_videos: int | None = None) -> Tensor:
        """Return a whitened ``(B, T, M)`` batch on the whitening device."""
        clips = self.sample_raw_batch(n_videos)
        clips_t = torch.from_numpy(clips)
        return self.whitening.whiten(clips_t)
