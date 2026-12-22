"""Data loading, sampling, and whitening for the two-layer model."""

from .dataset import Layer1ClipStream
from .prefetch import PrefetchStream
from .sampling import CropMargins, sample_clips, sample_patches_from_chunk
from .transforms import (
    Whitening,
    WhiteningParams,
    learn_whitening,
    circular_mask_operators,
)
from .video_loading import (
    find_chunk_dir,
    load_raw_dataset,
    detect_data_source,
)
from .image_io import (
    list_images,
    load_image,
    images_to_array,
    load_npy_dir,
    lazy_load_npy_dir,
    NpyImageCollection,
    NpyImageWhiteningInput,
    convert_images_to_npy,
    images_to_whitening_input,
)
from .bsd500_video import (
    BSD500ClipStream,
    BSD500CropMargins,
    make_circular_mask,
    sample_bsd500_clips,
)
from .sliding_window import (
    SlidingWindowStream,
    get_window_positions,
    raster_discontinuity_mask,
    sample_sliding_window_videos,
)

__all__ = [
    "PrefetchStream",
    "CropMargins",
    "Layer1ClipStream",
    "Whitening",
    "WhiteningParams",
    "circular_mask_operators",
    "find_chunk_dir",
    "detect_data_source",
    "learn_whitening",
    "load_raw_dataset",
    "sample_clips",
    "sample_patches_from_chunk",
    # Generic image support (additive; existing API unchanged)
    "list_images",
    "load_image",
    "images_to_array",
    "load_npy_dir",
    "lazy_load_npy_dir",
    "NpyImageCollection",
    "NpyImageWhiteningInput",
    "convert_images_to_npy",
    "images_to_whitening_input",
    "BSD500ClipStream",
    "BSD500CropMargins",
    "make_circular_mask",
    "sample_bsd500_clips",
    # Sliding-window support (additive; existing API unchanged)
    "sample_sliding_window_videos",
    "raster_discontinuity_mask",
    "get_window_positions",
    "SlidingWindowStream",
]
