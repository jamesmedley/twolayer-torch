"""CLI to convert images (directory or zip) into a fast array representation.

Run from the ``twolayer-torch`` directory:

    python scripts/convert_images.py --source <image-dir-or-zip> --output <out-dir>

The script decodes each image to grayscale float32 in [0, 1] and writes one
``.npy`` per image into ``--output`` (default ``twolayer-torch/images-npy``).

By default images are stored at full resolution (no resize). Pass ``--size`` to
resize each image to a canonical ``(size, size)`` square.

``--source`` may be a directory of images or a ``.zip`` archive of images
(the archive is read in place and is not extracted to disk).

Supported extensions (case-insensitive): .jpg, .jpeg, .png, .bmp, .tif, .tiff.

Rotation is applied at sampling time, so no rotation is baked into the stored
``.npy`` files.

Existing files are skipped unless ``--overwrite`` is passed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the package root (twolayer-torch) is importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from data.image_io import convert_images_to_npy, load_npy_dir


_DEFAULT_EXTENSIONS = ".jpg .jpeg .png .bmp .tif .tiff"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert images (directory or zip) to a fast array representation.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory of images, or a .zip archive of images, to convert.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for .npy files. Defaults to images-npy.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Canonical square size for each still. When omitted (default) "
        "images are stored at full resolution (no resize).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help="Random seed (reserved for future use).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.source.exists():
        raise SystemExit(f"Image source not found: {args.source}")

    if args.output is None:
        args.output = Path(__file__).resolve().parent.parent / "images-npy"
    args.output.mkdir(parents=True, exist_ok=True)

    written = convert_images_to_npy(
        args.source,
        args.output,
        size=args.size,
        overwrite=args.overwrite,
    )
    print(f"Converted {len(written)} images to .npy in {args.output}")
    try:
        arr = load_npy_dir(args.output)
        print(f"Loaded array: shape={arr.shape}, dtype={arr.dtype}, "
              f"min={arr.min():.4f}, max={arr.max():.4f}")
    except ValueError:
        print(f"Loaded {len(written)} .npy files with mixed shapes "
              "(stored as individual arrays; dtype float32, range [0, 1])")


if __name__ == "__main__":
    main()
