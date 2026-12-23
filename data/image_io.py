"""Image IO and conversion utilities.

Converts images in a directory (or a ``.zip`` archive of images) into a
familiar, fast-to-load array representation.

* ``list_images(source)`` returns sorted image paths (directory) or member
  names (``.zip`` archive).
* ``load_image(source, entry, size=None)`` decodes one image as grayscale
  float32 in [0, 1]. When ``size`` is given the image is resized to
  ``(size, size)`` with bilinear filtering; when ``None`` (default) full
  resolution is kept.
* ``convert_images_to_npy(source, output_dir, size=None, overwrite=False)``
  writes one ``.npy`` per image into ``output_dir``.
* ``load_npy_dir(npydir)`` loads all ``.npy`` files into ``(N, H, W)`` float32.
* ``images_to_whitening_input(images)`` reshapes ``(N, H, W)`` to
  ``(N, 1, H, W)`` for whitening.

Rotation is applied at sampling time, not baked into stored files.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - Pillow is only needed for conversion
    raise ImportError(
        "Pillow is required to read images. Install it with `pip install Pillow`."
    ) from exc

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _is_zip(source: str | Path) -> bool:
    return Path(source).suffix.lower() == ".zip"


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in _IMAGE_EXTENSIONS


def list_images(source: str | Path) -> list[Path | str]:
    """Return sorted image entries under ``source``.

    For a directory, returns sorted ``Path`` objects. For a ``.zip`` archive,
    returns sorted member-name strings for entries matching image extensions.
    The archive is not extracted to disk.
    """
    root = Path(source)
    if _is_zip(root):
        if not zipfile.is_zipfile(root):
            raise FileNotFoundError(f"Not a valid zip archive: {root}")
        with zipfile.ZipFile(root) as zf:
            members = sorted(
                m for m in zf.namelist() if _is_image_path(Path(m))
            )
        return members
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {root}")
    return sorted(p for p in root.iterdir() if p.is_file() and _is_image_path(p))


def _open_image(source: str | Path, entry: Path | str) -> Image.Image:
    """Open one image entry as a PIL image (lazily decoded)."""
    root = Path(source)
    if _is_zip(root):
        with zipfile.ZipFile(root) as zf:
            with zf.open(entry) as fh:
                data = BytesIO(fh.read())
        return Image.open(data)
    return Image.open(entry)


def load_image(
    source: str | Path, entry: Path | str, size: int | None = None
) -> np.ndarray:
    """Load one image as grayscale float32 in [0, 1].

    ``entry`` is a ``Path`` for directories or a member-name string for zips.
    RGB images are converted to luminance with PIL ``'L'``. When ``size`` is
    given the image is resized to ``(size, size)`` with bilinear filtering;
    when ``None`` (default) full resolution is kept.
    """
    with _open_image(source, entry) as im:
        im = im.convert("L")
        if size is not None:
            im = im.resize((size, size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr


def images_to_array(
    source: str | Path, size: int | None = None
) -> np.ndarray:
    """Load all images under ``source`` into a single ``(N, H, W)`` float32 array."""
    entries = list_images(source)
    if not entries:
        raise FileNotFoundError(f"No images found in {source}.")
    arrays = [load_image(source, e, size=size) for e in entries]
    return np.stack(arrays, axis=0).astype(np.float32, copy=False)


def _out_name(entry: Path | str) -> str:
    """Derive a collision-safe ``.npy`` stem from an image entry."""
    if isinstance(entry, Path):
        stem = entry.stem
    else:
        # Zip member: sanitize path separators to avoid collisions between
        # members in different subfolders with the same basename.
        stem = Path(entry).stem.replace("/", "_").replace("\\", "_")
    return f"{stem}.npy"


def convert_images_to_npy(
    source: str | Path,
    output_dir: str | Path,
    size: int | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Convert every image under ``source`` to a ``.npy`` file in ``output_dir``.

    ``source`` may be a directory or a ``.zip`` archive of images.
    Returns the list of written ``.npy`` paths (sorted by original stem).
    Existing files are skipped unless ``overwrite=True``.
    """
    src = Path(source)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for entry in list_images(src):
        out = dst / _out_name(entry)
        if out.exists() and not overwrite:
            written.append(out)
            continue
        arr = load_image(src, entry, size=size)
        np.save(out, arr)
        written.append(out)
    written.sort(key=lambda p: p.stem)
    return written


def images_to_whitening_input(images: np.ndarray) -> np.ndarray:
    """Reshape ``(N, H, W)`` stills to ``(N, 1, H, W)`` for whitening.

    ``learn_whitening`` expects ``(n_chunks, T, H, W)`` and samples spatial
    patches from frame 0 of a random chunk. Passing ``T=1`` stills reuses that
    path unchanged: it learns a spatial whitening transform from random patches
    across the stills, which is exactly what is desired for static input.
    """
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"images must have shape (N, H, W), got {arr.shape}.")
    return arr[:, None, :, :]


def load_npy_dir(npydir: str | Path) -> np.ndarray:
    """Load all ``.npy`` stills from ``npydir`` into ``(N, H, W)`` float32."""
    root = Path(npydir)
    paths = sorted(root.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No .npy files found in {npydir}.")
    arrays = [np.load(p).astype(np.float32, copy=False) for p in paths]
    return np.stack(arrays, axis=0)


class NpyImageCollection:
    """Memory-mapped, lazy access to same-shaped ``.npy`` stills.

    Scans ``*.npy`` files under ``npydir`` at construction time but loads
    nothing into memory. Individual images are loaded on demand via
    :meth:`load_one` or :meth:`load_batch`, which return NumPy arrays backed by
    ``mmap_mode='r'`` so only the touched pages are resident.

    Use this instead of :func:`load_npy_dir` for datasets too large to hold in
    RAM (e.g. 100k+ full-resolution stills).
    """

    def __init__(self, npydir: str | Path) -> None:
        root = Path(npydir)
        self.paths = sorted(root.glob("*.npy"))
        if not self.paths:
            raise FileNotFoundError(f"No .npy files found in {npydir}.")
        first = np.load(self.paths[0], mmap_mode="r")
        if first.ndim != 2:
            raise ValueError(
                f"npy files must have shape (H, W), got {first.shape}."
            )
        self.shape = (len(self.paths),) + first.shape
        self.dtype = np.float32
        self._ndim = 3
        # Reusable buffer for load_batch to avoid re-allocating a new (B, H, W)
        # array on every call.
        self._batch_buffer: np.ndarray | None = None

    @property
    def ndim(self) -> int:
        return self._ndim

    def __len__(self) -> int:
        return len(self.paths)

    def load_one(self, index: int) -> np.ndarray:
        """Load a single still ``(H, W)`` as a read-only memory-mapped array."""
        return np.load(self.paths[index], mmap_mode="r").astype(
            np.float32, copy=False
        )

    def load_batch(self, indices) -> np.ndarray:
        """Load ``(B, H, W)`` for the given indices (array or iterable)."""
        idx = list(indices)
        n = len(idx)
        h, w = self.shape[1], self.shape[2]
        if self._batch_buffer is None or self._batch_buffer.shape[0] < n:
            self._batch_buffer = np.empty((n, h, w), dtype=np.float32)
        buffer = self._batch_buffer[:n]
        for j, i in enumerate(idx):
            buffer[j] = self.load_one(i)
        return buffer.copy()


def lazy_load_npy_dir(npydir: str | Path) -> NpyImageCollection:
    """Return a lazy :class:`NpyImageCollection` over ``.npy`` files in ``npydir``."""
    return NpyImageCollection(npydir)


class NpyImageWhiteningInput:
    """Present an :class:`NpyImageCollection` as ``(N, 1, H, W)`` for whitening.

    ``learn_whitening`` expects ``(n_chunks, T, H, W)`` and samples spatial
    patches from frame 0 of a random chunk. Wrapping stills this way reuses that
    path unchanged (``T=1``) without materialising the full ``(N, 1, H, W)``
    array in memory: each still is memory-mapped and loaded one at a time.
    """

    def __init__(self, collection: NpyImageCollection) -> None:
        self.collection = collection
        self.shape = (len(collection), 1, *collection.shape[1:])
        self.dtype = np.float32
        self._ndim = 4

    @property
    def ndim(self) -> int:
        return self._ndim

    def __len__(self) -> int:
        return len(self.collection)

    def __getitem__(self, index: int) -> np.ndarray:
        """Return still ``index`` as ``(1, H, W)`` (memory-mapped)."""
        if hasattr(self.collection, "load_one"):
            return self.collection.load_one(index)[None, ...]
        return np.asarray(self.collection[index])[None, ...]


