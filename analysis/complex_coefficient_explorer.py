"""Standalone complex-coefficient explorer for the layer-1 sparse-coding basis.

A single-script, lightweight GUI (tkinter + numpy only) that renders a learned
complex basis function multiplied by a user-controlled complex coefficient
``c = a * exp(i * phi)``.

The reconstruction used by the model is::

    x_hat = Re(conj(z) * A),   z = a * exp(i * phi)

so ``amplitude`` scales pattern contrast (0 -> blank) and ``phase`` interpolates
between the real (cosine-like) and imaginary (sine-like) quadrature parts, which
for Gabor-like filters appears as a spatial phase shift.

Usage (from the repo root)::

    python analysis/complex_coefficient_explorer.py

Optional arguments:
    --checkpoints DIR   directory containing A.npy (+ whitening_patch*.npz)
    --basis PATH        explicit path to an A.npy (.npy, complex)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except Exception as exc:  # pragma: no cover - tkinter missing at runtime
    raise SystemExit(
        "tkinter is required to run the complex-coefficient explorer. "
        f"Import failed: {exc}"
    )

DEFAULT_AMPLITUDE_MAX = 10.0
PHASE_MIN = -math.pi
PHASE_MAX = math.pi
UPSCALE = 4  # nearest-neighbour magnification of the patch image


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_basis(path: Path) -> np.ndarray:
    """Load a complex basis from ``.npy``.

    Accepts shapes ``(M, N)`` or ``(M, 1, N)`` and returns ``(M, N)`` complex.
    """
    values = np.load(path)
    if values.ndim == 3:
        if values.shape[1] != 1:
            raise ValueError(
                f"Expected basis with shape (M, 1, N) or (M, N), got {values.shape}."
            )
        values = values[:, 0, :]
    if values.ndim != 2:
        raise ValueError(
            f"Expected basis with shape (M, N), got {values.shape}."
        )
    if not np.iscomplexobj(values):
        raise ValueError(f"Basis file {path} is not complex-valued.")
    return np.asarray(values, dtype=np.complex128)


def find_whitening(checkpoints_dir: Path) -> Path | None:
    """Locate a ``whitening_patch*.npz`` file in a directory, if present."""
    if not checkpoints_dir.is_dir():
        return None
    matches = sorted(checkpoints_dir.glob("whitening_patch*.npz"))
    return matches[0] if matches else None


def load_whitening(path: Path) -> tuple[np.ndarray, int] | None:
    """Load ``dewhiten_matrix`` and ``patch_sz`` from a whitening ``.npz``.

    Returns ``None`` if the file is missing or lacks the needed keys.
    """
    if path is None or not path.is_file():
        return None
    try:
        with np.load(path) as data:
            dewhiten = np.asarray(data["dewhiten_matrix"], dtype=np.float64)
            patch_size = int(data["patch_sz"])
    except Exception:
        return None
    return dewhiten, patch_size


def dewhiten_basis(
    A: np.ndarray,
    dewhiten: np.ndarray | None,
    patch_size: int | None,
) -> np.ndarray | None:
    """Map a whitened basis ``(M, N)`` to pixel space ``(P, P, N)``.

    Returns ``None`` when dewhitening is unavailable (missing whitening file or
    non-square whitened dimensionality that cannot be reshaped).
    """
    if dewhiten is None or patch_size is None:
        return None
    if A.shape[0] != dewhiten.shape[1]:
        return None
    dewhitened = dewhiten @ A  # (P*P, N)
    n_pixels = dewhitened.shape[0]
    side = int(math.isqrt(n_pixels))
    if side * side != n_pixels or side != patch_size:
        return None
    return dewhitened.reshape(side, side, A.shape[1])


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def coefficient_image(patch: np.ndarray, amplitude: float, phase: float) -> np.ndarray:
    """Compute ``Re(conj(c) * patch)`` with ``c = a * exp(i * phi)``."""
    c = amplitude * complex(math.cos(phase), math.sin(phase))
    return np.real(np.conj(c) * patch)


def normalize_to_uint8(img: np.ndarray, vmax: float) -> np.ndarray:
    """Scale ``img`` in ``[-vmax, vmax]`` to ``uint8`` in ``[0, 255]``."""
    if vmax <= 0:
        vmax = 1.0
    scaled = np.clip(img, -vmax, vmax) / vmax  # [-1, 1]
    scaled = (scaled + 1.0) / 2.0  # [0, 1]
    return np.rint(scaled * 255.0).astype(np.uint8)


def upscale_nearest(arr: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour upscale a 2D array by ``factor``."""
    return np.repeat(np.repeat(arr, factor, axis=0), factor, axis=1)


def image_to_ppm(gray_uint8: np.ndarray) -> bytes:
    """Encode a grayscale ``uint8`` image as PPM (P6) bytes."""
    h, w = gray_uint8.shape
    rgb = np.stack([gray_uint8, gray_uint8, gray_uint8], axis=-1)
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    return header + rgb.tobytes()


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class ComplexCoefficientExplorer(tk.Tk):
    def __init__(
        self,
        basis_path: Path,
        checkpoints_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.title("Complex Coefficient Explorer — Layer-1 Basis")
        self.resizable(False, False)

        self.basis_path = basis_path
        self.checkpoints_dir = checkpoints_dir
        self.upscale = UPSCALE

        # ---- Load data --------------------------------------------------
        self.A = load_basis(basis_path)  # (M, N) complex
        self.n_features = int(self.A.shape[1])

        whiten_path = find_whitening(checkpoints_dir) if checkpoints_dir else None
        whitening = load_whitening(whiten_path) if whiten_path else None
        dewhiten = whitening[0] if whitening else None
        patch_size = whitening[1] if whitening else None

        self.basis_pixel = dewhiten_basis(self.A, dewhiten, patch_size)
        self.using_pixel_space = self.basis_pixel is not None

        # Per-basis scale (matches analyse.py: each filter is shown at its own
        # max magnitude). amplitude=1 => full contrast of the selected filter.
        self.vmax = 1.0

        # ---- State ------------------------------------------------------
        self.index_var = tk.IntVar(value=0)
        self.amplitude_var = tk.DoubleVar(value=1.0)
        self.phase_var = tk.DoubleVar(value=0.0)

        self.photo = None  # persistent PhotoImage reference
        self.canvas_image_id = None

        # ---- UI ---------------------------------------------------------
        self._build_ui()
        self._render()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 6}

        # Header / info
        info_frame = ttk.Frame(self)
        info_frame.pack(fill="x", **pad)
        space = "pixel (dewhitened)" if self.using_pixel_space else "whitened (raw)"
        ttk.Label(
            info_frame,
            text=(
                f"Basis: {self.basis_path.name}  |  "
                f"{self.n_features} basis functions  |  render space: {space}"
            ),
        ).pack(side="left")

        # Controls: index entry + load button
        ctrl = ttk.Frame(self)
        ctrl.pack(fill="x", **pad)

        ttk.Label(ctrl, text="Basis index:").pack(side="left")
        self.index_entry = ttk.Entry(ctrl, width=6, textvariable=self.index_var)
        self.index_entry.pack(side="left", padx=(4, 8))
        self.index_entry.bind("<Return>", lambda _e: self._apply_index())
        ttk.Button(ctrl, text="Go", command=self._apply_index).pack(side="left")
        ttk.Button(ctrl, text="Load basis file…", command=self._load_file).pack(
            side="left", padx=(12, 0)
        )
        self.index_info = ttk.Label(ctrl, text=f"of {self.n_features}")
        self.index_info.pack(side="left", padx=(8, 0))

        # Sliders: amplitude + phase
        slider_frame = ttk.LabelFrame(self, text="Complex coefficient c = a * exp(i * phi)")
        slider_frame.pack(fill="x", **pad)

        amp_row = ttk.Frame(slider_frame)
        amp_row.pack(fill="x", pady=(4, 2))
        ttk.Label(amp_row, text="Amplitude a (0 -> 10):").pack(side="left")
        self.amp_scale = ttk.Scale(
            amp_row,
            from_=0.0,
            to=DEFAULT_AMPLITUDE_MAX,
            orient="horizontal",
            variable=self.amplitude_var,
            command=lambda _v: self._render(),
        )
        self.amp_scale.pack(side="left", fill="x", expand=True, padx=(8, 4))
        self.amp_label = ttk.Label(amp_row, text="1.00", width=6)
        self.amp_label.pack(side="left")
        self.amplitude_var.trace_add("write", self._on_amp_change)

        phase_row = ttk.Frame(slider_frame)
        phase_row.pack(fill="x", pady=(2, 6))
        ttk.Label(phase_row, text="Phase phi (-pi -> pi):").pack(side="left")
        self.phase_scale = ttk.Scale(
            phase_row,
            from_=PHASE_MIN,
            to=PHASE_MAX,
            orient="horizontal",
            variable=self.phase_var,
            command=lambda _v: self._render(),
        )
        self.phase_scale.pack(side="left", fill="x", expand=True, padx=(8, 4))
        self.phase_label = ttk.Label(phase_row, text="0.00 rad (0°)", width=14)
        self.phase_label.pack(side="left")
        self.phase_var.trace_add("write", self._on_phase_change)

        # Canvas for the image
        canvas_frame = ttk.Frame(self)
        canvas_frame.pack(**pad)
        self.canvas = tk.Canvas(canvas_frame, width=32 * self.upscale, height=32 * self.upscale, bg="#222222")
        self.canvas.pack()
        self.canvas_image_id = self.canvas.create_image(0, 0, anchor="nw")

        # Status / readouts
        status_frame = ttk.Frame(self)
        status_frame.pack(fill="x", **pad)
        self.status_var = tk.StringVar(value="")
        ttk.Label(status_frame, textvariable=self.status_var).pack(side="left")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _on_amp_change(self, *_args) -> None:
        val = self.amplitude_var.get()
        self.amp_label.config(text=f"{val:.2f}")
        self._render()

    def _on_phase_change(self, *_args) -> None:
        val = self.phase_var.get()
        self.phase_label.config(text=f"{val:.2f} rad ({math.degrees(val):.0f}°)")
        self._render()

    def _apply_index(self) -> None:
        try:
            idx = int(self.index_var.get())
        except tk.TclError:
            self.index_var.set(0)
            return
        idx = max(0, min(idx, self.n_features - 1))
        self.index_var.set(idx)
        self.index_info.config(text=f"of {self.n_features}")
        self._render()

    def _load_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Load basis function file",
            filetypes=[("NumPy files", "*.npy"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            new_A = load_basis(Path(path))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Failed to load basis", str(exc))
            return

        self.A = new_A
        self.n_features = int(self.A.shape[1])
        self.basis_path = Path(path)

        # Try to load a whitening file sitting next to the new basis.
        candidate = Path(path).parent / "whitening_patch*.npz"
        import glob as _glob

        matches = sorted(_glob.glob(str(candidate)))
        whiten_path = Path(matches[0]) if matches else None
        whitening = load_whitening(whiten_path) if whiten_path else None
        dewhiten = whitening[0] if whitening else None
        patch_size = whitening[1] if whitening else None

        self.basis_pixel = dewhiten_basis(self.A, dewhiten, patch_size)
        self.using_pixel_space = self.basis_pixel is not None

        space = "pixel (dewhitened)" if self.using_pixel_space else "whitened (raw)"
        global_maxabs = (
            float(np.max(np.abs(self.basis_pixel)))
            if self.using_pixel_space
            else float(np.max(np.abs(self.A)))
        )
        self.vmax = DEFAULT_AMPLITUDE_MAX * global_maxabs if global_maxabs > 0 else 1.0

        # Clamp current index into range and reset sliders to a neutral state.
        self.index_var.set(min(self.index_var.get(), self.n_features - 1))
        self.amplitude_var.set(1.0)
        self.phase_var.set(0.0)

        title_space = "pixel (dewhitened)" if self.using_pixel_space else "whitened (raw)"
        self.title(f"Complex Coefficient Explorer — {path} [{title_space}]")
        for child in self.winfo_children():
            if isinstance(child, ttk.Frame):
                for grand in child.winfo_children():
                    if isinstance(grand, ttk.Label) and grand.winfo_class() == "TLabel":
                        pass  # info label updated below
        # Refresh the info label (rebuilt text).
        self._refresh_info_label(title_space)
        self.index_info.config(text=f"of {self.n_features}")
        self._render()

    def _refresh_info_label(self, space: str) -> None:
        # Find the top-level info label and rewrite it.
        info_frame = self.winfo_children()[0]
        for widget in info_frame.winfo_children():
            if isinstance(widget, ttk.Label):
                widget.config(
                    text=(
                        f"Basis: {self.basis_path.name}  |  "
                        f"{self.n_features} basis functions  |  render space: {space}"
                    )
                )
                break

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _render(self) -> None:
        idx = max(0, min(self.index_var.get(), self.n_features - 1))
        amplitude = float(self.amplitude_var.get())
        phase = float(self.phase_var.get())

        basis_src = self.basis_pixel if self.using_pixel_space else self.A
        patch = basis_src[:, :, idx]
        # Per-basis scale: amplitude=1 => full contrast of this filter;
        # lower amplitude => dimmer (closer to mid-grey), higher => saturates.
        basis_maxabs = float(np.max(np.abs(patch)))
        vmax = basis_maxabs if basis_maxabs > 0 else 1.0

        img = coefficient_image(patch, amplitude, phase)
        gray = normalize_to_uint8(img, vmax)
        gray = upscale_nearest(gray, self.upscale)

        ppm = image_to_ppm(gray)
        photo = tk.PhotoImage(width=gray.shape[1], height=gray.shape[0], data=ppm, format="PPM")
        self.photo = photo  # keep reference (prevents GC)
        self.canvas.itemconfig(self.canvas_image_id, image=photo)
        self.canvas.config(width=gray.shape[1], height=gray.shape[0])

        # Status readout
        space = "pixel" if self.using_pixel_space else "whitened"
        self.status_var.set(
            f"index={idx} / {self.n_features}  |  "
            f"a={amplitude:.2f}  phi={phase:+.2f} rad ({math.degrees(phase):+.0f}°)  |  "
            f"render space: {space}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explore how amplitude and phase scale a complex basis function.",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=None,
        help="Directory containing A.npy (+ optional whitening_patch*.npz). "
        "Defaults to analysis/checkpoints relative to this script.",
    )
    parser.add_argument(
        "--basis",
        type=Path,
        default=None,
        help="Explicit path to an A.npy file. Overrides --checkpoints/A.npy.",
    )
    return parser.parse_args()


def resolve_defaults(args: argparse.Namespace) -> tuple[Path, Path | None]:
    here = Path(__file__).resolve().parent
    if args.basis is not None:
        basis_path = args.basis
        checkpoints_dir = args.checkpoints if args.checkpoints is not None else here
    else:
        checkpoints_dir = (
            args.checkpoints
            if args.checkpoints is not None
            else (here / "checkpoints")
        )
        basis_path = checkpoints_dir / "A.npy"
    return basis_path, checkpoints_dir


def main() -> None:
    args = parse_args()
    basis_path, checkpoints_dir = resolve_defaults(args)
    if not basis_path.is_file():
        raise SystemExit(f"Basis file not found: {basis_path}")

    app = ComplexCoefficientExplorer(basis_path=basis_path, checkpoints_dir=checkpoints_dir)
    app.mainloop()


if __name__ == "__main__":
    main()
