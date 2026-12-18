"""Shared, stateless tensor operations for the two-layer model.

Penalty functions return elementwise values. The corresponding ``*_grad``
functions return the derivative of the unscaled penalty with respect to the
input, so the same pairs can be reused by both layer 1 and layer 2.

"""

from __future__ import annotations

import math
import numpy as np
import torch
from torch import Tensor

import config


# ---------------------------------------------------------------------------
# Sparsity penalties
# ---------------------------------------------------------------------------
def cauchy_penalty(a: Tensor, sigma: float) -> Tensor:
    """Elementwise Cauchy sparsity penalty ``log(1 + (a / sigma) ** 2)``."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return torch.log1p((a / sigma).square())


def cauchy_penalty_grad(a: Tensor, sigma: float) -> Tensor:
    """Derivative of :func:`cauchy_penalty` with respect to ``a``.

    Returns ``2 * a / (sigma ** 2 + a ** 2)``.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return 2.0 * a / (sigma * sigma + a.square())


def laplace_penalty(v: Tensor, sigma: float = 1.0) -> Tensor:
    """Elementwise Laplace sparsity penalty ``abs(v) / sigma``.

    ``sigma`` is the Laplace scale parameter ``b``; default ``1.0`` keeps the
    call sites that do not pass a scale unchanged.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return v.abs() / sigma


def laplace_penalty_grad(v: Tensor, sigma: float = 1.0) -> Tensor:
    """Derivative of :func:`laplace_penalty` with respect to ``v``.

    Returns ``sign(v) / sigma`` (subgradient convention: ``sign(0) == 0``).
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return torch.sign(v) / sigma


# ---------------------------------------------------------------------------
# Slowness along time
# ---------------------------------------------------------------------------
def slowness_penalty(t: Tensor, time_dim: int = -2) -> Tensor:
    """Squared first differences along ``time_dim``.

    For ``t`` of shape ``(..., T, F)`` this returns ``(..., T - 1, F)``
    containing ``(t[1:] - t[:-1]) ** 2``. This matches ``sl`` in
    ``export-new.py``: the ``0.5 * beta`` factor used in the energy is applied
    by the layer module.
    """
    n_time = t.size(time_dim)
    if n_time < 2:
        shape = list(t.shape)
        shape[time_dim] = 0
        return t.new_empty(shape)

    diff = t.narrow(time_dim, 1, n_time - 1) - t.narrow(
        time_dim, 0, n_time - 1
    )
    return diff.square()


def slowness_penalty_grad(t: Tensor, time_dim: int = -2) -> Tensor:
    """Gradient of the summed slowness penalty with respect to ``t``.

    A single-frame input produces zeros.
    """
    n_time = t.size(time_dim)
    if n_time < 2:
        return torch.zeros_like(t)

    diff = t.narrow(time_dim, 1, n_time - 1) - t.narrow(
        time_dim, 0, n_time - 1
    )
    grad = torch.zeros_like(t)
    grad.narrow(time_dim, 0, n_time - 1).sub_(2.0 * diff)
    grad.narrow(time_dim, 1, n_time - 1).add_(2.0 * diff)
    return grad


# ---------------------------------------------------------------------------
# Phase-linearity along time
# ---------------------------------------------------------------------------
def sl_phi_penalty(phi: Tensor, time_dim: int = -2) -> Tensor:
    """Cyclic phase-linearity penalty ``2 * (1 - cos(delta[t]))``.

    For ``phi`` of shape ``(..., T, N)`` this returns ``(..., T, N)``
    containing the cyclic second difference

        delta[t] = phi[(t+1) % T] - 2 * phi[t] + phi[(t-1) % T]

    and the penalty

        penalty[t] = 2 * (1 - cos(delta[t]))

    for every frame ``t = 0 .. T - 1``, including the wrap-around transitions
    between the last and first frames.

    This is appropriate for rotational videos that sample ``[0, 2 * pi)``
    without duplicating the endpoint, where the frame after the last is the
    first.

    Properties:
    - Invariant to adding a constant phase offset to all samples.
    - Invariant to adding multiples of 2 * pi to individual samples.
    - Penalises changes in phase velocity (second differences), not phase
      velocity itself, and does not prescribe a preferred phase gradient or
      winding number.
    - Linear phase trajectories with integer winding numbers over one
      complete rotation have zero penalty.

    The caller applies the weight (``beta_phi``) and ``.sum()``.
    """
    n_time = phi.size(time_dim)
    if n_time == 0:
        return phi.new_empty(phi.shape)

    phi_next = torch.roll(phi, shifts=-1, dims=time_dim)  # phi[(t+1) % T]
    phi_prev = torch.roll(phi, shifts=1, dims=time_dim)   # phi[(t-1) % T]
    delta = phi_next - 2.0 * phi + phi_prev
    return 2.0 * (1.0 - torch.cos(delta))


def sl_phi_penalty_grad(phi: Tensor, time_dim: int = -2) -> Tensor:
    """Gradient of the summed cyclic phase-linearity penalty w.r.t. ``phi``.

    For ``phi`` of shape ``(..., T, N)`` returns shape ``(..., T, N)`` with

        grad_phi[s] = 2 * ( sin(delta[s-1]) - 2 * sin(delta[s]) + sin(delta[s+1]) )

    where all indices are cyclic (mod ``T``). Every frame, including the
    first and last, receives gradient contributions from its cyclic
    neighbours.

    This is the positive energy gradient
    ``d(sum_t 2 * (1 - cos(delta[t]))) / dphi[s]``.
    """
    n_time = phi.size(time_dim)
    if n_time == 0:
        return torch.zeros_like(phi)

    phi_next = torch.roll(phi, shifts=-1, dims=time_dim)
    phi_prev = torch.roll(phi, shifts=1, dims=time_dim)
    delta = phi_next - 2.0 * phi + phi_prev
    sin_delta = torch.sin(delta)

    grad = 2.0 * (
        torch.roll(sin_delta, shifts=1, dims=time_dim)
        - 2.0 * sin_delta
        + torch.roll(sin_delta, shifts=-1, dims=time_dim)
    )
    return grad


# ---------------------------------------------------------------------------
# All-pairs amplitude consistency along time
# ---------------------------------------------------------------------------
def amplitude_consistency_penalty(a: Tensor, time_dim: int = -2) -> Tensor:
    """Per-element within-video amplitude variance ``(2/T) * (a - mean_a)**2``.

    Equivalent to the all-pairs amplitude consistency
    ``(1/T**2) * sum_t sum_s (a(t) - a(s))**2`` (Eq. 1 of Experiment 1).
    Returns shape matching ``a``; summing over all dims gives the scalar Linv.
    """
    n_time = a.size(time_dim)
    if n_time < 2:
        return a.new_zeros(a.shape)
    mean_a = a.mean(dim=time_dim, keepdim=True)
    return (2.0 / n_time) * (a - mean_a).square()


def amplitude_consistency_penalty_grad(a: Tensor, time_dim: int = -2) -> Tensor:
    """Gradient of the summed amplitude-consistency penalty w.r.t. ``a``.

    Returns ``(4/T) * (a - mean_a)``, matching :func:`slowness_penalty_grad`'s
    convention of differentiating the summed penalty.
    """
    n_time = a.size(time_dim)
    if n_time < 2:
        return torch.zeros_like(a)
    mean_a = a.mean(dim=time_dim, keepdim=True)
    return (4.0 / n_time) * (a - mean_a)


# ---------------------------------------------------------------------------
# Masked slowness along time (sliding-window videos)
# ---------------------------------------------------------------------------
def slowness_penalty_masked(
    t: Tensor, mask: Tensor | np.ndarray, time_dim: int = -2
) -> Tensor:
    """Squared first differences along ``time_dim`` with excluded transitions.

    Like :func:`slowness_penalty` but transitions where ``mask`` is ``False``
    (raster-scan discontinuities in sliding-window videos) contribute zero.
    ``mask`` has shape ``(T - 1,)`` aligned with the diff axis.
    """
    n_time = t.size(time_dim)
    if n_time < 2:
        shape = list(t.shape)
        shape[time_dim] = 0
        return t.new_empty(shape)

    mask_t = torch.as_tensor(mask, dtype=t.dtype, device=t.device)
    if mask_t.shape != (n_time - 1,):
        raise ValueError(
            f"mask must have shape ({n_time - 1},), got {tuple(mask_t.shape)}."
        )

    diff = t.narrow(time_dim, 1, n_time - 1) - t.narrow(
        time_dim, 0, n_time - 1
    )
    broadcast = [1] * t.ndim
    broadcast[time_dim] = n_time - 1
    m = mask_t.reshape(broadcast)
    return diff.square() * m


def slowness_penalty_masked_grad(
    t: Tensor, mask: Tensor | np.ndarray, time_dim: int = -2
) -> Tensor:
    """Gradient of the summed masked slowness penalty w.r.t. ``t``.

    Excluded transitions contribute zero gradient.
    """
    n_time = t.size(time_dim)
    if n_time < 2:
        return torch.zeros_like(t)

    mask_t = torch.as_tensor(mask, dtype=t.dtype, device=t.device)
    if mask_t.shape != (n_time - 1,):
        raise ValueError(
            f"mask must have shape ({n_time - 1},), got {tuple(mask_t.shape)}."
        )

    diff = t.narrow(time_dim, 1, n_time - 1) - t.narrow(
        time_dim, 0, n_time - 1
    )
    broadcast = [1] * t.ndim
    broadcast[time_dim] = n_time - 1
    m = mask_t.reshape(broadcast)

    grad = torch.zeros_like(t)
    term = 2.0 * diff * m
    grad.narrow(time_dim, 0, n_time - 1).sub_(term)
    grad.narrow(time_dim, 1, n_time - 1).add_(term)
    return grad


# ---------------------------------------------------------------------------
# Pixel-overlap-weighted spatial amplitude consistency (sliding-window videos)
# ---------------------------------------------------------------------------
def build_overlap_laplacian(
    positions: np.ndarray | torch.Tensor,
    window_size: int = config.LAYER1_SLIDING_WINDOW,
) -> tuple[np.ndarray, float]:
    """Build the graph Laplacian for pixel-overlap-weighted spatial consistency.

    Each node is a sliding window whose top-left position is given by ``positions``
    of shape ``(T, 2)`` in ``(y, x)`` order. The symmetric edge weight between two
    windows is the proportion of shared pixels:

        K_ts = max(0, W - |dy|) * max(0, W - |dx|) / (W * W)

    with denominator fixed at ``W * W`` (not IoU). Self-connections are removed
    by zeroing the diagonal. The graph Laplacian ``L = D - W`` and the total
    undirected edge weight ``S = sum_{t<s} K_ts`` are returned.

    Parameters
    ----------
    positions
        ``(T, 2)`` array of window top-left positions ``(y, x)``.
    window_size
        Side length of the square sliding window.

    Returns
    -------
    ``(laplacian, normalisation)`` where ``laplacian`` is ``(T, T)`` float32 and
    ``normalisation`` is ``S > 0``.
    """
    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(
            f"positions must have shape (T, 2), got {tuple(positions.shape)}."
        )
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}.")

    n_frames = positions.shape[0]
    y = positions[:, 0]
    x = positions[:, 1]

    dy = np.abs(y[:, None] - y[None, :])
    dx = np.abs(x[:, None] - x[None, :])

    overlap = np.maximum(0.0, window_size - dy) * np.maximum(
        0.0, window_size - dx
    )
    weight = overlap / float(window_size * window_size)

    # Remove self-connections.
    np.fill_diagonal(weight, 0.0)

    # Symmetrise (already symmetric; guard against float asymmetry).
    weight = 0.5 * (weight + weight.T)

    degree = weight.sum(axis=1)
    laplacian = np.diag(degree) - weight

    # Total undirected edge weight = half the sum of all off-diagonal weights.
    normalisation = float(0.5 * weight.sum())
    if normalisation <= 0:
        raise ValueError(
            "overlap normalisation is zero; check window_size/positions."
        )

    return laplacian.astype(np.float32), normalisation


def spatial_amplitude_consistency_penalty(
    amplitudes: Tensor,
    laplacian: Tensor | np.ndarray,
) -> Tensor:
    """Quadratic form ``sum_b sum_i a^T L a`` for overlap-weighted consistency.

    ``amplitudes`` has shape ``(B, T, N)``. Returns a scalar tensor equal to the
    summed (unnormalised) overlap-weighted amplitude disagreement. ``lambda`` and
    the normalisation ``S`` are applied by the caller (in ``Layer1``) to match the
    convention of the other amplitude modes.
    """
    batch, n_time, n_features = amplitudes.shape
    # amplitudes: (B, T, N). Treat each (b, i) as a row vector over time:
    # A[b, i, :] = amplitudes[b, :, i], shape (B, N, T).
    A = amplitudes.transpose(1, 2)

    lap_t = torch.as_tensor(
        laplacian, dtype=amplitudes.dtype, device=amplitudes.device
    )
    if lap_t.shape != (n_time, n_time):
        raise ValueError(
            f"laplacian must have shape ({n_time}, {n_time}), got {tuple(lap_t.shape)}."
        )

    # sum_{b,i} a[b,:,i]^T L a[b,:,i] = sum_{b,i,t} A[b,i,t] * (A @ L.T)[b,i,t]
    return (A * (A @ lap_t.t())).sum()


def spatial_amplitude_consistency_penalty_grad(
    amplitudes: Tensor,
    laplacian: Tensor | np.ndarray,
) -> Tensor:
    """Gradient of the summed overlap penalty w.r.t. ``amplitudes``.

    Returns ``2 * L a`` with shape ``(B, T, N)``.
    """
    batch, n_time, n_features = amplitudes.shape
    A = amplitudes.transpose(1, 2)  # (B, N, T)

    lap_t = torch.as_tensor(
        laplacian, dtype=amplitudes.dtype, device=amplitudes.device
    )
    if lap_t.shape != (n_time, n_time):
        raise ValueError(
            f"laplacian must have shape ({n_time}, {n_time}), got {tuple(lap_t.shape)}."
        )

    # A @ L: (B, N, T), [b,i,:] = a[b,:,i] @ L = (L a[b,:,i])^T (L symmetric)
    grad = (2.0 * (A @ lap_t)).transpose(1, 2)
    return grad


# ---------------------------------------------------------------------------
# Complex winding templates and energy
# ---------------------------------------------------------------------------
def winding_templates(
    T: int,
    K: tuple[int, ...],
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[Tensor, list[int]]:
    """Build cyclic complex winding templates.

    For each candidate winding number ``k`` (complete revolutions per video over
    ``T`` frames) the template is::

        v_k[t] = exp(i * 2 * pi * k * t / T),  t = 0 .. T-1

    Returns ``(V, k_values)`` where ``V`` has shape ``(len(k_values), T)`` and
    ``k_values`` is the subset of ``K`` that is not aliased under discrete
    sampling (candidates with ``|k| >= T/2`` are dropped). If no candidates
    remain, ``k_values = [0]`` is used.
    """
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device("cpu")

    k_values = [k for k in K if abs(k) * 2 < T] if T > 0 else [0]
    if not k_values:
        k_values = [0]

    t = torch.arange(T, dtype=dtype, device=device)
    omega = 2.0 * math.pi * torch.tensor(k_values, dtype=dtype, device=device) / T
    # omega[:, None] * t[None, :] -> (len(k_values), T)
    phase = omega.unsqueeze(1) * t.unsqueeze(0)
    V = torch.exp(1j * phase)
    return V, k_values


def winding_energy(
    z: Tensor,
    V: Tensor,
    k_values: list[int] | None = None,
) -> dict[str, Tensor]:
    """Normalised projection loss for complex winding templates.

    For each (batch, feature) pair the squared coefficient-trajectory norm
    ``||z||^2`` and the squared projections ``|v_k^H z|^2`` onto every candidate
    template are computed. The maximum squared projection is divided by
    ``T * ||z||^2`` and subtracted from one, yielding the normalised projection
    loss::

        L[b, j] = 1 - max_k |v_k^H z[b, :, j]|^2 / (T * ||z[b, :, j]||^2)

    Properties:
    - Scale-invariant for non-zero trajectories (ratio of two quadratics).
    - Exactly zero for a trajectory that matches any candidate template,
      regardless of amplitude.
    - Positive for trajectories matching no candidate template.
    - Positive and negative winding numbers are supported; the candidate
      chosen maximises the squared projection magnitude.
    - Independent of coefficient magnitude: it never encourages amplitudes
      towards zero.

    Zero-valued trajectories make the normalised expression undefined and are
    handled explicitly: an exactly zero trajectory gets loss ``0`` (an inactive
    feature is not penalised for failing to follow a winding trajectory) with
    zero gradient. Tiny floating-point excursions are clamped so the loss stays
    in ``[0, 1]``. Very small but non-zero trajectories have finite but
    potentially large gradients (inherent to the scale-invariant angular loss);
    this threshold behaviour is documented here rather than smoothed away.

    Parameters
    ----------
    z:
        Complex coefficients of shape ``(B, T, N)``.
    V:
        Winding templates of shape ``(len(k_values), T)`` from
        :func:`winding_templates`.
    k_values:
        The actual winding numbers corresponding to the columns of ``V``.
        When provided, ``selected_k`` is returned as these actual winding
        numbers rather than template-column indices.

    Returns
    -------
    dict with keys:
        ``E_wind``: scalar summed normalised winding energy (unweighted).
        ``E_wind_per_clip``: per-clip sum over features, shape ``(B,)``.
        ``selected_k``: selected actual winding number per (batch, feature),
            shape ``(B, N)``. Arbitrary for exactly-zero trajectories.
        ``loss``: per-trajectory normalised loss, shape ``(B, N)``.
    """
    B, T, N = z.shape
    K = V.shape[0]

    # (B, N, T) treating each (b, j) as a row over time.
    z_t = z.transpose(1, 2)  # (B, N, T)
    z_flat = z_t.reshape(B * N, T)  # (B*N, T)

    # Squared trajectory norm per (batch, feature).
    norm_sq = z_flat.abs().square().sum(dim=1)  # (B*N,)

    # Correlations with every template: (B*N, K) = z_flat @ V^H.
    V_H = torch.conj(V).T  # (T, K)
    corr = z_flat @ V_H  # (B*N, K)
    corr2 = corr.abs().square()  # (B*N, K)

    # Select the candidate maximising squared projection magnitude.
    max_corr2, selected_idx = torch.max(corr2, dim=1)  # (B*N,) each

    # Normalised projection loss: 1 - max |corr|^2 / (T * ||z||^2).
    denom = T * norm_sq  # (B*N,)
    tiny = torch.finfo(z.real.dtype).tiny
    denom_safe = denom.clamp(min=tiny)
    loss = 1.0 - max_corr2 / denom_safe
    loss = torch.clamp(loss, 0.0, 1.0)

    # Exactly zero trajectories get loss 0 with zero gradient (constant branch).
    zero_mask = norm_sq == 0.0
    loss = torch.where(zero_mask, torch.zeros_like(loss), loss)

    loss = loss.reshape(B, N)  # (B, N)
    E_wind_total = loss.sum()
    E_wind_per_clip = loss.sum(dim=1)  # (B,)

    if k_values is not None:
        k_values_t = torch.tensor(
            k_values, device=selected_idx.device, dtype=selected_idx.dtype
        )
        selected_k = k_values_t[selected_idx.reshape(B, N)]  # (B, N)
    else:
        selected_k = selected_idx.reshape(B, N)

    return {
        "E_wind": E_wind_total,
        "E_wind_per_clip": E_wind_per_clip,
        "selected_k": selected_k,
        "loss": loss,
    }


# ---------------------------------------------------------------------------
# Basis normalisation and initialisation
# ---------------------------------------------------------------------------
def normalise_complex_basis(A: Tensor, eps: float = 1e-12) -> Tensor:
    """Normalise and orthogonalise the complex basis ``A``.

    Basis vectors are stored in the last dimension, so ``A`` may have shape
    ``(M, N)`` or ``(M, 1, N)``. For each basis vector:

    1. the real part is scaled to unit norm,
    2. the imaginary part is made orthogonal to the real part,
    3. the imaginary part is scaled to unit norm.
    """
    if not torch.is_complex(A):
        raise TypeError("A must be a complex tensor.")
    if A.ndim < 2:
        raise ValueError("A must have at least two dimensions.")

    original_shape = A.shape
    flat = A.reshape(-1, A.shape[-1])
    real = flat.real.clone()
    imag = flat.imag.clone()

    real_norms = torch.linalg.vector_norm(real, dim=0)
    if bool((real_norms < eps).any()):
        raise ValueError("At least one real basis part has near-zero norm.")
    real = real / real_norms

    projections = (real * imag).sum(dim=0)
    imag = imag - projections * real

    imag_norms = torch.linalg.vector_norm(imag, dim=0)
    if bool((imag_norms < eps).any()):
        raise ValueError(
            "At least one imaginary basis part is degenerate after "
            "orthogonalisation."
        )
    imag = imag / imag_norms

    return torch.complex(real, imag).reshape(original_shape)


def normalise_real_basis(W: Tensor, eps: float = 1e-12) -> Tensor:
    """Scale each column of a real basis matrix to unit L2 norm.

    Basis vectors are stored in the last dimension. For ``W`` of shape
    ``(N, K)`` each of the ``K`` columns is normalised independently.
    """
    if torch.is_complex(W):
        raise TypeError("W must be a real tensor.")
    if W.ndim < 2:
        raise ValueError("W must have at least two dimensions.")

    original_shape = W.shape
    flat = W.reshape(-1, W.shape[-1])
    norms = torch.linalg.vector_norm(flat, dim=0, keepdim=True)
    if bool((norms < eps).any()):
        raise ValueError("At least one basis vector has near-zero norm.")

    return (flat / norms).reshape(original_shape)


def init_real_basis(
    n_in: int,
    n_out: int,
    *,
    generator: torch.Generator | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Draw a random real basis and normalise each column to unit norm."""
    W = torch.randn(
        n_in,
        n_out,
        generator=generator,
        dtype=dtype,
        device=device,
    )
    return normalise_real_basis(W)


def init_complex_basis(
    n_in: int,
    n_out: int,
    *,
    orthogonalise: bool = True,
    generator: torch.Generator | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Draw a random complex basis and normalise it.

    With ``orthogonalise=True`` the imaginary part is also made orthogonal to
    the real part, matching the pre-training state used by the notebook. With
    ``orthogonalise=False`` the real and imaginary parts are only normalised
    separately.
    """
    if dtype is None:
        dtype = torch.get_default_dtype()

    real = torch.randn(
        n_in,
        n_out,
        generator=generator,
        dtype=dtype,
        device=device,
    )
    imag = torch.randn(
        n_in,
        n_out,
        generator=generator,
        dtype=dtype,
        device=device,
    )

    if orthogonalise:
        return normalise_complex_basis(torch.complex(real, imag))

    return torch.complex(
        normalise_real_basis(real),
        normalise_real_basis(imag),
    )


# ---------------------------------------------------------------------------
# Log-amplitude transform
# ---------------------------------------------------------------------------
def wrap_phase(phi: Tensor) -> Tensor:
    """Wrap phases to ``[-pi, pi]``."""
    return (phi + math.pi) % (2.0 * math.pi) - math.pi


__all__ = [
    "cauchy_penalty",
    "cauchy_penalty_grad",
    "laplace_penalty",
    "laplace_penalty_grad",
    "slowness_penalty",
    "slowness_penalty_grad",
    "slowness_penalty_masked",
    "slowness_penalty_masked_grad",
    "sl_phi_penalty",
    "sl_phi_penalty_grad",
    "amplitude_consistency_penalty",
    "amplitude_consistency_penalty_grad",
    "build_overlap_laplacian",
    "spatial_amplitude_consistency_penalty",
    "spatial_amplitude_consistency_penalty_grad",
    "normalise_complex_basis",
    "normalise_real_basis",
    "init_real_basis",
    "init_complex_basis",
    "wrap_phase",
    "winding_templates",
    "winding_energy",
]
