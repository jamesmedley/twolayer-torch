"""First layer of the two-layer model.

Layer 1 learns a complex-valued basis ``A`` in whitened patch space. For a
whitened clip ``x`` of shape ``(B, T, M)`` and coefficients ``a, phi`` of shape
``(B, T, N)``:

    z      = a * exp(i phi)
    x_hat  = Re(A @ z*)
    E      = 0.5 * sum(noise_weights * (x - x_hat)^2)
            + lambda_a * sum(log(1 + (a / sigma_a)^2))
            + beta_a * sum((a[t+1] - a[t])^2)           # adjacent-frame slowness
            + beta_phi * sum_t 2 (1 - cos(phi[(t+1) % T] - 2 phi[t] + phi[(t-1) % T]))  # phase-linearity, cyclic

    When ``Layer1Config.all_pairs_amplitude_consistency`` is True, the
    adjacent-frame slowness term is replaced by the all-pairs amplitude
    consistency penalty:

        E_slow = lambda_inv * (2/T) * sum_i sum_t (a_i(t) - mean_i a_i)^2

    which is equivalent to (1/T**2) * sum_t sum_s sum_i (a_i(t) - a_i(s))**2.
    The basis gradient is unchanged (it depends only on the reconstruction
    residual), while the coefficient gradient uses the matching penalty
    derivative. ``infer_lbfgs`` differentiates ``energy`` via autograd and needs
    no manual change.

The module owns ``A`` as two real parameters (``A_real`` and ``A_imag``) so it
works naturally with PyTorch optimisers and devices; the complex basis is
exposed through the :attr:`Layer1.A` property. Inference and the paper's basis
update are implemented as methods on the module.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import math
import numpy as np

import torch
from torch import Tensor, nn

from config import (
    LAYER1_ADAM_BETA1,
    LAYER1_ADAM_BETA2,
    LAYER1_ADAM_EPS,
    LAYER1_ADAM_V_FLOOR,
    LAYER1_BETA_A,
    LAYER1_BETA_PHI,
    LAYER1_COMPLEX_WINDING,
    LAYER1_EPS,
    LAYER1_FIXED_WINDING,
    LAYER1_INFER_INIT,
    LAYER1_INFER_ITERS,
    LAYER1_INFER_CONV_TOL,
    LAYER1_LAMBDA_A,
    LAYER1_LAMBDA_INV,
    LAYER1_LAMBDA_SPATIAL,
    LAYER1_LAMBDA_WINDING,
    LAYER1_NATURAL_GRADIENT,
    LAYER1_N_FEATURES,
    LAYER1_RESET_PHASE_ON_NEGATIVE_A,
    LAYER1_SIGMA_SP_A,
    LAYER1_SPARSE_PRIOR,
    LAYER1_STEP_A,
    LAYER1_STEP_PHI,
    LAYER1_WINDING_K,
)
from . import ops
from .ops import winding_energy, winding_templates


@dataclass
class Layer1Config:
    """Hyperparameters for layer 1.

    Defaults come from ``config.py``. Architectural values such as the number
    of input dimensions are passed to :class:`Layer1` directly.
    """

    n_features: int = LAYER1_N_FEATURES  # number of basis functions in A
    lambda_a: float = LAYER1_LAMBDA_A  # sparsity term weight
    beta_a: float = LAYER1_BETA_A  # adjacent-frame slowness term weight
    phase_linearity: bool = False  # enable the phase-linearity prior Sl_phi
    beta_phi: float = LAYER1_BETA_PHI  # phase-linearity term weight
    lambda_inv: float = LAYER1_LAMBDA_INV  # all-pairs amplitude consistency weight
    all_pairs_amplitude_consistency: bool = False  # replace slowness with variance penalty
    spatial_amplitude_consistency: bool = False  # pixel-overlap-weighted spatial consistency
    lambda_spatial: float = LAYER1_LAMBDA_SPATIAL  # spatial amplitude consistency weight
    sigma_sp_a: float = LAYER1_SIGMA_SP_A  # cauchy sparsity scale
    sparse_prior: str = LAYER1_SPARSE_PRIOR  # amplitude sparsity prior: "cauchy" or "laplace"

    # Complex winding prior (optional; replaces E_sparse, E_slow, E_phase when enabled)
    complex_winding: bool = LAYER1_COMPLEX_WINDING  # enable winding energy
    lambda_winding: float = LAYER1_LAMBDA_WINDING  # weight of entire winding prior vs reconstruction
    winding_K: tuple[int, ...] = LAYER1_WINDING_K  # candidate winding numbers (revolutions per video)
    fixed_winding: bool = LAYER1_FIXED_WINDING  # enable fixed-winding constant-amplitude latent model

    n_infer_iters: int = LAYER1_INFER_ITERS  # number of inference iterations
    step_a: float = LAYER1_STEP_A  # step size of amplitude updates
    step_phi: float = LAYER1_STEP_PHI  # step size of phase updates
    natural_gradient: bool = LAYER1_NATURAL_GRADIENT  # use natural-gradient coefficient updates
    infer_init: str = LAYER1_INFER_INIT  # coefficient initialisation: 'correlation', 'random' or 'zeros'
    reset_phase_on_negative_a: bool = LAYER1_RESET_PHASE_ON_NEGATIVE_A  # reset phase to correlation angle when amplitude clamps at zero

    eps: float = LAYER1_EPS  # epsilon for normalisation
    infer_conv_tol: float = LAYER1_INFER_CONV_TOL  # convergence exit tolerance

    def __post_init__(self) -> None:
        if self.sparse_prior not in ("cauchy", "laplace"):
            raise ValueError(
                f"sparse_prior must be 'cauchy' or 'laplace', got {self.sparse_prior!r}."
            )


@dataclass
class Layer1Terms:
    """Intermediate quantities for one layer-1 evaluation."""

    reconstruction: Tensor       # (B, T, M)
    residual: Tensor             # (B, T, M)
    weighted_residual: Tensor    # (B, T, M)
    correlations: Tensor         # (B, T, N), complex
    coefficients: Tensor         # (B, T, N), complex
    e_recon: Tensor              # scalar
    e_sparse: Tensor             # scalar
    e_slow: Tensor               # scalar
    e_phase: Tensor              # scalar (phase-linearity prior, zero when disabled)
    e_wind: Tensor               # scalar (winding prior, zero when disabled)

    @property
    def energy(self) -> Tensor:
        return self.e_recon + self.e_sparse + self.e_slow + self.e_phase + self.e_wind


def _as_batched(t: Tensor, name: str) -> tuple[Tensor, bool]:
    """Return ``t`` with a leading batch dimension and whether one was added."""
    if t.ndim == 2:
        return t.unsqueeze(0), True
    if t.ndim == 3:
        return t, False
    raise ValueError(
        f"{name} must have shape (T, F) or (B, T, F), got {tuple(t.shape)}."
    )


def _restore_batch(t: Tensor, was_unbatched: bool) -> Tensor:
    return t[0] if was_unbatched else t


def _randn(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator | None,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Draw normal samples, allowing a generator on a different device.

    ``torch.randn`` requires the generator and the output tensor to live on the
    same device. Sampling on the generator's device and moving the result keeps
    CPU generators usable with CUDA tensors.
    """
    if generator is None:
        return torch.randn(shape, dtype=dtype, device=device)
    samples = torch.randn(
        shape,
        generator=generator,
        dtype=dtype,
        device=generator.device,
    )
    return samples.to(device)


def fixed_winding_assignment(
    n_features: int,
    winding_K: tuple[int, ...],
) -> list[int]:
    """Deterministic per-basis winding-number assignment.

    Assigns ``k_j = floor(j * K / N)`` for basis index ``j``, where ``K`` is the
    number of configured winding numbers. The assignment is contiguous in basis
    index order, uniform (run sizes differ by at most one when ``N`` is not
    divisible by ``K``), deterministic, and fixed throughout training. All
    returned values lie in ``[0, K - 1]``.

    The winding numbers are not learnable parameters.
    """
    n_features = int(n_features)
    k_values = list(winding_K)
    k_count = len(k_values)
    if k_count <= 0:
        raise ValueError(f"winding_K must be non-empty, got {winding_K!r}.")
    if n_features <= 0:
        raise ValueError(f"n_features must be positive, got {n_features}.")
    return [int(math.floor(j * k_count / n_features)) for j in range(n_features)]


def load_layer1_basis(model: Layer1, path: str | Path) -> None:
    """Load a complex basis ``A.npy`` into a :class:`Layer1` model in place."""
    basis = torch.from_numpy(np.load(path)).to(model.A_real.device)
    model.set_basis_(basis)


class Layer1(nn.Module):
    """Complex first-layer basis with MAP inference and basis updates.

    Parameters
    ----------
    n_input_dims:
        Whitened input dimensionality ``M``.
    n_features:
        Number of complex basis functions ``N``. If omitted, uses
        ``config.n_features``.
    config:
        Layer-1 hyperparameters. If omitted, :class:`Layer1Config` defaults are
        used.
    noise_weights:
        Per-whitened-dimension weights ``I_noise_factors`` with shape ``(M,)``.
        Defaults to ones.
    dtype:
        Floating-point dtype for ``A``. The complex basis uses the matching
        complex dtype.
    generator:
        Optional CPU ``torch.Generator`` used to initialise ``A``.
    """

    def __init__(
        self,
        n_input_dims: int,
        n_features: int | None = None,
        *,
        config: Layer1Config | None = None,
        noise_weights: Tensor | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
        w_mask: Tensor | None = None,
    ) -> None:
        super().__init__()

        if n_input_dims <= 0:
            raise ValueError(f"n_input_dims must be positive, got {n_input_dims}.")
        if not dtype.is_floating_point:
            raise TypeError(f"dtype must be floating point, got {dtype}.")

        self.config = config or Layer1Config()
        if n_features is not None:
            self.config = replace(self.config, n_features=n_features)
        if self.config.n_features <= 0:
            raise ValueError(
                f"n_features must be positive, got {self.config.n_features}."
            )

        self.n_input_dims = int(n_input_dims)
        self.n_features = int(self.config.n_features)

        A = ops.init_complex_basis(
            self.n_input_dims,
            self.n_features,
            orthogonalise=False,
            generator=generator,
            dtype=dtype,
        )
        self.A_real = nn.Parameter(A.real.clone())
        self.A_imag = nn.Parameter(A.imag.clone())

        if noise_weights is None:
            weights = torch.ones(self.n_input_dims, dtype=dtype)
        else:
            weights = torch.as_tensor(noise_weights, dtype=dtype).reshape(-1)
            if weights.numel() != self.n_input_dims:
                raise ValueError(
                    "noise_weights must have one value per input dimension; "
                    f"expected {self.n_input_dims}, got {weights.numel()}."
                )
        self.register_buffer("noise_weights", weights)

        # Persistent Adam optimiser state for basis updates. Registered as
        # buffers so they move with .to(device), are included in state_dict()
        # for checkpoint save/restore, and persist across adapt_basis_ calls.
        # adam_m_* are per-element first moments; adam_v is one second moment
        # per atom; adam_t is the step count.
        self.register_buffer("adam_m_real", torch.zeros(self.n_input_dims, self.n_features, dtype=dtype))
        self.register_buffer("adam_m_imag", torch.zeros(self.n_input_dims, self.n_features, dtype=dtype))
        self.register_buffer("adam_v", torch.zeros(self.n_features, dtype=dtype))
        self.register_buffer("adam_t", torch.zeros((), dtype=torch.long))

        self.w_mask: Tensor | None = w_mask

        if self.config.spatial_amplitude_consistency and self.config.all_pairs_amplitude_consistency:
            raise ValueError(
                "spatial_amplitude_consistency is mutually exclusive with "
                "all_pairs_amplitude_consistency; "
                "set only one amplitude regularisation mode."
            )
        self.temporal_mask: Tensor | None = None
        self.register_buffer(
            "spatial_laplacian",
            torch.empty(0),
        )
        self.register_buffer(
            "spatial_normalisation",
            torch.tensor(1.0),
        )

        # Fixed-winding template cache: rebuilt lazily when (T, device, dtype)
        # changes. The winding numbers are fixed and not learnable.
        self._fixed_winding_template_key: tuple | None = None
        self._fixed_winding_templates_cache: tuple[Tensor, list[int]] | None = None

    def set_temporal_mask(self, mask: Tensor | None) -> None:
        """Set the adjacent-frame transition mask (sliding-window videos).

        ``mask`` is a boolean ``(T - 1,)`` tensor; ``False`` entries mark
        raster-scan discontinuities that must not be penalised. ``None``
        restores the unmasked adjacent-frame behaviour.
        """
        if mask is None:
            self.temporal_mask = None
            return
        self.temporal_mask = mask.to(
            device=self.A_real.device, dtype=torch.bool
        )

    def set_spatial_laplacian(
        self, laplacian: Tensor | object, normalisation: float | Tensor
    ) -> None:
        """Set the overlap-weighted spatial Laplacian and its normalisation.

        Both are geometry-only and identical for every sliding-window video, so
        they are computed once and registered as persistent buffers that follow
        the model's device and dtype.
        """
        lap = torch.as_tensor(laplacian, dtype=self.A_real.dtype)
        self.register_buffer("spatial_laplacian", lap.to(device=self.A_real.device))
        norm = (
            torch.as_tensor(normalisation, dtype=self.A_real.dtype)
            if not isinstance(normalisation, torch.Tensor)
            else normalisation.to(dtype=self.A_real.dtype)
        )
        self.register_buffer(
            "spatial_normalisation", norm.to(device=self.A_real.device)
        )

        # Winding template cache: rebuilt lazily when (T, device, dtype) changes.
        self._winding_template_key: tuple | None = None
        self._winding_templates_cache: tuple[Tensor, list[int]] | None = None

    # ------------------------------------------------------------------
    # Basis access
    # ------------------------------------------------------------------
    @property
    def A(self) -> Tensor:
        """Complex basis ``(M, N)`` built from the real parameters."""
        return torch.complex(self.A_real, self.A_imag)

    def _stacked_basis(self) -> Tensor:
        """Real matrix ``(M, 2N)`` containing ``[Re(A), Im(A)]``."""
        return torch.cat((self.A_real, self.A_imag), dim=1)

    @torch.no_grad()
    def set_basis_(self, A: Tensor) -> None:
        """Copy a complex basis tensor into the parameters.

        Accepts either ``(M, N)`` or ``(M, 1, N)``.
        """
        if not torch.is_complex(A):
            raise TypeError("A must be a complex tensor.")
        A = A.reshape(self.n_input_dims, self.n_features)
        self.A_real.copy_(A.real)
        self.A_imag.copy_(A.imag)

    @torch.no_grad()
    def normalise_(self) -> None:
        """Normalise and orthogonalise the current complex basis in place."""
        A = ops.normalise_complex_basis(self.A, eps=self.config.eps)
        self.A_real.copy_(A.real)
        self.A_imag.copy_(A.imag)

    # ------------------------------------------------------------------
    # Shape and dtype validation
    # ------------------------------------------------------------------
    def _validate_tensor(self, t: Tensor, name: str) -> None:
        if t.dtype != self.A_real.dtype:
            raise TypeError(
                f"{name} has dtype {t.dtype}, expected {self.A_real.dtype}."
            )
        if t.device != self.A_real.device:
            raise TypeError(
                f"{name} is on device {t.device}, expected {self.A_real.device}."
            )

    def _prepare(
        self,
        x: Tensor,
        a: Tensor,
        phi: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, bool, bool, bool]:
        x, x_unbatched = _as_batched(x, "x")
        a, a_unbatched = _as_batched(a, "a")
        phi, phi_unbatched = _as_batched(phi, "phi")

        self._validate_tensor(x, "x")
        self._validate_tensor(a, "a")
        self._validate_tensor(phi, "phi")

        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )
        if a.shape[-1] != self.n_features or phi.shape[-1] != self.n_features:
            raise ValueError(
                f"a and phi must have {self.n_features} features, got "
                f"{a.shape[-1]} and {phi.shape[-1]}."
            )
        if x.shape[:2] != a.shape[:2] or a.shape[:2] != phi.shape[:2]:
            raise ValueError(
                "x, a and phi must agree on batch and time dimensions; got "
                f"{tuple(x.shape[:2])}, {tuple(a.shape[:2])} and "
                f"{tuple(phi.shape[:2])}."
            )

        return x, a, phi, x_unbatched, a_unbatched, phi_unbatched

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------
    def _correlate(self, residual: Tensor) -> Tensor:
        """Complex correlation ``residual @ A`` with shape ``(..., N)``."""
        real = residual @ self.A_real
        imag = residual @ self.A_imag
        return torch.complex(real, imag)

    def _terms(
        self,
        x: Tensor,
        a: Tensor,
        phi: Tensor,
        *,
        stacked_basis: Tensor | None = None,
    ) -> Layer1Terms:
        if stacked_basis is None:
            stacked_basis = self._stacked_basis()

        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        coeff_real = a * cos_phi
        coeff_imag = a * sin_phi

        stacked_coeffs = torch.cat((coeff_real, coeff_imag), dim=-1)
        reconstruction = stacked_coeffs @ stacked_basis.transpose(0, 1)

        residual = x - reconstruction
        weighted_residual = residual * self.noise_weights
        correlations = self._correlate(weighted_residual)
        coefficients = torch.polar(a, phi)

        if self.config.complex_winding:
            # Winding mode: normalised winding energy on z plus independent
            # amplitude sparsity on a = |z|. Slowness and phase-linearity are
            # not used in this mode.
            V, k_values = self._winding_templates(x.shape[1])
            wind = winding_energy(coefficients, V, k_values=k_values)
            zero = x.new_zeros(())
            if self.w_mask is not None:
                masked_residual = residual @ self.w_mask
                weighted_residual_m = masked_residual * self.noise_weights
                e_recon = 0.5 * (weighted_residual_m * masked_residual).sum()
            else:
                e_recon = 0.5 * (weighted_residual * residual).sum()
            e_sparse = (
                self.config.lambda_a
                * (
                    ops.cauchy_penalty(a, self.config.sigma_sp_a)
                    if self.config.sparse_prior == "cauchy"
                    else ops.laplace_penalty(a, self.config.sigma_sp_a)
                ).sum()
            )
            e_slow = zero
            e_phase = zero
            e_wind = self.config.lambda_winding * wind["E_wind"]
        else:
            if self.w_mask is not None:
                # Reconstruction error restricted to the masked circular domain.
                masked_residual = residual @ self.w_mask
                weighted_residual = masked_residual * self.noise_weights
                e_recon = 0.5 * (weighted_residual * masked_residual).sum()
            else:
                e_recon = 0.5 * (weighted_residual * residual).sum()
            e_sparse = (
                self.config.lambda_a
                * (
                    ops.cauchy_penalty(a, self.config.sigma_sp_a)
                    if self.config.sparse_prior == "cauchy"
                    else ops.laplace_penalty(a, self.config.sigma_sp_a)
                ).sum()
            )
            if self.config.all_pairs_amplitude_consistency:
                e_slow = (
                    self.config.lambda_inv
                    * ops.amplitude_consistency_penalty(a).sum()
                )
            elif self.config.spatial_amplitude_consistency:
                e_slow = (
                    self.config.lambda_spatial
                    / self.spatial_normalisation
                    * ops.spatial_amplitude_consistency_penalty(
                        a, self.spatial_laplacian
                    )
                )
            else:
                if self.temporal_mask is not None:
                    e_slow = (
                        self.config.beta_a
                        * ops.slowness_penalty_masked(a, self.temporal_mask).sum()
                    )
                else:
                    e_slow = (
                        self.config.beta_a
                        * ops.slowness_penalty(a).sum()
                    )

            if self.config.phase_linearity:
                e_phase = (
                    self.config.beta_phi
                    * ops.sl_phi_penalty(phi).sum()
                )
            else:
                e_phase = phi.new_zeros(())
            e_wind = x.new_zeros(())

        return Layer1Terms(
            reconstruction=reconstruction,
            residual=residual,
            weighted_residual=weighted_residual,
            correlations=correlations,
            coefficients=coefficients,
            e_recon=e_recon,
            e_sparse=e_sparse,
            e_slow=e_slow,
            e_phase=e_phase,
            e_wind=e_wind,
        )

    def _terms_complex(self, x: Tensor, z: Tensor) -> Layer1Terms:
        """Evaluate reconstruction and winding energy from complex coefficients ``z`` directly.

        Reconstruction is ``Re(A @ z*)`` computed as ``[Re(z), Im(z)] @ [Re(A), Im(A)]^T``,
        identical to the legacy path. The winding prior operates on ``z`` directly.
        """
        x, x_unbatched = _as_batched(x, "x")
        z, z_unbatched = _as_batched(z, "z")

        self._validate_tensor(x, "x")
        if not torch.is_complex(z):
            raise TypeError(f"z must be complex, got {z.dtype}.")
        if z.real.dtype != self.A_real.dtype:
            raise TypeError(
                f"z has dtype {z.dtype}, expected complex matching {self.A_real.dtype}."
            )
        if z.device != self.A_real.device:
            raise TypeError(
                f"z is on device {z.device}, expected {self.A_real.device}."
            )

        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )
        if z.shape[-1] != self.n_features:
            raise ValueError(
                f"z has {z.shape[-1]} features, expected {self.n_features}."
            )
        if x.shape[:2] != z.shape[:2]:
            raise ValueError(
                "x and z must agree on batch and time dimensions; got "
                f"{tuple(x.shape[:2])} and {tuple(z.shape[:2])}."
            )

        stacked_coeffs = torch.cat((z.real, z.imag), dim=-1)
        reconstruction = stacked_coeffs @ self._stacked_basis().transpose(0, 1)

        residual = x - reconstruction
        weighted_residual = residual * self.noise_weights

        if self.w_mask is not None:
            masked_residual = residual @ self.w_mask
            weighted_residual = masked_residual * self.noise_weights
            e_recon = 0.5 * (weighted_residual * masked_residual).sum()
        else:
            e_recon = 0.5 * (weighted_residual * residual).sum()

        if self.config.complex_winding:
            # Winding mode: normalised winding energy on z plus independent
            # amplitude sparsity on a = |z|.
            V, k_values = self._winding_templates(x.shape[1])
            wind = winding_energy(z, V, k_values=k_values)
            e_wind = self.config.lambda_winding * wind["E_wind"]
            e_sparse = (
                self.config.lambda_a
                * (
                    ops.cauchy_penalty(z.abs(), self.config.sigma_sp_a)
                    if self.config.sparse_prior == "cauchy"
                    else ops.laplace_penalty(z.abs(), self.config.sigma_sp_a)
                ).sum()
            )
            zero = x.new_zeros(())
            e_slow = zero
            e_phase = zero
        else:
            e_wind = x.new_zeros(())
            e_sparse = x.new_zeros(())
            e_slow = x.new_zeros(())
            e_phase = x.new_zeros(())

        coefficients = z
        return Layer1Terms(
            reconstruction=reconstruction,
            residual=residual,
            weighted_residual=weighted_residual,
            correlations=self._correlate(weighted_residual),
            coefficients=coefficients,
            e_recon=e_recon,
            e_sparse=e_sparse,
            e_slow=e_slow,
            e_phase=e_phase,
            e_wind=e_wind,
        )

    def _winding_templates(self, T: int) -> tuple[Tensor, list[int]]:
        """Retrieve or build cached winding templates for sequence length ``T``.

        Returns ``(V, k_values)`` where ``V`` are the non-aliased templates and
        ``k_values`` is the matching list of actual winding numbers. Both are
        cached on the module keyed by ``(T, device, dtype)`` and rebuilt
        lazily when any of those change.
        """
        key = (T, self.A_real.device, self.A_real.dtype)
        if getattr(self, "_winding_template_key", None) != key:
            self._winding_template_key = key
            V, k_values = winding_templates(
                T,
                self.config.winding_K,
                dtype=self.A_real.dtype,
                device=self.A_real.device,
            )
            self._winding_templates_cache = (V, k_values)
        return self._winding_templates_cache

    def _fixed_winding_templates(self, T: int) -> tuple[Tensor, list[int]]:
        """Retrieve or build cached fixed-winding temporal templates.

        Returns ``(V, k)`` where ``V[j, t] = exp(i * 2 * pi * k_j * t / T)`` has
        shape ``(N, T)`` and ``k[j]`` is the fixed winding number of basis
        function ``j``. The templates are determined entirely by the
        configuration and sequence length; they are not optimised.

        Cached on the module keyed by ``(T, device, dtype)``.
        """
        key = (T, self.A_real.device, self.A_real.dtype)
        if getattr(self, "_fixed_winding_template_key", None) != key:
            self._fixed_winding_template_key = key
            k = fixed_winding_assignment(self.n_features, self.config.winding_K)
            t = torch.arange(T, dtype=self.A_real.dtype, device=self.A_real.device)
            omega = (
                2.0
                * math.pi
                * torch.tensor(k, dtype=self.A_real.dtype, device=self.A_real.device)
                / T
            )
            # omega[:, None] * t[None, :] -> (N, T)
            phase = omega.unsqueeze(1) * t.unsqueeze(0)
            V = torch.exp(1j * phase)
            self._fixed_winding_templates_cache = (V, k)
        return self._fixed_winding_templates_cache

    def _generate_z(self, c: Tensor, T: int) -> Tensor:
        """Generate frame-wise coefficients from fixed-winding coefficients.

        ``c`` has shape ``(B, N)`` (or ``(N,)`` unbatched) and
        ``z[b, t, j] = c[b, j] * V[j, t]`` where
        ``V[j, t] = exp(i * 2 * pi * k_j * t / T)``. Returns ``z`` with shape
        ``(B, T, N)`` (or ``(T, N)`` unbatched).
        """
        V, _ = self._fixed_winding_templates(T)  # (N, T)
        if c.ndim == 1:
            c = c.unsqueeze(0)  # (N,) -> (1, N)
        return torch.einsum("bj,jt->btj", c, V)  # (B, N) x (N, T) -> (B, T, N)

    def _terms_fixed_winding(self, x: Tensor, c: Tensor) -> Layer1Terms:
        """Evaluate reconstruction and amplitude-sparsity energy for fixed ``c``.

        The frame-wise coefficients are generated analytically as
        ``z[b, t, j] = c[b, j] * exp(i * 2 * pi * k_j * t / T)``. Reconstruction
        follows the existing convention ``Re(A @ z*)``. Sparsity is applied once
        per ``(b, j)`` on ``|c|`` and scaled by ``T`` so that ``lambda_a`` keeps
        its frame-wise meaning relative to reconstruction.

        Returns a :class:`Layer1Terms` with only ``e_recon`` and ``e_sparse``
        nonzero; ``e_slow``, ``e_phase`` and ``e_wind`` are zero.
        """
        x, _ = _as_batched(x, "x")
        self._validate_tensor(x, "x")
        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )
        if not torch.is_complex(c):
            raise TypeError(f"c must be complex, got {c.dtype}.")
        if c.real.dtype != self.A_real.dtype:
            raise TypeError(
                f"c has dtype {c.dtype}, expected complex matching {self.A_real.dtype}."
            )
        if c.device != self.A_real.device:
            raise TypeError(
                f"c is on device {c.device}, expected {self.A_real.device}."
            )
        if c.ndim != 2 or c.shape[0] != x.shape[0] or c.shape[1] != self.n_features:
            raise ValueError(
                f"c must have shape (B, {self.n_features}) matching x's batch, "
                f"got {tuple(c.shape)}."
            )

        T = x.shape[1]
        z = self._generate_z(c, T)
        terms = self._terms_complex(x, z)

        # Amplitude sparsity on |c|, summed once per (b, j) and scaled by T.
        if self.config.sparse_prior == "cauchy":
            sparse_pen = ops.cauchy_penalty(c.abs(), self.config.sigma_sp_a)
        else:
            sparse_pen = ops.laplace_penalty(c.abs(), self.config.sigma_sp_a)
        e_sparse = self.config.lambda_a * T * sparse_pen.sum()

        zero = x.new_zeros(())
        return Layer1Terms(
            reconstruction=terms.reconstruction,
            residual=terms.residual,
            weighted_residual=terms.weighted_residual,
            correlations=terms.correlations,
            coefficients=terms.coefficients,
            e_recon=terms.e_recon,
            e_sparse=e_sparse,
            e_slow=zero,
            e_phase=zero,
            e_wind=zero,
        )

    def energy_fixed_winding(self, x: Tensor, c: Tensor) -> Tensor:
        """Total fixed-winding energy: reconstruction plus amplitude sparsity."""
        return self._terms_fixed_winding(x, c).energy

    def terms(self, x: Tensor, a: Tensor, phi: Tensor) -> Layer1Terms:
        """Evaluate reconstruction, correlations and energy components."""
        x, a, phi, _, _, _ = self._prepare(x, a, phi)
        return self._terms(x, a, phi)

    def energy(self, x: Tensor, a: Tensor, phi: Tensor) -> Tensor:
        """Total layer-1 energy, summed over batch, time and features."""
        return self.terms(x, a, phi).energy

    def energy_complex(self, x: Tensor, z: Tensor) -> Tensor:
        """Total layer-1 energy from complex coefficients ``z`` directly.

        When ``complex_winding`` is enabled this is
        ``E_recon + lambda_winding * E_wind + lambda_a * E_sparse(|z|)``;
        otherwise it is ``E_recon + lambda_a * E_sparse(|z|)``.
        """
        return self._terms_complex(x, z).energy

    def basis_gradient_from_z(self, x: Tensor, z: Tensor) -> Tensor:
        """Analytic gradient ``dE/dA`` with shape ``(M, N)``, complex, from ``z`` directly.

        Computes ``dE_recon/dA = -(weighted_residual^T @ z)`` using the complex
        coefficients ``z`` without converting through amplitude and phase. The
        winding prior contributes nothing to ``dE/dA``.
        """
        terms = self._terms_complex(x, z)

        residual = terms.weighted_residual.reshape(-1, self.n_input_dims)
        coefficients = terms.coefficients.reshape(-1, self.n_features)

        grad_real = -(residual.transpose(0, 1) @ coefficients.real)
        grad_imag = -(residual.transpose(0, 1) @ coefficients.imag)
        return torch.complex(grad_real, grad_imag)

    def _coefficient_gradients_canonical(
        self,
        x: Tensor,
        a: Tensor,
        phi: Tensor,
        natural_gradient: bool,
        *,
        stacked_basis: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Layer1Terms]:
        terms = self._terms(x, a, phi, stacked_basis=stacked_basis)

        # terms.correlations = weighted_residual @ A
        # b = correlations * exp(-i phi)
        b = terms.correlations * torch.polar(torch.ones_like(phi), -phi)

        grad_a = (
            -b.real
            + self.config.lambda_a
            * (
                ops.cauchy_penalty_grad(a, self.config.sigma_sp_a)
                if self.config.sparse_prior == "cauchy"
                else ops.laplace_penalty_grad(a, self.config.sigma_sp_a)
            )
        )
        if self.config.all_pairs_amplitude_consistency:
            grad_a = grad_a + self.config.lambda_inv * ops.amplitude_consistency_penalty_grad(a)
        elif self.config.spatial_amplitude_consistency:
            grad_a = grad_a + (
                self.config.lambda_spatial
                / self.spatial_normalisation
            ) * ops.spatial_amplitude_consistency_penalty_grad(
                a, self.spatial_laplacian
            )
        else:
            if self.temporal_mask is not None:
                grad_a = grad_a + self.config.beta_a * ops.slowness_penalty_masked_grad(
                    a, self.temporal_mask
                )
            else:
                grad_a = grad_a + self.config.beta_a * ops.slowness_penalty_grad(a)

        if natural_gradient:
            grad_phi = -b.imag
        else:
            grad_phi = -a * b.imag

        if self.config.phase_linearity:
            grad_phi = grad_phi + self.config.beta_phi * ops.sl_phi_penalty_grad(phi)

        return grad_a, grad_phi, terms

    def coefficient_gradients(
        self,
        x: Tensor,
        a: Tensor,
        phi: Tensor,
        *,
        natural_gradient: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Analytic gradients ``(dE/da, dE/dphi)`` for fixed ``A``."""
        x, a, phi, _, a_unbatched, phi_unbatched = self._prepare(x, a, phi)
        if natural_gradient is None:
            natural_gradient = self.config.natural_gradient

        grad_a, grad_phi, _ = self._coefficient_gradients_canonical(
            x, a, phi, natural_gradient
        )
        return (
            _restore_batch(grad_a, a_unbatched),
            _restore_batch(grad_phi, phi_unbatched),
        )

    def _basis_gradient_from_terms(self, terms: Layer1Terms) -> Tensor:
        """Analytic gradient ``dE/dA`` with shape ``(M, N)``, complex.

        This is the basis-gradient half of :meth:`basis_gradient`.
        """
        residual = terms.weighted_residual.reshape(-1, self.n_input_dims)
        coefficients = terms.coefficients.reshape(-1, self.n_features)

        grad_real = -(residual.transpose(0, 1) @ coefficients.real)
        grad_imag = -(residual.transpose(0, 1) @ coefficients.imag)
        return torch.complex(grad_real, grad_imag)

    def basis_gradient(self, x: Tensor, a: Tensor, phi: Tensor) -> Tensor:
        """Analytic gradient ``dE/dA`` with shape ``(M, N)``, complex."""
        x, a, phi, _, _, _ = self._prepare(x, a, phi)
        return self._basis_gradient_from_terms(self._terms(x, a, phi))

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _initialise_coefficients(
        self,
        x: Tensor,
        init: str,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor]:
        shape = (*x.shape[:2], self.n_features)

        if init == "correlation":
            correlations = self._correlate(x)
            return 0.2 * correlations.abs(), torch.angle(correlations)

        if init == "random":
            real = _randn(
                shape,
                generator=generator,
                dtype=x.dtype,
                device=x.device,
            )
            imag = _randn(
                shape,
                generator=generator,
                dtype=x.dtype,
                device=x.device,
            )
            z = 0.2 * torch.complex(real, imag)
            return z.abs(), torch.angle(z)

        if init == "zeros":
            return x.new_zeros(shape), x.new_zeros(shape)

        raise ValueError(
            "init must be one of 'correlation', 'random' or 'zeros', "
            f"got {init!r}."
        )

    @torch.no_grad()
    def infer(
        self,
        x: Tensor,
        *,
        n_iters: int | None = None,
        step_a: float | None = None,
        step_phi: float | None = None,
        natural_gradient: bool | None = None,
        init: str | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Infer ``a`` and ``phi`` for a whitened clip with ``A`` fixed.

        ``x`` may be ``(B, T, M)`` or a single clip ``(T, M)``. The returned
        amplitudes and phases have matching leading dimensions. Inference uses
        projected gradient descent with non-negative amplitudes and wrapped
        phases.
        """
        x, was_unbatched = _as_batched(x, "x")
        self._validate_tensor(x, "x")
        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )

        n_iters = self.config.n_infer_iters if n_iters is None else n_iters
        step_a = self.config.step_a if step_a is None else step_a
        step_phi = self.config.step_phi if step_phi is None else step_phi
        natural_gradient = (
            self.config.natural_gradient
            if natural_gradient is None
            else natural_gradient
        )
        init = self.config.infer_init if init is None else init

        if n_iters < 0:
            raise ValueError(f"n_iters must be non-negative, got {n_iters}.")

        stacked_basis = self._stacked_basis()
        a, phi = self._initialise_coefficients(x, init, generator)

        conv_tol = self.config.infer_conv_tol
        min_iters = max(1, n_iters // 2)
        prev_energy = None
        for _ in range(n_iters):
            grad_a, grad_phi, terms = self._coefficient_gradients_canonical(
                x, a, phi, natural_gradient, stacked_basis=stacked_basis
            )

            a_next = a - step_a * grad_a
            negative = a_next <= 0
            a = torch.clamp(a_next, min=0.0)
            phi = phi - step_phi * grad_phi

            if self.config.reset_phase_on_negative_a and bool(negative.any()):
                # Resets the phase to the correlation angle whenever an
                # amplitude crosses zero, using the current reconstruction
                # residual.
                raw_correlations = self._correlate(x - terms.reconstruction)
                phi = torch.where(negative, torch.angle(raw_correlations), phi)

            phi = ops.wrap_phase(phi)

            # Steepest convergence exit: stop once the relative energy
            # improvement falls below the tolerance past the halfway point.
            energy = terms.energy
            if prev_energy is not None and _ >= min_iters:
                rel = (prev_energy - energy) / prev_energy.abs().clamp_min(
                    self.config.eps
                )
                if bool((rel < conv_tol).all()):
                    break
            prev_energy = energy

        if was_unbatched:
            return a[0], phi[0]
        return a, phi

    def infer_lbfgs(
        self,
        x: Tensor,
        *,
        n_iters: int = 100,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Infer ``a`` and ``phi`` with L-BFGS.

        Optimises the energy over unconstrained Softplus-space amplitudes ``u``
        (with ``a = softplus(u) > 0``) and phases ``phi`` jointly, then returns
        the Softplus-transformed amplitudes and wrapped phases. This converges
        in far fewer iterations than fixed-step steepest descent.
        """
        x, was_unbatched = _as_batched(x, "x")
        self._validate_tensor(x, "x")
        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )

        B, T, M = x.shape
        N = self.n_features

        a_init, phi_init = self._initialise_coefficients(
            x, self.config.infer_init, generator
        )

        # Optimise amplitudes in unconstrained Softplus space (a = softplus(u) > 0)
        # so the L-BFGS search never leaves the feasible non-negative domain.
        # Exact-zero initial amplitudes are clamped to a small positive floor so
        # their inverse-Softplus variables stay finite with a non-vanishing
        # sigmoid gradient.
        eps = 1e-6
        a_safe = torch.clamp(a_init, min=eps)
        u_init = a_safe + torch.log(-torch.expm1(-a_safe))  # softplus^{-1}(a_safe)
        u_flat = u_init.reshape(-1).clone().detach().requires_grad_(True)
        phi_flat = phi_init.reshape(-1).clone().detach().requires_grad_(True)

        optimizer = torch.optim.LBFGS(
            [u_flat, phi_flat],
            max_iter=n_iters,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            a = nn.functional.softplus(u_flat).reshape(B, T, N)
            phi = phi_flat.reshape(B, T, N)
            energy = self.energy(x, a, phi)
            energy.backward()
            return energy

        optimizer.step(closure)

        with torch.no_grad():
            a = nn.functional.softplus(u_flat).reshape(B, T, N)
            phi = phi_flat.reshape(B, T, N)
            phi = ops.wrap_phase(phi)

        if was_unbatched:
            return a[0], phi[0]
        return a, phi

    def infer_lbfgs_constant_amplitude(
        self,
        x: Tensor,
        *,
        n_iters: int = 100,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Infer shared video-level amplitudes with time-dependent phases via L-BFGS.

        Each dictionary element has one amplitude ``a_{bi}`` shared across every
        frame of video ``b``, while phase remains time-dependent ``phi_{bti}``.
        Amplitudes are optimised in unconstrained Softplus space ``u`` of shape
        ``(B, N)`` and broadcast across time during reconstruction. Sparsity is
        applied once per shared amplitude on the unexpanded ``(B, N)`` tensor and
        then multiplied by ``T`` so that the per-frame sparsity weight matches
        the training energy (where ``a`` is expanded to ``(B, T, N)`` before the
        penalty is summed). Returns amplitudes expanded to
        ``(B, T, N)`` (identical across ``T``) for compatibility with existing
        callers.
        """
        x, was_unbatched = _as_batched(x, "x")
        self._validate_tensor(x, "x")
        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )

        B, T, M = x.shape
        N = self.n_features

        # Frame-dependent initialisation, then aggregate amplitudes over time.
        a_init, phi_init = self._initialise_coefficients(
            x, self.config.infer_init, generator
        )
        a_init = a_init.mean(dim=1)  # (B, N)

        # Inverse-Softplus on the unexpanded (B, N) amplitudes.
        eps = 1e-6
        a_safe = torch.clamp(a_init, min=eps)
        u_init = a_safe + torch.log(-torch.expm1(-a_safe))  # softplus^{-1}(a_safe)
        u_flat = u_init.reshape(-1).clone().detach().requires_grad_(True)
        phi_flat = phi_init.reshape(-1).clone().detach().requires_grad_(True)

        optimizer = torch.optim.LBFGS(
            [u_flat, phi_flat],
            max_iter=n_iters,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            a = nn.functional.softplus(u_flat).reshape(B, N)
            phi = phi_flat.reshape(B, T, N)
            a_expanded = a.unsqueeze(1).expand(B, T, N)
            terms = self._terms(x, a_expanded, phi)

            # Sparsity on unexpanded (B, N) amplitudes, multiplied by T so the
            # per-frame sparsity weight matches training (where a_expanded is
            # (B, T, N) and the penalty is summed over all B*T*N elements).
            if self.config.sparse_prior == "cauchy":
                e_sparse = (
                    self.config.lambda_a
                    * T
                    * ops.cauchy_penalty(a, self.config.sigma_sp_a).sum()
                )
            else:
                e_sparse = (
                    self.config.lambda_a
                    * T
                    * ops.laplace_penalty(a, self.config.sigma_sp_a).sum()
                )

            energy = terms.e_recon + e_sparse + terms.e_phase
            energy.backward()
            return energy

        optimizer.step(closure)

        with torch.no_grad():
            a = nn.functional.softplus(u_flat).reshape(B, N)
            phi = phi_flat.reshape(B, T, N)
            a_expanded = a.unsqueeze(1).expand(B, T, N)
            phi = ops.wrap_phase(phi)

        if was_unbatched:
            return a_expanded[0], phi[0]
        return a_expanded, phi

    def infer_lbfgs_complex(
        self,
        x: Tensor,
        *,
        n_iters: int = 100,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Infer complex coefficients ``z`` with L-BFGS.

        Optimises the energy over unconstrained real and imaginary components
        of ``z`` via autograd on :meth:`energy_complex`. Returns ``(a, phi, z)``
        where ``a = |z|`` and ``phi = angle(z)``; the actual complex tensor
        ``z`` is preserved so callers can use it directly without a polar
        round-trip. Amplitudes are non-negative by construction and phases are
        already wrapped to ``(-pi, pi]``.
        """
        x, was_unbatched = _as_batched(x, "x")
        self._validate_tensor(x, "x")
        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )

        B, T, M = x.shape
        N = self.n_features

        z_init = self._initialise_coefficients_complex(x, generator)
        z_real_flat = z_init.real.reshape(-1).clone().detach().requires_grad_(True)
        z_imag_flat = z_init.imag.reshape(-1).clone().detach().requires_grad_(True)

        optimizer = torch.optim.LBFGS(
            [z_real_flat, z_imag_flat],
            max_iter=n_iters,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            z = torch.complex(
                z_real_flat.reshape(B, T, N), z_imag_flat.reshape(B, T, N)
            )
            energy = self.energy_complex(x, z)
            energy.backward()
            return energy

        optimizer.step(closure)

        with torch.no_grad():
            z = torch.complex(
                z_real_flat.reshape(B, T, N), z_imag_flat.reshape(B, T, N)
            )
            a = z.abs()
            phi = torch.angle(z)
            phi = ops.wrap_phase(phi)

        if was_unbatched:
            return a[0], phi[0], z[0]
        return a, phi, z

    def infer_lbfgs_fixed_winding(
        self,
        x: Tensor,
        *,
        n_iters: int = 100,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Infer fixed-winding complex coefficients ``c`` with L-BFGS.

        Optimises the energy over unconstrained real and imaginary components
        of ``c`` via autograd on :meth:`energy_fixed_winding`. ``c`` has shape
        ``(B, N)``: one complex coefficient per video and basis function, with
        constant amplitude and linearly evolving phase across frames imposed by
        the fixed temporal templates. Returns the complex tensor ``c``.

        The optimisation is convex in ``c`` for fixed ``A`` and fixed winding
        assignments when the Laplace prior is used (quadratic reconstruction
        plus ``l1``-style magnitude sparsity).
        """
        x, was_unbatched = _as_batched(x, "x")
        self._validate_tensor(x, "x")
        if x.shape[-1] != self.n_input_dims:
            raise ValueError(
                f"x has {x.shape[-1]} input dimensions, expected "
                f"{self.n_input_dims}."
            )

        B, T, M = x.shape
        N = self.n_features

        # Initialise one complex coefficient per (video, basis function).
        init = self.config.infer_init
        if init == "correlation":
            correlations = self._correlate(x.mean(dim=1))
            c_init = 0.2 * torch.polar(correlations.abs(), torch.angle(correlations))
        elif init == "random":
            real = _randn(
                (B, N),
                generator=generator,
                dtype=x.dtype,
                device=x.device,
            )
            imag = _randn(
                (B, N),
                generator=generator,
                dtype=x.dtype,
                device=x.device,
            )
            c_init = 0.2 * torch.complex(real, imag)
        elif init == "zeros":
            c_init = x.new_zeros((B, N))
        else:
            raise ValueError(
                "init must be one of 'correlation', 'random' or 'zeros', "
                f"got {init!r}."
            )

        c_real_flat = c_init.real.reshape(-1).clone().detach().requires_grad_(True)
        c_imag_flat = c_init.imag.reshape(-1).clone().detach().requires_grad_(True)

        optimizer = torch.optim.LBFGS(
            [c_real_flat, c_imag_flat],
            max_iter=n_iters,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            c = torch.complex(
                c_real_flat.reshape(B, N), c_imag_flat.reshape(B, N)
            )
            energy = self.energy_fixed_winding(x, c)
            energy.backward()
            return energy

        optimizer.step(closure)

        with torch.no_grad():
            c = torch.complex(
                c_real_flat.reshape(B, N), c_imag_flat.reshape(B, N)
            )

        if was_unbatched:
            return c[0]
        return c

    def _initialise_coefficients_complex(
        self,
        x: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        """Initialise complex coefficients ``z`` of shape ``(B, T, N)``."""
        shape = (*x.shape[:2], self.n_features)
        init = self.config.infer_init

        if init == "correlation":
            correlations = self._correlate(x)
            return 0.2 * torch.polar(correlations.abs(), torch.angle(correlations))

        if init == "random":
            real = _randn(
                shape,
                generator=generator,
                dtype=x.dtype,
                device=x.device,
            )
            imag = _randn(
                shape,
                generator=generator,
                dtype=x.dtype,
                device=x.device,
            )
            return 0.2 * torch.complex(real, imag)

        if init == "zeros":
            return x.new_zeros(shape)

        raise ValueError(
            "init must be one of 'correlation', 'random' or 'zeros', "
            f"got {init!r}."
        )

    def forward(self, x: Tensor, **infer_kwargs) -> tuple[Tensor, Tensor]:
        """Run layer-1 inference; ``forward`` is an alias for :meth:`infer`."""
        return self.infer(x, **infer_kwargs)

    # ------------------------------------------------------------------
    # Basis update
    # ------------------------------------------------------------------
    @torch.no_grad()
    def adapt_basis_(self, grad_A: Tensor, eta: float, n_frames: int) -> None:
        """Apply one tangent-projected Adam step to ``A`` then symmetrically
        orthonormalise Re(A) and Im(A).

        ``eta`` is the fixed Adam learning rate passed through from the
        training loop. Roughly the maximum distance each atom moves per step.
        """
        if not torch.is_complex(grad_A):
            raise TypeError("grad_A must be a complex tensor.")
        if grad_A.shape != (self.n_input_dims, self.n_features):
            raise ValueError(
                f"grad_A must have shape {(self.n_input_dims, self.n_features)}, "
                f"got {tuple(grad_A.shape)}."
            )
        if n_frames <= 0:
            raise ValueError(f"n_frames must be positive, got {n_frames}.")
        if eta < 0:
            raise ValueError(f"eta must be non-negative, got {eta}.")

        eps = self.config.eps
        u, v = self.A_real, self.A_imag
        M = u.shape[0]

        # Per-frame average gradient.
        gr = grad_A.real / float(n_frames)
        gi = grad_A.imag / float(n_frames)

        # Remove gradient components the constraints would undo anyway:
        # radial (norm-changing) and cross (orthogonality-breaking) parts.
        uu = (u * gr).sum(dim=0)          # (N,) radial component on u
        vv = (v * gi).sum(dim=0)          # (N,) radial component on v
        uv = 0.5 * ((u * gi).sum(dim=0) + (v * gr).sum(dim=0))  # (N,) cross
        gr = gr - u * uu.unsqueeze(0) - v * uv.unsqueeze(0)
        gi = gi - v * vv.unsqueeze(0) - u * uv.unsqueeze(0)

        # Adam moments persist across calls via registered buffers.
        beta1 = LAYER1_ADAM_BETA1
        beta2 = LAYER1_ADAM_BETA2
        eps_adam = LAYER1_ADAM_EPS
        v_floor = LAYER1_ADAM_V_FLOOR

        self.adam_t += 1
        t = int(self.adam_t.item())

        self.adam_m_real.mul_(beta1).add_(gr, alpha=1.0 - beta1)
        self.adam_m_imag.mul_(beta1).add_(gi, alpha=1.0 - beta1)

        # One second moment per atom: mean over M dims of squared gradient.
        g2 = 0.5 * (gr.square() + gi.square()).mean(dim=0)  # (N,)
        self.adam_v.mul_(beta2).add_(g2, alpha=1.0 - beta2)

        # Bias-corrected second moment with floor to limit noise in weak atoms.
        v_hat = self.adam_v / (1.0 - beta2 ** t)
        v_hat = torch.maximum(v_hat, v_floor * v_hat.median())

        # Per-atom scale: eta is roughly the max distance each atom moves.
        scale = eta / ((2.0 * M * v_hat).sqrt() + eps_adam) / (1.0 - beta1 ** t)  # (N,)

        u.sub_(self.adam_m_real * scale.unsqueeze(0))
        v.sub_(self.adam_m_imag * scale.unsqueeze(0))

        # Symmetric orthonormalisation (replaces Gram-Schmidt + swap + renorm).
        u_n = u / u.norm(dim=0, keepdim=True).clamp(min=eps)
        v_n = v / v.norm(dim=0, keepdim=True).clamp(min=eps)
        s = u_n + v_n
        d = u_n - v_n
        s = s / s.norm(dim=0, keepdim=True).clamp(min=eps)
        d = d / d.norm(dim=0, keepdim=True).clamp(min=eps)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        u.copy_((s + d) * inv_sqrt2)
        v.copy_((s - d) * inv_sqrt2)

    @torch.no_grad()
    def constrain_basis_with_mask_(self, b_mask: Tensor) -> None:
        """Apply the circular mask to the basis in whitened space, then renormalise.

        ``b_mask`` has shape ``(M, M)`` and maps a whitened basis vector to its
        masked version via ``A_masked = b_mask @ A``. After masking, each column's
        real and imaginary parts are re-normalised to unit norm so the basis stays
        on the constraint manifold.
        """
        A = self.A  # (M, N) complex
        A_masked = b_mask.to(A.dtype) @ A
        eps = self.config.eps
        rn = torch.linalg.vector_norm(A_masked.real, dim=0).clamp(min=eps)
        im = torch.linalg.vector_norm(A_masked.imag, dim=0).clamp(min=eps)
        self.A_real.copy_(A_masked.real / rn)
        self.A_imag.copy_(A_masked.imag / im)

    def extra_repr(self) -> str:
        return (
            f"n_input_dims={self.n_input_dims}, "
            f"n_features={self.n_features}, "
            f"dtype={self.A_real.dtype}"
        )


__all__ = ["Layer1Config", "Layer1Terms", "Layer1", "load_layer1_basis"]
