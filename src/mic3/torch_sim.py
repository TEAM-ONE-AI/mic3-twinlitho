"""Differentiable PyTorch implementation of TwinLitho (original and v2.0) forward/adjoint physics.

Designed for machine-precision numerical agreement with ``twinlitho.TwinLitho`` and
``twinlitho_workflows.Model`` while supporting batched GPU simulation, per-sample
process-parameter ensembles, and straight-through quantization for v2.0 virtual recipes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

FWHM_TO_SIGMA = 2.354820045
DEFAULT_SIZE = 80
DEFAULT_PITCH = 0.5
DEFAULT_CAP = 4.0


@dataclass(frozen=True)
class ProcessParams:
    """Process parameters shared between original TwinLitho and v2.0 workflows."""

    pitch: float = 0.5
    core: float = 1.1
    halo: float = 13.0
    fraction: float = 0.18
    gain: float = 1.0
    contrast: float = 12.0
    dx: int = 0
    dy: int = 0
    cap: float = 4.0
    probe_fwhm_nm: float | None = None

    @property
    def effective_core(self) -> float:
        if self.probe_fwhm_nm is None:
            return float(self.core)
        return float(math.hypot(self.core, self.probe_fwhm_nm / FWHM_TO_SIGMA))

    @classmethod
    def from_original(cls, process) -> "ProcessParams":
        return cls(
            pitch=float(process.pitch),
            core=float(process.core),
            halo=float(process.halo),
            fraction=float(process.fraction),
            gain=float(process.gain),
            contrast=float(process.contrast),
            dx=int(process.dx),
            dy=int(process.dy),
            cap=float(process.cap),
            probe_fwhm_nm=None,
        )

    @classmethod
    def from_v2(cls, settings) -> "ProcessParams":
        return cls(
            pitch=DEFAULT_PITCH,
            core=float(settings.core),
            halo=float(settings.halo),
            fraction=float(settings.fraction),
            gain=float(settings.gain),
            contrast=12.0,
            dx=int(settings.dx),
            dy=int(settings.dy),
            cap=DEFAULT_CAP,
            probe_fwhm_nm=float(settings.probe_fwhm_nm),
        )


def gaussian_kernel_1d(
    sigma_nm: float,
    pitch: float = DEFAULT_PITCH,
    size: int = DEFAULT_SIZE,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Exact 1D Gaussian kernel matching ``twinlitho.gaussian`` and ``twinlitho_workflows.kernel``.

    Normalizes over the full ``[-radius, radius]`` support where ``radius = ceil(4 * sigma / pitch)``,
    then clips to ``min(radius, size - 1)`` because zero-padded convolution on length ``size``
    never accesses offsets ``>= size``.
    """
    sigma_px = float(sigma_nm) / float(pitch)
    radius = int(math.ceil(4.0 * sigma_px))
    x = torch.arange(-radius, radius + 1, dtype=torch.float64, device=device)
    weights = torch.exp(-0.5 * (x / sigma_px) ** 2)
    weights = weights / weights.sum()
    u = min(radius, size - 1)
    weights = weights[radius - u : radius + u + 1]
    return weights.to(dtype=dtype)


def shift_2d(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Translate ``(..., H, W)`` tensor by integer ``(dx, dy)`` with zero fill.

    Matches ``twinlitho.shift(a, dx, dy)``: positive ``dx`` shifts right (increasing col),
    positive ``dy`` shifts down (increasing row).
    """
    if dx == 0 and dy == 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    out = torch.zeros_like(x)
    if abs(dx) < w and abs(dy) < h:
        y0, y1 = max(0, dy), min(h, h + dy)
        x0, x1 = max(0, dx), min(w, w + dx)
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        out[..., y0:y1, x0:x1] = x[..., sy0:sy1, sx0:sx1]
    return out


def separable_conv2d(x: torch.Tensor, k1d: torch.Tensor) -> torch.Tensor:
    """Apply symmetric 1D kernel ``k1d`` along height and width with zero-padding.

    Supports input shape ``(B, C, H, W)``.
    """
    r = (k1d.numel() - 1) // 2
    c = x.shape[1]
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    out = F.conv2d(x, ky, padding=(r, 0), groups=c)
    out = F.conv2d(out, kx, padding=(0, r), groups=c)
    return out


def _as_4d(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    ndim = x.ndim
    if ndim == 2:
        return x.unsqueeze(0).unsqueeze(0), 2
    if ndim == 3:
        return x.unsqueeze(1), 3
    if ndim == 4:
        return x, 4
    raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(x.shape)}")


def _restore_ndim(x: torch.Tensor, ndim: int) -> torch.Tensor:
    if ndim == 2:
        return x.squeeze(0).squeeze(0)
    if ndim == 3:
        return x.squeeze(1)
    return x


class TorchTwinLitho(torch.nn.Module):
    """Differentiable PyTorch TwinLitho simulator for a fixed process condition."""

    def __init__(
        self,
        params: ProcessParams,
        *,
        size: int = DEFAULT_SIZE,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.params = params
        self.size = int(size)
        core_k = gaussian_kernel_1d(params.effective_core, params.pitch, size, dtype=dtype, device=device)
        halo_k = gaussian_kernel_1d(params.halo, params.pitch, size, dtype=dtype, device=device)
        self.register_buffer("core_k", core_k)
        self.register_buffer("halo_k", halo_k)

    def blur(self, x: torch.Tensor) -> torch.Tensor:
        x4, ndim = _as_4d(x)
        f = self.params.fraction
        out = (1.0 - f) * separable_conv2d(x4, self.core_k) + f * separable_conv2d(x4, self.halo_k)
        return _restore_ndim(out, ndim)

    def forward(self, dose: torch.Tensor) -> torch.Tensor:
        x4, ndim = _as_4d(dose)
        blurred = self.blur(x4)
        shifted = shift_2d(blurred, self.params.dx, self.params.dy)
        out = self.params.gain * shifted
        return _restore_ndim(out, ndim)

    def adjoint(self, signal: torch.Tensor) -> torch.Tensor:
        x4, ndim = _as_4d(signal)
        unshifted = shift_2d(x4, -self.params.dx, -self.params.dy)
        out = self.params.gain * self.blur(unshifted)
        return _restore_ndim(out, ndim)

    def develop_soft(self, exposure: torch.Tensor, contrast: float | None = None) -> torch.Tensor:
        beta = self.params.contrast if contrast is None else float(contrast)
        return torch.sigmoid(beta * (exposure - 1.0))

    def develop_hard(self, exposure: torch.Tensor) -> torch.Tensor:
        return (exposure >= 1.0).to(exposure.dtype)


class ProcessEnsembleSim(torch.nn.Module):
    """Vectorized multi-process forward simulator for robust optimization and training.

    Evaluates a batch of dose maps ``(B, 1, H, W)`` under ``M`` process conditions
    simultaneously, returning exposures of shape ``(B, M, H, W)``.
    Grouped convolutions are used so all ``M`` PSFs run in parallel on GPU.
    """

    def __init__(
        self,
        processes: Sequence[ProcessParams],
        weights: Sequence[float] | None = None,
        *,
        size: int = DEFAULT_SIZE,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if len(processes) == 0:
            raise ValueError("processes must be non-empty")
        self.processes = tuple(processes)
        self.size = int(size)
        m = len(processes)
        if weights is None:
            w = torch.full((m,), 1.0 / m, dtype=dtype, device=device)
        else:
            w = torch.tensor(weights, dtype=dtype, device=device)
            w = w / w.sum()
        self.register_buffer("weights", w)

        # Build padded kernel banks for grouped conv over M process conditions.
        core_kernels = [
            gaussian_kernel_1d(p.effective_core, p.pitch, size, dtype=dtype, device=device)
            for p in processes
        ]
        halo_kernels = [
            gaussian_kernel_1d(p.halo, p.pitch, size, dtype=dtype, device=device)
            for p in processes
        ]
        self.core_r = max((k.numel() - 1) // 2 for k in core_kernels)
        self.halo_r = max((k.numel() - 1) // 2 for k in halo_kernels)

        core_bank = torch.zeros((m, 1, 2 * self.core_r + 1), dtype=dtype, device=device)
        halo_bank = torch.zeros((m, 1, 2 * self.halo_r + 1), dtype=dtype, device=device)
        for i, (ck, hk) in enumerate(zip(core_kernels, halo_kernels)):
            rc = (ck.numel() - 1) // 2
            rh = (hk.numel() - 1) // 2
            core_bank[i, 0, self.core_r - rc : self.core_r + rc + 1] = ck
            halo_bank[i, 0, self.halo_r - rh : self.halo_r + rh + 1] = hk

        self.register_buffer("core_ky", core_bank.unsqueeze(-1))  # (M, 1, 2r+1, 1)
        self.register_buffer("core_kx", core_bank.unsqueeze(-2))  # (M, 1, 1, 2r+1)
        self.register_buffer("halo_ky", halo_bank.unsqueeze(-1))
        self.register_buffer("halo_kx", halo_bank.unsqueeze(-2))

        fractions = torch.tensor([p.fraction for p in processes], dtype=dtype, device=device).view(1, m, 1, 1)
        gains = torch.tensor([p.gain for p in processes], dtype=dtype, device=device).view(1, m, 1, 1)
        self.register_buffer("fractions", fractions)
        self.register_buffer("gains", gains)
        self.shifts = tuple((int(p.dx), int(p.dy)) for p in processes)
        self._unique_shifts = tuple(dict.fromkeys(self.shifts))
        self._shift_groups = {
            s: [i for i, si in enumerate(self.shifts) if si == s] for s in self._unique_shifts
        }

    def forward(self, dose: torch.Tensor) -> torch.Tensor:
        """Return exposures of shape ``(B, M, H, W)`` for dose ``(B, 1, H, W)`` or ``(B, H, W)``."""
        x4, _ = _as_4d(dose)
        if x4.shape[1] != 1:
            raise ValueError(f"Expected single-channel dose, got shape {tuple(x4.shape)}")
        b, _, h, w = x4.shape
        m = len(self.processes)
        xm = x4.expand(b, m, h, w).contiguous()

        c = F.conv2d(xm, self.core_ky, padding=(self.core_r, 0), groups=m)
        c = F.conv2d(c, self.core_kx, padding=(0, self.core_r), groups=m)
        hl = F.conv2d(xm, self.halo_ky, padding=(self.halo_r, 0), groups=m)
        hl = F.conv2d(hl, self.halo_kx, padding=(0, self.halo_r), groups=m)
        blurred = (1.0 - self.fractions) * c + self.fractions * hl

        if len(self._unique_shifts) == 1:
            dx, dy = self._unique_shifts[0]
            shifted = shift_2d(blurred, dx, dy)
        else:
            shifted = torch.zeros_like(blurred)
            for (dx, dy), idxs in self._shift_groups.items():
                shifted[:, idxs] = shift_2d(blurred[:, idxs], dx, dy)
        return self.gains * shifted


def batched_variable_forward(
    dose: torch.Tensor,
    processes: Sequence[ProcessParams],
    *,
    size: int = DEFAULT_SIZE,
) -> torch.Tensor:
    """Apply a distinct process condition ``processes[i]`` to each sample ``dose[i]``.

    ``dose`` has shape ``(B, 1, H, W)`` and ``len(processes) == B``.
    """
    x4, ndim = _as_4d(dose)
    b, c, h, w = x4.shape
    if c != 1 or len(processes) != b:
        raise ValueError("Expected dose shape (B, 1, H, W) matching len(processes)")
    dtype, device = x4.dtype, x4.device

    core_kernels = [
        gaussian_kernel_1d(p.effective_core, p.pitch, size, dtype=dtype, device=device) for p in processes
    ]
    halo_kernels = [
        gaussian_kernel_1d(p.halo, p.pitch, size, dtype=dtype, device=device) for p in processes
    ]
    rc_max = max((k.numel() - 1) // 2 for k in core_kernels)
    rh_max = max((k.numel() - 1) // 2 for k in halo_kernels)

    core_bank = torch.zeros((b, 1, 2 * rc_max + 1), dtype=dtype, device=device)
    halo_bank = torch.zeros((b, 1, 2 * rh_max + 1), dtype=dtype, device=device)
    for i, (ck, hk) in enumerate(zip(core_kernels, halo_kernels)):
        rc = (ck.numel() - 1) // 2
        rh = (hk.numel() - 1) // 2
        core_bank[i, 0, rc_max - rc : rc_max + rc + 1] = ck
        halo_bank[i, 0, rh_max - rh : rh_max + rh + 1] = hk

    xb = x4.view(1, b, h, w)
    cb = F.conv2d(xb, core_bank.unsqueeze(-1), padding=(rc_max, 0), groups=b)
    cb = F.conv2d(cb, core_bank.unsqueeze(-2), padding=(0, rc_max), groups=b)
    hb = F.conv2d(xb, halo_bank.unsqueeze(-1), padding=(rh_max, 0), groups=b)
    hb = F.conv2d(hb, halo_bank.unsqueeze(-2), padding=(0, rh_max), groups=b)

    frac = torch.tensor([p.fraction for p in processes], dtype=dtype, device=device).view(b, 1, 1, 1)
    gain = torch.tensor([p.gain for p in processes], dtype=dtype, device=device).view(b, 1, 1, 1)
    blurred = (1.0 - frac) * cb.view(b, 1, h, w) + frac * hb.view(b, 1, h, w)

    out = torch.zeros_like(blurred)
    for i, p in enumerate(processes):
        out[i : i + 1] = shift_2d(blurred[i : i + 1], p.dx, p.dy)
    return _restore_ndim(gain * out, ndim)


def v2_dwell_step(
    threshold_uC_cm2: float = 300.0,
    current_pA: float = 10.0,
    tick_us: float = 0.01,
    pitch_nm: float = DEFAULT_PITCH,
    min_us: float = 0.01,
    max_us: float = 100.0,
    cap: float = DEFAULT_CAP,
) -> tuple[float, int, int]:
    """Return ``(dose_step, lo_tick, hi_tick)`` matching ``twinlitho_workflows.recipe``."""
    factor = 0.01 * threshold_uC_cm2 * (pitch_nm**2) / current_pA
    lo = max(1, int(math.ceil(min_us / tick_us - 1e-10)))
    hi = min(
        int(math.floor(max_us / tick_us + 1e-10)),
        int(math.floor(cap * factor / tick_us + 1e-10)),
    )
    dose_step = tick_us / factor
    return dose_step, lo, hi


def quantize_v2_dose_ste(
    dose: torch.Tensor,
    *,
    dose_step: float = 0.01 / 0.075,
    lo_tick: int = 1,
    hi_tick: int = 30,
) -> torch.Tensor:
    """Exact v2.0 dwell-tick quantization with straight-through gradient estimator."""
    ticks = torch.floor(dose / dose_step + 0.5)
    ticks = torch.clamp(ticks, max=float(hi_tick))
    ticks = torch.where(ticks < float(lo_tick), torch.zeros_like(ticks), ticks)
    quantized = ticks * dose_step
    return dose + (quantized - dose).detach()


def build_symmetric_process_window(
    nominal: ProcessParams,
    *,
    gain_delta: float = 0.14,
    core_rel_delta: float = 0.20,
    drift_radius: int = 1,
    include_combined_corners: bool = True,
    nominal_weight: float = 0.25,
) -> tuple[list[ProcessParams], list[float]]:
    """Construct a principled, symmetric process-uncertainty ensemble around ``nominal``.

    Defined purely from physical e-beam uncertainty priors (symmetric gain/dose sensitivity,
    beam spot blur/defocus, and isotropic stage/beam placement jitter), completely independent
    of any test-split process shift.
    """
    from dataclasses import replace

    procs: list[ProcessParams] = [nominal]
    weights: list[float] = [nominal_weight]

    perturbations: list[ProcessParams] = []
    # 1. Pure gain perturbations (symmetric)
    for dg in (-gain_delta, +gain_delta):
        perturbations.append(replace(nominal, gain=nominal.gain * (1.0 + dg)))

    # 2. Pure core blur perturbations (symmetric relative scale)
    for dc in (-core_rel_delta, +core_rel_delta):
        perturbations.append(replace(nominal, core=max(0.15, nominal.core * (1.0 + dc))))

    # 3. Isotropic drift perturbations (zero-mean)
    if drift_radius >= 1:
        for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            perturbations.append(replace(nominal, dx=nominal.dx + ddx, dy=nominal.dy + ddy))
    if drift_radius >= 2:
        for ddx, ddy in ((2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            perturbations.append(replace(nominal, dx=nominal.dx + ddx, dy=nominal.dy + ddy))

    # 4. Combined gain x core corners (all 4 symmetric corners, zero bias)
    if include_combined_corners:
        for dg in (-gain_delta, +gain_delta):
            for dc in (-core_rel_delta, +core_rel_delta):
                perturbations.append(
                    replace(
                        nominal,
                        gain=nominal.gain * (1.0 + dg),
                        core=max(0.15, nominal.core * (1.0 + dc)),
                    )
                )

    rem = (1.0 - nominal_weight) / max(1, len(perturbations))
    procs.extend(perturbations)
    weights.extend([rem] * len(perturbations))
    return procs, weights
