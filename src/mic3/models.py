"""Learned and physics-unrolled neural architectures for TwinLitho inverse lithography.

Provides three architectures sharing a common physics-aligned, drift-equivariant frontend:
1. ``LithoUNet``: Multi-scale residual U-Net with FiLM process conditioning.
2. ``LithoFNOUNet``: Hybrid U-Net augmented with 2D spectral (Fourier) deconvolution blocks.
3. ``UnrolledILT``: Physics-unrolled learned proximal-gradient network embedding exact
   differentiable forward/adjoint operators at every iteration with recurrent momentum state.

All models strictly output bounded doses in ``[0, 4]`` and never see test process shifts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mic3.torch_sim import (
    DEFAULT_CAP,
    ProcessParams,
    TorchTwinLitho,
    separable_conv2d,
    shift_2d,
)


def process_feature_vector(params: ProcessParams, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized 4D process descriptor ``[core, halo, fraction, gain]``."""
    return torch.tensor(
        [
            (params.effective_core - 1.1) / 0.5,
            (params.halo - 13.0) / 5.0,
            (params.fraction - 0.18) / 0.1,
            (params.gain - 1.0) / 0.2,
        ],
        device=device,
        dtype=dtype,
    )


def build_physics_inputs(target: torch.Tensor, sim: TorchTwinLitho) -> torch.Tensor:
    """Build 4-channel drift-aligned physics input features ``(B, 4, H, W)``.

    Channels:
    0. ``t_write``: target shifted into writing frame ``(-dx, -dy)``
    1. ``valid``: field-of-view validity mask in writing frame
    2. ``blur_core(t_write)``: local forward-scattering density estimate
    3. ``blur_halo(t_write)``: long-range backscatter proximity estimate
    """
    if target.ndim == 2:
        target = target.unsqueeze(0).unsqueeze(0)
    elif target.ndim == 3:
        target = target.unsqueeze(1)
    p = sim.params
    t_write = shift_2d(target, -p.dx, -p.dy)
    valid = shift_2d(torch.ones_like(target), -p.dx, -p.dy)
    c_blur = separable_conv2d(t_write, sim.core_k.to(device=target.device, dtype=target.dtype))
    h_blur = separable_conv2d(t_write, sim.halo_k.to(device=target.device, dtype=target.dtype))
    return torch.cat([t_write, valid, c_blur, h_blur], dim=1)


class _ClampSTE(torch.autograd.Function):
    """Exact clamp to [0, cap] in forward; leaky slope outside bounds in backward to prevent dead pixels."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cap: float):
        ctx.cap = cap
        ctx.save_for_backward(x)
        return x.clamp(0.0, cap)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        inside = (x >= 0.0) & (x <= ctx.cap)
        # Allow small gradient when pushing back toward feasible box
        pull_back = ((x < 0.0) & (grad_output < 0.0)) | ((x > ctx.cap) & (grad_output > 0.0))
        mask = inside | pull_back
        grad = torch.where(mask, grad_output, 0.02 * grad_output)
        return grad, None


def clamp_box_ste(x: torch.Tensor, cap: float = DEFAULT_CAP) -> torch.Tensor:
    return _ClampSTE.apply(x, float(cap))


class FiLMResBlock(nn.Module):
    """Residual conv block with GroupNorm, SiLU, and FiLM process conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int = 4, dilation: int = 1):
        super().__init__()
        g1 = min(8, out_ch)
        while out_ch % g1 != 0:
            g1 -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(g1, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g1, out_ch)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class SpectralConv2d(nn.Module):
    """2D Fourier Neural Operator layer operating on low-frequency modes."""

    def __init__(self, channels: int, modes_h: int = 12, modes_w: int = 12):
        super().__init__()
        self.channels = channels
        self.modes_h = modes_h
        self.modes_w = modes_w
        scale = 1.0 / (channels * channels)
        self.w1 = nn.Parameter(scale * torch.randn(channels, channels, modes_h, modes_w, 2))
        self.w2 = nn.Parameter(scale * torch.randn(channels, channels, modes_h, modes_w, 2))
        self.bypass = nn.Conv2d(channels, channels, kernel_size=1)

    @staticmethod
    def _cmul(inp: torch.Tensor, weight_ri: torch.Tensor) -> torch.Tensor:
        w = torch.view_as_complex(weight_ri.contiguous())
        return torch.einsum("bixy,ioxy->boxy", inp, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_ft = torch.fft.rfft2(x.float(), norm="ortho")
        mh = min(self.modes_h, h // 2)
        mw = min(self.modes_w, w // 2 + 1)
        out_ft = torch.zeros_like(x_ft)
        out_ft[:, :, :mh, :mw] = self._cmul(x_ft[:, :, :mh, :mw], self.w1[:, :, :mh, :mw])
        out_ft[:, :, -mh:, :mw] = self._cmul(x_ft[:, :, -mh:, :mw], self.w2[:, :, :mh, :mw])
        spec = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho").to(dtype=x.dtype)
        return F.silu(spec + self.bypass(x))


class LithoUNet(nn.Module):
    """Multi-scale Residual U-Net with FiLM process conditioning and optional FNO spectral blocks."""

    def __init__(
        self,
        in_ch: int = 4,
        base_ch: int = 32,
        cond_dim: int = 4,
        use_fno: bool = False,
        cap: float = DEFAULT_CAP,
    ):
        super().__init__()
        self.cap = float(cap)
        self.use_fno = bool(use_fno)
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        self.enc1 = FiLMResBlock(in_ch, c1, cond_dim)
        self.enc2 = FiLMResBlock(c1, c2, cond_dim)
        self.enc3 = FiLMResBlock(c2, c3, cond_dim)
        self.bot1 = FiLMResBlock(c3, c4, cond_dim, dilation=2)
        self.bot2 = FiLMResBlock(c4, c4, cond_dim, dilation=1)

        if self.use_fno:
            self.fno2 = SpectralConv2d(c2, modes_h=12, modes_w=12)
            self.fno3 = SpectralConv2d(c3, modes_h=8, modes_w=8)
        else:
            self.fno2 = None
            self.fno3 = None

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = FiLMResBlock(c3 + c3, c3, cond_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = FiLMResBlock(c2 + c2, c2, cond_dim)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = FiLMResBlock(c1 + c1, c1, cond_dim)

        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c1, 1, kernel_size=1),
        )

    def forward(self, target: torch.Tensor, sim: TorchTwinLitho) -> torch.Tensor:
        if target.ndim == 2:
            t4 = target.unsqueeze(0).unsqueeze(0)
            squeeze_mode = 2
        elif target.ndim == 3:
            t4 = target.unsqueeze(1)
            squeeze_mode = 3
        else:
            t4 = target
            squeeze_mode = 4

        b = t4.shape[0]
        feats = build_physics_inputs(t4, sim)
        cond = process_feature_vector(sim.params, t4.device, t4.dtype).unsqueeze(0).expand(b, -1)

        e1 = self.enc1(feats, cond)  # 80x80
        e2 = self.enc2(F.avg_pool2d(e1, 2), cond)  # 40x40
        if self.fno2 is not None:
            e2 = e2 + self.fno2(e2)
        e3 = self.enc3(F.avg_pool2d(e2, 2), cond)  # 20x20
        if self.fno3 is not None:
            e3 = e3 + self.fno3(e3)

        b_feat = self.bot2(self.bot1(F.avg_pool2d(e3, 2), cond), cond)  # 10x10

        d3 = self.dec3(torch.cat([self.up3(b_feat), e3], dim=1), cond)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1), cond)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), cond)

        # Residual bias around 0 lets sigmoid cover [0, cap] cleanly
        dose = self.cap * torch.sigmoid(self.head(d1))
        if squeeze_mode == 2:
            return dose.squeeze(0).squeeze(0)
        if squeeze_mode == 3:
            return dose.squeeze(1)
        return dose


class _ProxUpdateBlock(nn.Module):
    """Learned multi-scale proximal-gradient update block with recurrent hidden state."""

    def __init__(self, in_ch: int, hidden_ch: int = 24, width: int = 32, cond_dim: int = 4):
        super().__init__()
        self.b1 = FiLMResBlock(in_ch + hidden_ch, width, cond_dim, dilation=1)
        self.b2 = FiLMResBlock(width, width, cond_dim, dilation=2)
        self.b3 = FiLMResBlock(width, width, cond_dim, dilation=1)
        self.to_delta = nn.Conv2d(width, 1, kernel_size=1)
        self.to_hidden = nn.Conv2d(width, hidden_ch, kernel_size=1)
        nn.init.zeros_(self.to_delta.bias)

    def forward(self, inp: torch.Tensor, h: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([inp, h], dim=1)
        x = self.b1(x, cond)
        x = self.b2(x, cond)
        x = self.b3(x, cond)
        delta = self.to_delta(x)
        h_next = h + 0.5 * torch.tanh(self.to_hidden(x))
        return delta, h_next


class UnrolledILT(nn.Module):
    """Physics-unrolled learned proximal-gradient network for inverse lithography.

    Embeds the exact differentiable forward ``A`` and adjoint ``A*`` operators inside
    every unrolled step, giving strong zero-shot generalization across unseen geometries
    (e.g., bowties, split rings) and process conditions (e.g., v2.0 effective core, STEM).
    """

    def __init__(
        self,
        num_steps: int = 6,
        hidden_ch: int = 20,
        width: int = 32,
        cond_dim: int = 4,
        shared_weights: bool = False,
        use_unet_init: bool = False,
        cap: float = DEFAULT_CAP,
    ):
        super().__init__()
        self.num_steps = int(num_steps)
        self.hidden_ch = int(hidden_ch)
        self.cap = float(cap)
        self.shared_weights = bool(shared_weights)

        if use_unet_init:
            self.init_net = LithoUNet(in_ch=4, base_ch=16, cond_dim=cond_dim, use_fno=False, cap=cap)
        else:
            self.init_net = nn.Sequential(
                nn.Conv2d(4, 24, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(24, 24, kernel_size=3, padding=2, dilation=2),
                nn.SiLU(),
                nn.Conv2d(24, 1, kernel_size=1),
            )
        self.use_unet_init = bool(use_unet_init)

        # Inputs per step: [d, t_write, valid, r_exp_write, g_soft, g_hinge, blur_halo_t] = 7 channels
        step_in_ch = 7
        if shared_weights:
            block = _ProxUpdateBlock(step_in_ch, hidden_ch=hidden_ch, width=width, cond_dim=cond_dim)
            self.blocks = nn.ModuleList([block for _ in range(num_steps)])
        else:
            self.blocks = nn.ModuleList(
                [_ProxUpdateBlock(step_in_ch, hidden_ch=hidden_ch, width=width, cond_dim=cond_dim) for _ in range(num_steps)]
            )
        # Learnable physical gradient step scales (initialized positive)
        self.step_scales = nn.Parameter(torch.full((num_steps,), 0.6))

    def forward(
        self,
        target: torch.Tensor,
        sim: TorchTwinLitho,
        *,
        return_trajectory: bool = False,
    ):
        if target.ndim == 2:
            t4 = target.unsqueeze(0).unsqueeze(0)
            squeeze_mode = 2
        elif target.ndim == 3:
            t4 = target.unsqueeze(1)
            squeeze_mode = 3
        else:
            t4 = target
            squeeze_mode = 4

        b, _, h_sz, w_sz = t4.shape
        p = sim.params
        feats = build_physics_inputs(t4, sim)
        t_write = feats[:, 0:1]
        valid = feats[:, 1:2]
        h_blur_t = feats[:, 3:4]
        cond = process_feature_vector(p, t4.device, t4.dtype).unsqueeze(0).expand(b, -1)

        if self.use_unet_init:
            d = self.init_net(t4, sim)
        else:
            d = clamp_box_ste(1.6 * t_write + self.init_net(feats), self.cap)

        h_state = torch.zeros((b, self.hidden_ch, h_sz, w_sz), device=t4.device, dtype=t4.dtype)
        sign = 2.0 * t4 - 1.0
        traj = [d] if return_trajectory else None

        for k in range(self.num_steps):
            exp = sim.forward(d)
            # Writing-frame exposure residual
            r_exp_write = shift_2d(exp - 1.0, -p.dx, -p.dy)
            # Exact physical adjoint of soft-developed error
            soft_err = torch.sigmoid(16.0 * (exp - 1.0)) - t4
            g_soft = sim.adjoint(soft_err)
            # Exact physical adjoint of margin hinge violation (margin=0.12 gives strong slope signal)
            viol = F.relu(0.12 - sign * (exp - 1.0))
            g_hinge = sim.adjoint(-sign * viol)

            step_inp = torch.cat([d, t_write, valid, r_exp_write, g_soft, g_hinge, h_blur_t], dim=1)
            delta, h_state = self.blocks[k](step_inp, h_state, cond)
            # Explicit physics descent term + learned proximal correction
            d = clamp_box_ste(d - self.step_scales[k] * g_soft + delta, self.cap)
            if traj is not None:
                traj.append(d)

        def _restore(x: torch.Tensor) -> torch.Tensor:
            if squeeze_mode == 2:
                return x.squeeze(0).squeeze(0)
            if squeeze_mode == 3:
                return x.squeeze(1)
            return x

        if traj is not None:
            return _restore(d), [_restore(x) for x in traj]
        return _restore(d)
