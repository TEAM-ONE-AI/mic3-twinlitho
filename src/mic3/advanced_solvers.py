"""Advanced numerical inverse lithography solvers (nominal, process-robust, and v2.0 QAO).

All solvers strictly respect dose bounds [0, 4], preserve official forward models,
and use only nominal process inputs (plus symmetric physical uncertainty priors
for process-window optimization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

from mic3.torch_sim import (
    DEFAULT_CAP,
    ProcessEnsembleSim,
    ProcessParams,
    TorchTwinLitho,
    build_symmetric_process_window,
    quantize_v2_dose_ste,
    shift_2d,
    v2_dwell_step,
)


def soft_iou_loss(exposure: torch.Tensor, target: torch.Tensor, beta: float = 25.0, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable soft IoU loss per sample. Supports ``(..., H, W)``."""
    prob = torch.sigmoid(beta * (exposure - 1.0))
    inter = (prob * target).sum(dim=(-2, -1))
    union = (prob + target - prob * target).sum(dim=(-2, -1))
    iou = (inter + eps) / (union + eps)
    return 1.0 - iou


def balanced_hinge_loss_torch(
    exposure: torch.Tensor,
    target: torch.Tensor,
    margin: float = 0.035,
) -> torch.Tensor:
    """Class-balanced squared hinge loss matching ``src/mic3/solver.py``."""
    sign = 2.0 * target - 1.0
    p = target.mean(dim=(-2, -1), keepdim=True).clamp(1e-4, 1.0 - 1e-4)
    weight = 0.5 / torch.where(target > 0.5, p, 1.0 - p)
    violation = F.relu(margin - sign * (exposure - 1.0))
    return 0.5 * (weight * (violation**2)).sum(dim=(-2, -1))


def exposure_bce_loss(exposure: torch.Tensor, target: torch.Tensor, beta: float = 16.0) -> torch.Tensor:
    """Class-balanced binary cross-entropy on soft-developed exposure."""
    logits = beta * (exposure - 1.0)
    p = target.mean(dim=(-2, -1), keepdim=True).clamp(1e-4, 1.0 - 1e-4)
    weight = 0.5 / torch.where(target > 0.5, p, 1.0 - p)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (weight * bce).mean(dim=(-2, -1))


def binary_iou_np(exposure: np.ndarray, target: np.ndarray) -> float:
    pred = exposure >= 1.0
    t = target > 0.5
    union = int(np.count_nonzero(pred | t))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(pred & t) / union)


def _scipy_lbfgsb_torch(
    loss_fn,
    init_dose: np.ndarray,
    *,
    cap: float = DEFAULT_CAP,
    maxiter: int = 200,
    ftol: float = 1e-10,
    gtol: float = 1e-6,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    track_history: bool = False,
):
    """Run exact box-constrained SciPy L-BFGS-B on a differentiable PyTorch scalar loss."""
    shape = init_dose.shape
    bounds = [(0.0, float(cap))] * init_dose.size
    history: list[float] = []

    def fn(x_flat: np.ndarray):
        x_t = torch.tensor(x_flat.reshape(shape), dtype=dtype, device=device, requires_grad=True)
        loss = loss_fn(x_t)
        loss.backward()
        val = float(loss.detach().cpu().item())
        grad = x_t.grad.detach().cpu().numpy().astype(np.float64).ravel()
        if track_history:
            history.append(val)
        return val, grad

    res = minimize(
        fn,
        np.clip(init_dose, 0.0, cap).astype(np.float64).ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": ftol, "gtol": gtol},
    )
    dose = np.clip(res.x.reshape(shape), 0.0, cap)
    info = {
        "steps": int(res.nit),
        "nfev": int(res.nfev),
        "loss": float(res.fun),
        "stop": str(res.message),
        "history": history,
    }
    return dose, info


def solve_nominal_continuated(
    target: np.ndarray,
    params: ProcessParams,
    *,
    init_dose: np.ndarray | None = None,
    stage1_iters: int = 180,
    stage2_iters: int = 180,
    margin: float = 0.05,
    hinge_weight: float = 0.002,
    dose_weight: float = 0.0,
    betas: tuple[float, float] = (18.0, 55.0),
    device: str = "cpu",
    track_history: bool = False,
) -> tuple[np.ndarray, dict]:
    """Two-stage nominal continuation solver: hinge+soft-IoU warm stage -> sharp soft-IoU polish.

    Dramatically improves resolution-limited layouts (e.g. v2.0 thin rings) while keeping
    fast convergence and bounded doses in [0, 4].
    """
    sim = TorchTwinLitho(params, dtype=torch.float64, device=device)
    t_t = torch.tensor(target, dtype=torch.float64, device=device)
    if init_dose is None:
        # Drift-aligned initialization places initial dose in the writing frame
        init_t = shift_2d(t_t, -params.dx, -params.dy) * 1.8
        d0 = np.clip(init_t.cpu().numpy(), 0.0, params.cap)
    else:
        d0 = np.clip(np.asarray(init_dose, dtype=np.float64), 0.0, params.cap)

    total_steps = 0
    hist: list[float] = []
    best_dose = d0
    best_iou = -1.0

    # Stage 1: strong balanced hinge + smooth soft-IoU
    def loss_s1(d: torch.Tensor) -> torch.Tensor:
        e = sim.forward(d)
        l = (
            soft_iou_loss(e, t_t, beta=betas[0])
            + hinge_weight * balanced_hinge_loss_torch(e, t_t, margin=margin)
        )
        if dose_weight > 0.0:
            l = l + dose_weight * d.mean()
        return l

    d1, info1 = _scipy_lbfgsb_torch(
        loss_s1, d0, cap=params.cap, maxiter=stage1_iters, device=device, track_history=track_history
    )
    total_steps += info1["steps"]
    hist.extend(info1["history"])
    with torch.no_grad():
        iou1 = binary_iou_np(sim.forward(torch.tensor(d1, dtype=torch.float64, device=device)).cpu().numpy(), target)
    if iou1 > best_iou:
        best_iou, best_dose = iou1, d1

    if stage2_iters > 0:
        def loss_s2(d: torch.Tensor) -> torch.Tensor:
            e = sim.forward(d)
            l = (
                soft_iou_loss(e, t_t, beta=betas[1])
                + (0.25 * hinge_weight) * balanced_hinge_loss_torch(e, t_t, margin=margin * 0.6)
            )
            if dose_weight > 0.0:
                l = l + dose_weight * d.mean()
            return l

        d2, info2 = _scipy_lbfgsb_torch(
            loss_s2, d1, cap=params.cap, maxiter=stage2_iters, device=device, track_history=track_history
        )
        total_steps += info2["steps"]
        hist.extend(info2["history"])
        with torch.no_grad():
            iou2 = binary_iou_np(sim.forward(torch.tensor(d2, dtype=torch.float64, device=device)).cpu().numpy(), target)
        if iou2 >= best_iou:
            best_iou, best_dose = iou2, d2
    else:
        info2 = info1

    return best_dose, {
        "steps": total_steps,
        "loss": info2["loss"],
        "nominal_iou": best_iou,
        "stop": info2["stop"],
        "history": hist,
    }


def solve_process_window_robust(
    target: np.ndarray,
    nominal: ProcessParams,
    *,
    init_dose: np.ndarray | None = None,
    gain_delta: float = 0.15,
    core_rel_delta: float = 0.22,
    drift_radius: int = 1,
    include_combined_corners: bool = True,
    nominal_weight: float = 0.40,
    nominal_beta: float = 40.0,
    beta: float = 18.0,
    margin: float = 0.03,
    hinge_weight: float = 0.002,
    worst_case_tau: float = 0.0,
    dose_weight: float = 0.0,
    maxiter: int = 160,
    device: str = "cpu",
    track_history: bool = False,
) -> tuple[np.ndarray, dict]:
    """Sharp-Anchored Process-Window Optimization (PWO) over a symmetric uncertainty ensemble.

    Uses a sharp nominal soft-IoU + margin hinge anchor (preserving high nominal fidelity)
    combined with expected (and optional smooth worst-case) soft-IoU across symmetric gain,
    core blur, and isotropic drift perturbations around ``nominal``.
    """
    procs, weights = build_symmetric_process_window(
        nominal,
        gain_delta=gain_delta,
        core_rel_delta=core_rel_delta,
        drift_radius=drift_radius,
        include_combined_corners=include_combined_corners,
        nominal_weight=nominal_weight,
    )
    ens = ProcessEnsembleSim(procs, weights, dtype=torch.float64, device=device)
    t_t = torch.tensor(target, dtype=torch.float64, device=device).view(1, 1, *target.shape)

    if init_dose is None:
        init_t = shift_2d(t_t[0, 0], -nominal.dx, -nominal.dy) * 1.8
        d0 = np.clip(init_t.cpu().numpy(), 0.0, nominal.cap)
    else:
        d0 = np.clip(np.asarray(init_dose, dtype=np.float64), 0.0, nominal.cap)

    def loss_fn(d: torch.Tensor) -> torch.Tensor:
        exps = ens(d.view(1, 1, *target.shape))  # (1, M, H, W)
        t_exp = t_t.expand_as(exps)
        l_nom = soft_iou_loss(exps[:, 0], t_t[:, 0], beta=nominal_beta)[0]
        if hinge_weight > 0.0:
            l_nom = l_nom + hinge_weight * balanced_hinge_loss_torch(exps[:, 0], t_t[:, 0], margin=margin)[0]

        per_p = soft_iou_loss(exps[:, 1:], t_exp[:, 1:], beta=beta)[0]  # (M-1,)
        w_p = ens.weights[1:] / ens.weights[1:].sum()
        l_rob = (w_p * per_p).sum()
        if worst_case_tau > 0.0:
            smooth_max = (1.0 / worst_case_tau) * torch.logsumexp(worst_case_tau * per_p, dim=0)
            l_rob = 0.7 * l_rob + 0.3 * smooth_max

        loss = nominal_weight * l_nom + (1.0 - nominal_weight) * l_rob
        if dose_weight > 0.0:
            loss = loss + dose_weight * d.mean()
        return loss

    dose, info = _scipy_lbfgsb_torch(
        loss_fn, d0, cap=nominal.cap, maxiter=maxiter, device=device, track_history=track_history
    )
    info["n_corners"] = len(procs)
    return dose, info


def fast_refine_dose(
    target: np.ndarray,
    init_dose: np.ndarray,
    params: ProcessParams,
    *,
    steps: int = 10,
    mode: str = "nominal",
    margin: float = 0.035,
    beta: float = 30.0,
    hinge_weight: float = 0.002,
    robust_kwargs: dict | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, dict]:
    """Short-budget physics refinement starting from a learned prediction."""
    if mode == "nominal":
        sim = TorchTwinLitho(params, dtype=torch.float64, device=device)
        t_t = torch.tensor(target, dtype=torch.float64, device=device)

        def loss_fn(d: torch.Tensor) -> torch.Tensor:
            e = sim.forward(d)
            return soft_iou_loss(e, t_t, beta=beta) + hinge_weight * balanced_hinge_loss_torch(e, t_t, margin=margin)

        return _scipy_lbfgsb_torch(loss_fn, init_dose, cap=params.cap, maxiter=steps, device=device)

    if mode == "hinge":
        sim = TorchTwinLitho(params, dtype=torch.float64, device=device)
        t_t = torch.tensor(target, dtype=torch.float64, device=device)

        def loss_fn(d: torch.Tensor) -> torch.Tensor:
            return balanced_hinge_loss_torch(sim.forward(d), t_t, margin=margin)

        return _scipy_lbfgsb_torch(loss_fn, init_dose, cap=params.cap, maxiter=steps, device=device)

    if mode == "robust":
        kw = dict(robust_kwargs or {})
        kw["maxiter"] = steps
        return solve_process_window_robust(target, params, init_dose=init_dose, device=device, **kw)

    raise ValueError(f"Unknown refine mode: {mode}")


def _precompute_psf_1d_np(params: ProcessParams, size: int = 80):
    """Precompute exact 1D core/halo Toeplitz matrices (size x size) for ultra-fast rank-1 exposure updates."""
    sim = TorchTwinLitho(params, dtype=torch.float64, device="cpu")
    ck = sim.core_k.numpy()
    hk = sim.halo_k.numpy()
    rc = (len(ck) - 1) // 2
    rh = (len(hk) - 1) // 2

    idx = np.arange(size)
    diff = idx[:, None] - idx[None, :]  # out - in

    def make_mat(k, r):
        mat = np.zeros((size, size), dtype=np.float64)
        valid = np.abs(diff) <= r
        mat[valid] = k[diff[valid] + r]
        return mat

    mc = make_mat(ck, rc)
    mh = make_mat(hk, rh)
    return mc, mh


def discrete_coordinate_polish_v2(
    target: np.ndarray,
    init_dose: np.ndarray,
    params: ProcessParams,
    *,
    dose_step: float,
    lo_tick: int = 1,
    hi_tick: int = 30,
    max_passes: int = 6,
    prune_zero_impact: bool = True,
) -> tuple[np.ndarray, dict]:
    """Exact discrete coordinate ascent on binary IoU over the v2.0 dwell-tick lattice.

    Exploits linearity of the separable two-Gaussian PSF: changing a single pixel ``(y0, x0)``
    by ``delta`` adds ``delta * gain * ((1-f) * M_c[:, y0] ⊗ M_c[:, x0] + f * M_h[:, y0] ⊗ M_h[:, x0])``
    shifted by ``(dx, dy)`` directly to the exposure map in O(N^2) with tiny constants.

    Guarantees exact quantization (``planned_dose == delivered_dose``, RMSE = 0, skipped = 0).
    """
    n = target.shape[0]
    t_bool = target > 0.5
    mc, mh = _precompute_psf_1d_np(params, size=n)
    f = float(params.fraction)
    gain = float(params.gain)
    dx, dy = int(params.dx), int(params.dy)

    # Shift output rows/cols of the 1D blur matrices directly so each column gives exact shifted PSF!
    def shift_rows(m, d):
        out = np.zeros_like(m)
        if abs(d) < n:
            out[max(0, d) : min(n, n + d), :] = m[max(0, -d) : min(n, n - d), :]
        return out

    mc_y = shift_rows(mc, dy)
    mc_x = shift_rows(mc, dx)
    mh_y = shift_rows(mh, dy)
    mh_x = shift_rows(mh, dx)

    # Start from nearest valid tick grid
    ticks = np.floor(np.clip(init_dose, 0.0, params.cap) / dose_step + 0.5).astype(np.int64)
    ticks = np.clip(ticks, 0, hi_tick)
    ticks[ticks < lo_tick] = 0
    dose = ticks.astype(np.float64) * dose_step

    # Exact forward exposure: gain * ((1-f) * mc_y @ dose @ mc_x.T + f * mh_y @ dose @ mh_x.T)
    exposure = gain * ((1.0 - f) * (mc_y @ dose @ mc_x.T) + f * (mh_y @ dose @ mh_x.T))

    def current_iou(exp_arr: np.ndarray) -> tuple[float, int, int]:
        pred = exp_arr >= 1.0
        inter = int(np.count_nonzero(pred & t_bool))
        union = int(np.count_nonzero(pred | t_bool))
        return (inter / union if union else 1.0), inter, union

    best_iou, _, _ = current_iou(exposure)
    accepted_moves = 0

    for _pass in range(max_passes):
        improved_in_pass = False
        pred = exposure >= 1.0
        err = pred ^ t_bool
        if not err.any():
            break

        # Focus candidate pixels within Chebyshev radius 3 of any error pixel (in writing frame!)
        err_ys, err_xs = np.nonzero(err)
        cand_mask = np.zeros((n, n), dtype=bool)
        for ey, ex in zip(err_ys, err_xs):
            wy, wx = ey - dy, ex - dx
            y0, y1 = max(0, wy - 3), min(n, wy + 4)
            x0, x1 = max(0, wx - 3), min(n, wx + 4)
            cand_mask[y0:y1, x0:x1] = True

        # Order candidates by distance from errors / magnitude of local violation
        ys, xs = np.nonzero(cand_mask)
        # Deterministic ordering
        for y0, x0 in zip(ys, xs):
            cur_k = int(ticks[y0, x0])
            # Exact impulse response of pixel (y0, x0)
            imp = gain * (
                (1.0 - f) * np.outer(mc_y[:, y0], mc_x[:, x0])
                + f * np.outer(mh_y[:, y0], mh_x[:, x0])
            )
            # Test a curated set of step sizes (small fine tweaks + larger jumps)
            deltas = (-4, -2, -1, 1, 2, 4)
            best_local_k = cur_k
            best_local_iou = best_iou
            best_local_exp = None

            for dk in deltas:
                nk = cur_k + dk
                if nk < 0:
                    nk = 0
                elif 0 < nk < lo_tick:
                    nk = 0 if dk < 0 else lo_tick
                elif nk > hi_tick:
                    nk = hi_tick
                if nk == cur_k:
                    continue
                cand_exp = exposure + ((nk - cur_k) * dose_step) * imp
                cand_iou, _, _ = current_iou(cand_exp)
                if cand_iou > best_local_iou + 1e-12:
                    best_local_iou = cand_iou
                    best_local_k = nk
                    best_local_exp = cand_exp

            if best_local_k != cur_k and best_local_exp is not None:
                ticks[y0, x0] = best_local_k
                exposure = best_local_exp
                best_iou = best_local_iou
                accepted_moves += 1
                improved_in_pass = True

        if not improved_in_pass:
            break

    # Optional pass: prune low-tick peripheral shots that have zero effect on binary IoU
    # to reduce virtual scan commands and dwell+settling time without sacrificing fidelity.
    pruned = 0
    if prune_zero_impact:
        # Removing dose only decreases exposure. Preserve every foreground pixel
        # through a 1% gain loss, or its existing exposure if already fragile.
        # Anchor to the pre-prune map so tiny losses cannot accumulate.
        floor = np.where(t_bool, np.minimum(exposure, 1.0 / 0.99 + 1e-10), 0.0)
        # Sort active low-tick pixels first
        active_ys, active_xs = np.nonzero(ticks > 0)
        order = np.argsort(ticks[active_ys, active_xs])
        for idx in order:
            y0, x0 = int(active_ys[idx]), int(active_xs[idx])
            cur_k = int(ticks[y0, x0])
            if cur_k > 3:
                break
            imp = gain * (
                (1.0 - f) * np.outer(mc_y[:, y0], mc_x[:, x0])
                + f * np.outer(mh_y[:, y0], mh_x[:, x0])
            )
            cand_exp = exposure - (cur_k * dose_step) * imp
            cand_iou, _, _ = current_iou(cand_exp)
            if cand_iou >= best_iou - 1e-12 and np.all(cand_exp >= floor - 1e-13):
                ticks[y0, x0] = 0
                exposure = cand_exp
                best_iou = cand_iou
                pruned += 1

    final_dose = ticks.astype(np.float64) * dose_step
    return final_dose, {
        "discrete_iou": best_iou,
        "accepted_moves": accepted_moves,
        "pruned_shots": pruned,
        "active_shots": int(np.count_nonzero(ticks > 0)),
    }


def solve_v2_quantization_aware(
    target: np.ndarray,
    params: ProcessParams,
    *,
    init_dose: np.ndarray | None = None,
    dose_step: float | None = None,
    lo_tick: int = 1,
    hi_tick: int = 30,
    margin_schedule: Sequence[float] = (0.035, 0.015, 0.005),
    maxiter_per_stage: int = 450,
    polish_passes: int = 10,
    prune_zero_impact: bool = False,
    device: str = "cpu",
) -> tuple[np.ndarray, dict]:
    """Margin-Adaptive Convex Hinge + Exact Discrete Coordinate Polish for v2.0 virtual lithography.

    Exploits convexity of squared balanced hinge loss under linear forward physics:
    1. Solves convex balanced hinge starting at comfortable margin (0.035) to preserve
       robust exposure latitude on feasible layouts.
    2. Only if binary IoU < 1.0 (resolution-limited geometry, e.g. thin rings under 1.39 nm
       effective core), warm-starts and relaxes the requested margin along ``margin_schedule``.
    3. Applies exact discrete coordinate ascent directly on binary IoU over the 31-level
       v2.0 dwell-tick lattice, guaranteeing ``planned_dose == delivered_dose`` (RMSE = 0, skipped = 0).
    """
    if dose_step is None:
        dose_step, lo_tick, hi_tick = v2_dwell_step()

    sim = TorchTwinLitho(params, dtype=torch.float64, device=device)
    t_t = torch.tensor(target, dtype=torch.float64, device=device)
    if init_dose is None:
        d_cur = np.clip(1.6 * target, 0.0, params.cap).astype(np.float64)
    else:
        d_cur = np.clip(np.asarray(init_dose, dtype=np.float64), 0.0, params.cap)

    best_cont_dose = d_cur
    best_cont_iou = -1.0
    total_steps = 0
    selected_margin = margin_schedule[0]

    for m in margin_schedule:
        def loss_fn(d: torch.Tensor, _m: float = float(m)) -> torch.Tensor:
            return balanced_hinge_loss_torch(sim.forward(d), t_t, margin=_m)

        d_next, info = _scipy_lbfgsb_torch(
            loss_fn, d_cur, cap=params.cap, maxiter=maxiter_per_stage, ftol=1e-12, gtol=1e-7, device=device
        )
        total_steps += info["steps"]
        with torch.no_grad():
            iou_m = binary_iou_np(sim.forward(torch.tensor(d_next, dtype=torch.float64, device=device)).cpu().numpy(), target)
        d_cur = d_next
        if iou_m > best_cont_iou + 1e-12:
            best_cont_iou = iou_m
            best_cont_dose = d_next
            selected_margin = float(m)
        if best_cont_iou >= 1.0 - 1e-12:
            break

    # Exact discrete coordinate polish directly on binary IoU on the dwell-tick grid
    d_final, info_pol = discrete_coordinate_polish_v2(
        target,
        best_cont_dose,
        params,
        dose_step=dose_step,
        lo_tick=lo_tick,
        hi_tick=hi_tick,
        max_passes=polish_passes,
        prune_zero_impact=prune_zero_impact,
    )

    return d_final, {
        "cont_steps": total_steps,
        "selected_margin": selected_margin,
        "cont_iou": best_cont_iou,
        "final_iou": info_pol["discrete_iou"],
        "accepted_moves": info_pol["accepted_moves"],
        "pruned_shots": info_pol["pruned_shots"],
        "active_shots": info_pol["active_shots"],
    }
