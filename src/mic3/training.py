"""Reusable PyTorch training, evaluation, and MLflow logging pipeline for TwinLitho models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Sequence

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import twinlitho as orig

from mic3.advanced_solvers import balanced_hinge_loss_torch, soft_iou_loss
from mic3.geometries import (
    DIVERSE_TRAIN_EXTRA_FAMILIES,
    INDIST_FAMILIES,
    VAL_INDIST_SEEDS,
    VAL_UNSEEN_FAMILIES,
    VAL_UNSEEN_SEEDS,
    novel_geometry,
)
from mic3.models import LithoUNet, UnrolledILT
from mic3.torch_sim import (
    ProcessEnsembleSim,
    ProcessParams,
    TorchTwinLitho,
    build_symmetric_process_window,
)


def setup_mlflow(experiment_name: str = "mic3-twinlitho", tracking_uri: str = "http://127.0.0.1:5000") -> bool:
    """Configure MLflow tracking; returns True if server is reachable."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    uri = os.environ.get("MLFLOW_TRACKING_URI", tracking_uri)
    exp = os.environ.get("MLFLOW_EXPERIMENT_NAME", experiment_name)
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(exp)
        return True
    except Exception as exc:
        print(f"[mlflow] Warning: could not connect to {uri}: {exc}", flush=True)
        return False


def generate_mask_bank(families: Sequence[str], seeds: Sequence[int]) -> np.ndarray:
    """Pre-generate binary (N, 80, 80) float32 masks deterministically."""
    masks = [novel_geometry(f, int(s)).astype(np.float32) for f in families for s in seeds]
    return np.stack(masks, axis=0)


def batch_hard_iou(exposures: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact binary IoU per element over last two spatial dims."""
    pred = exposures >= 1.0
    t = targets > 0.5
    inter = (pred & t).sum(dim=(-2, -1)).float()
    union = (pred | t).sum(dim=(-2, -1)).float()
    return torch.where(union > 0, inter / union.clamp(min=1.0), torch.ones_like(inter))


@dataclass
class TrainConfig:
    run_name: str
    arch: str  # "unet", "fno_unet", "unrolled6", "unrolled8"
    mode: str  # "nominal_phys", "supervised", "hybrid_sup_phys", "robust_bal", "robust_strong", "universal_nom", "universal_rob"
    epochs: int = 80
    batch_size: int = 32
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    seed: int = 2026
    n_train_per_fam: int = 800
    diverse_shapes: bool = False
    base_ch: int = 32
    unrolled_width: int = 32
    unrolled_hidden: int = 20
    use_unet_init: bool = False
    dose_weight: float = 0.0
    hinge_weight: float = 0.002
    hinge_margin: float = 0.045
    sup_weight: float = 0.0
    sup_dataset_path: str | None = None
    # Process window params (used when mode is robust_*)
    pw_gain_delta: float = 0.15
    pw_core_delta: float = 0.22
    pw_drift_radius: int = 1
    pw_nominal_weight: float = 0.40
    pw_worst_case_tau: float = 0.0
    out_dir: str = "checkpoints"


def build_model(cfg: TrainConfig) -> nn.Module:
    if cfg.arch == "unet":
        return LithoUNet(base_ch=cfg.base_ch, use_fno=False)
    if cfg.arch == "fno_unet":
        return LithoUNet(base_ch=cfg.base_ch, use_fno=True)
    if cfg.arch == "unrolled6":
        return UnrolledILT(
            num_steps=6,
            hidden_ch=cfg.unrolled_hidden,
            width=cfg.unrolled_width,
            use_unet_init=cfg.use_unet_init,
        )
    if cfg.arch == "unrolled8":
        return UnrolledILT(
            num_steps=8,
            hidden_ch=cfg.unrolled_hidden,
            width=cfg.unrolled_width,
            use_unet_init=cfg.use_unet_init,
        )
    raise ValueError(f"Unknown arch: {cfg.arch}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sample_random_process(rng: np.random.Generator) -> ProcessParams:
    """Sample a plausible lithography process for universal process-conditioned training."""
    core = float(rng.uniform(0.50, 1.75))
    halo = float(rng.uniform(10.0, 22.0))
    fraction = float(rng.uniform(0.07, 0.25))
    gain = float(rng.uniform(0.85, 1.15))
    dx = int(rng.integers(-3, 4))
    dy = int(rng.integers(-3, 4))
    return ProcessParams(
        pitch=0.5,
        core=core,
        halo=halo,
        fraction=fraction,
        gain=gain,
        contrast=12.0,
        dx=dx,
        dy=dy,
        cap=4.0,
    )


def evaluate_on_validation(
    model: nn.Module,
    val_indist: torch.Tensor,
    val_unseen: torch.Tensor,
    sim_nom: TorchTwinLitho,
    val_shift_sims: dict[str, TorchTwinLitho],
    batch_size: int = 32,
) -> dict[str, float]:
    """Evaluate a model on independent validation layouts and validation process shifts."""
    model.eval()
    device = next(model.parameters()).device

    def predict_all(masks: torch.Tensor) -> torch.Tensor:
        outs = []
        with torch.no_grad():
            for i in range(0, masks.shape[0], batch_size):
                mb = masks[i : i + batch_size].to(device)
                outs.append(model(mb, sim_nom))
        return torch.cat(outs, dim=0)

    d_ind = predict_all(val_indist)
    d_uns = predict_all(val_unseen)
    m_ind = val_indist.to(device)
    m_uns = val_unseen.to(device)

    metrics_out: dict[str, float] = {}
    with torch.no_grad():
        e_ind = sim_nom.forward(d_ind)
        e_uns = sim_nom.forward(d_uns)
        metrics_out["val_nom_iou"] = float(batch_hard_iou(e_ind, m_ind).mean().item())
        metrics_out["val_unseen_iou"] = float(batch_hard_iou(e_uns, m_uns).mean().item())
        metrics_out["val_mean_dose"] = float(d_ind.mean().item())

        shift_ious = []
        for sname, ssim in val_shift_sims.items():
            es = ssim.forward(d_ind)
            iou_s = float(batch_hard_iou(es, m_ind).mean().item())
            metrics_out[f"val_{sname}_iou"] = iou_s
            shift_ious.append(iou_s)
        metrics_out["val_shift_mean_iou"] = float(np.mean(shift_ious))
    return metrics_out


def train_model(cfg: TrainConfig) -> dict:
    """Run full reproducible training with MLflow tracking, saving best checkpoint and curves."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Nominal original process (dx=2, dy=-1)
    nom_orig = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    p_nom = ProcessParams.from_original(nom_orig)
    sim_nom = TorchTwinLitho(p_nom, dtype=torch.float32, device=device)

    # Independent validation shifts (strictly distinct from official shift)
    val_shift_procs = {
        "gb": replace(nom_orig, gain=0.88, core=1.30),
        "boost": replace(nom_orig, dx=1, dy=0, gain=1.12, core=0.95),
        "1px_gb": replace(nom_orig, dx=1, dy=-2, gain=0.88, core=1.28),
        "2px_gb_a": replace(nom_orig, dx=0, dy=-2, gain=0.86, core=1.32),
        "2px_gb_b": replace(nom_orig, dx=3, dy=-3, gain=0.86, core=1.32),
    }
    val_shift_sims = {
        k: TorchTwinLitho(ProcessParams.from_original(v), dtype=torch.float32, device=device)
        for k, v in val_shift_procs.items()
    }

    # Build process-window ensemble for robust modes
    ens_rob = None
    if cfg.mode in ("robust_bal", "robust_strong"):
        procs_pw, weights_pw = build_symmetric_process_window(
            p_nom,
            gain_delta=cfg.pw_gain_delta,
            core_rel_delta=cfg.pw_core_delta,
            drift_radius=cfg.pw_drift_radius,
            include_combined_corners=True,
            nominal_weight=cfg.pw_nominal_weight,
        )
        ens_rob = ProcessEnsembleSim(procs_pw, weights_pw, dtype=torch.float32, device=device)

    # Validation banks (strictly seeds 500..519 and 600..619, NO bowties)
    val_indist = torch.from_numpy(generate_mask_bank(INDIST_FAMILIES, VAL_INDIST_SEEDS)).unsqueeze(1)
    val_unseen = torch.from_numpy(generate_mask_bank(VAL_UNSEEN_FAMILIES, VAL_UNSEEN_SEEDS)).unsqueeze(1)

    # Training bank (strictly seeds >= 1000, NO bowties)
    sup_doses = None
    if cfg.sup_dataset_path is not None:
        data = np.load(cfg.sup_dataset_path)
        train_masks = torch.from_numpy(data["targets"].astype(np.float32)).unsqueeze(1)
        sup_doses = torch.from_numpy(data["doses"].astype(np.float32)).unsqueeze(1)
    else:
        fams = list(INDIST_FAMILIES) + (list(DIVERSE_TRAIN_EXTRA_FAMILIES) if cfg.diverse_shapes else [])
        seeds = list(range(1000, 1000 + cfg.n_train_per_fam))
        train_masks = torch.from_numpy(generate_mask_bank(fams, seeds)).unsqueeze(1)

    n_train = train_masks.shape[0]
    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.02)

    out_dir = Path(cfg.out_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    mlflow_ok = setup_mlflow()

    print(
        f"[{cfg.run_name}] arch={cfg.arch} mode={cfg.mode} params={n_params:,} "
        f"train={n_train} epochs={cfg.epochs} device={device}",
        flush=True,
    )

    def _compute_physics_loss(dose_pred: torch.Tensor, tgt: torch.Tensor, sim_cur: TorchTwinLitho, beta: float) -> torch.Tensor:
        if cfg.mode in ("nominal_phys", "hybrid_sup_phys", "universal_nom"):
            exp = sim_cur.forward(dose_pred)
            l = soft_iou_loss(exp, tgt, beta=beta).mean()
            if cfg.hinge_weight > 0.0:
                l = l + cfg.hinge_weight * balanced_hinge_loss_torch(exp, tgt, margin=cfg.hinge_margin).mean()
        elif cfg.mode in ("robust_bal", "robust_strong"):
            assert ens_rob is not None
            exps = ens_rob(dose_pred)  # (B, M, H, W)
            t_exp = tgt.expand_as(exps)
            # Nominal anchor gets sharp beta; perturbed corners get smooth beta
            l_nom = soft_iou_loss(exps[:, 0], tgt[:, 0], beta=min(45.0, beta * 1.4)).mean()
            if cfg.hinge_weight > 0.0:
                l_nom = l_nom + cfg.hinge_weight * balanced_hinge_loss_torch(exps[:, 0], tgt[:, 0], margin=0.035).mean()
            per_p = soft_iou_loss(exps[:, 1:], t_exp[:, 1:], beta=min(24.0, beta)).mean(dim=0)  # (M-1,)
            w_p = ens_rob.weights[1:] / ens_rob.weights[1:].sum()
            l_rob = (w_p * per_p).sum()
            if cfg.pw_worst_case_tau > 0.0:
                l_rob = 0.7 * l_rob + 0.3 * (1.0 / cfg.pw_worst_case_tau) * torch.logsumexp(
                    cfg.pw_worst_case_tau * per_p, dim=0
                )
            l = cfg.pw_nominal_weight * l_nom + (1.0 - cfg.pw_nominal_weight) * l_rob
        elif cfg.mode == "universal_rob":
            # Build a fast symmetric 7-corner process window around the current sampled process
            procs_u, weights_u = build_symmetric_process_window(
                sim_cur.params,
                gain_delta=cfg.pw_gain_delta,
                core_rel_delta=cfg.pw_core_delta,
                drift_radius=1,
                include_combined_corners=False,
                nominal_weight=cfg.pw_nominal_weight,
            )
            ens_u = ProcessEnsembleSim(procs_u, weights_u, dtype=torch.float32, device=device)
            exps = ens_u(dose_pred)
            t_exp = tgt.expand_as(exps)
            l_nom = soft_iou_loss(exps[:, 0], tgt[:, 0], beta=min(40.0, beta * 1.3)).mean()
            per_p = soft_iou_loss(exps[:, 1:], t_exp[:, 1:], beta=min(22.0, beta)).mean(dim=0)
            w_p = ens_u.weights[1:] / ens_u.weights[1:].sum()
            l = cfg.pw_nominal_weight * l_nom + (1.0 - cfg.pw_nominal_weight) * (w_p * per_p).sum()
        else:
            raise ValueError(f"Unexpected physics mode: {cfg.mode}")

        if cfg.dose_weight > 0.0:
            l = l + cfg.dose_weight * dose_pred.mean()
        return l

    history: list[dict] = []
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    t_start = perf_counter()

    ctx_mgr = mlflow.start_run(run_name=cfg.run_name) if mlflow_ok else _NullCtx()
    with ctx_mgr:
        if mlflow_ok:
            mlflow.log_params({k: str(v) for k, v in asdict(cfg).items()})
            mlflow.log_param("n_params", n_params)
            mlflow.log_param("n_train", n_train)

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            perm = torch.randperm(n_train)
            # Curriculum sharpening on sigmoid beta
            frac_ep = (epoch - 1) / max(1, cfg.epochs - 1)
            beta = 12.0 + 36.0 * frac_ep
            ep_loss = 0.0
            n_batches = 0

            for start in range(0, n_train, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                mb = train_masks[idx].to(device)
                # Random dihedral augmentation (flips & 90-deg rotations) — preserves non-bowtie symmetry!
                if sup_doses is None:
                    if rng.random() < 0.5:
                        mb = torch.flip(mb, dims=[-1])
                    if rng.random() < 0.5:
                        mb = torch.flip(mb, dims=[-2])
                    k_rot = int(rng.integers(0, 4))
                    if k_rot > 0:
                        mb = torch.rot90(mb, k=k_rot, dims=[-2, -1])

                if cfg.mode in ("universal_nom", "universal_rob"):
                    # Mix nominal SEM PMMA/Si (25%) + random process conditions (75%)
                    if rng.random() < 0.25:
                        sim_cur = sim_nom
                    else:
                        sim_cur = TorchTwinLitho(sample_random_process(rng), dtype=torch.float32, device=device)
                else:
                    sim_cur = sim_nom

                optimizer.zero_grad(set_to_none=True)
                if isinstance(model, UnrolledILT):
                    pred, traj = model(mb, sim_cur, return_trajectory=True)
                else:
                    pred = model(mb, sim_cur)
                    traj = None

                if cfg.mode == "supervised":
                    assert sup_doses is not None
                    db = sup_doses[idx].to(device)
                    loss = F.smooth_l1_loss(pred, db, beta=0.2) + 0.25 * F.mse_loss(pred, db)
                elif cfg.mode == "hybrid_sup_phys":
                    assert sup_doses is not None
                    db = sup_doses[idx].to(device)
                    loss_phys = _compute_physics_loss(pred, mb, sim_cur, beta)
                    loss_sup = F.smooth_l1_loss(pred, db, beta=0.2)
                    loss = loss_phys + cfg.sup_weight * loss_sup
                else:
                    loss = _compute_physics_loss(pred, mb, sim_cur, beta)
                    # Deep supervision for unrolled intermediate iterates
                    if traj is not None and len(traj) > 2:
                        aux = sum(_compute_physics_loss(d_k, mb, sim_cur, min(beta, 22.0)) for d_k in traj[1:-1]) / (
                            len(traj) - 2
                        )
                        loss = 0.85 * loss + 0.15 * aux

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            avg_loss = ep_loss / max(1, n_batches)

            if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
                val_m = evaluate_on_validation(model, val_indist, val_unseen, sim_nom, val_shift_sims)
                # Model selection criterion strictly on validation split
                if cfg.mode in ("robust_bal", "robust_strong", "universal_rob"):
                    sel_score = 0.45 * val_m["val_nom_iou"] + 0.55 * val_m["val_shift_mean_iou"]
                else:
                    sel_score = 0.70 * val_m["val_nom_iou"] + 0.30 * val_m["val_unseen_iou"]

                row = {"epoch": epoch, "train_loss": avg_loss, "beta": beta, "sel_score": sel_score, **val_m}
                history.append(row)
                if mlflow_ok:
                    mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

                if sel_score > best_score:
                    best_score = sel_score
                    best_metrics = dict(row)
                    torch.save(
                        {
                            "config": asdict(cfg),
                            "state_dict": model.state_dict(),
                            "best_metrics": best_metrics,
                            "n_params": n_params,
                        },
                        out_dir / "best.pt",
                    )

                if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
                    print(
                        f"  ep {epoch:3d}/{cfg.epochs} | loss={avg_loss:.4f} | "
                        f"val_nom={val_m['val_nom_iou']:.4f} | val_uns={val_m['val_unseen_iou']:.4f} | "
                        f"val_gb={val_m['val_gb_iou']:.4f} | val_1px={val_m['val_1px_gb_iou']:.4f} | "
                        f"val_2pxA={val_m['val_2px_gb_a_iou']:.4f} | dose={val_m['val_mean_dose']:.3f}",
                        flush=True,
                    )

        train_sec = perf_counter() - t_start
        summary = {
            "config": asdict(cfg),
            "n_params": n_params,
            "train_seconds": train_sec,
            "best_metrics": best_metrics,
            "history": history,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        if mlflow_ok:
            mlflow.log_metric("train_seconds", train_sec)
            mlflow.log_metrics({f"best_{k}": v for k, v in best_metrics.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(out_dir / "train_summary.json"))

    print(
        f"[{cfg.run_name}] DONE in {train_sec:.1f}s | best val_nom={best_metrics.get('val_nom_iou', 0):.4f} "
        f"val_uns={best_metrics.get('val_unseen_iou', 0):.4f} val_shift_mean={best_metrics.get('val_shift_mean_iou', 0):.4f}",
        flush=True,
    )
    return summary


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
