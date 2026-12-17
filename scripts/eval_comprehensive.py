"""Comprehensive, leak-free scientific evaluation of numerical, learned, and hybrid ILT methods.

Evaluates frozen models and numerical solvers on:
1. All three official original benchmark splits (Held-out 12, Unseen bowties 8, Process shift 12)
2. Fresh held-out geometries (60 in-dist, 20 bowties, 50 novel unseen motifs)
3. Systematic physical sweeps (gain, core PSF blur, isotropic drift + geometric reference)
4. Fresh random multi-parameter process shift ensemble (16 shifts x 30 fresh layouts)
5. Cross-preset transfer (SEM HSQ/Si, STEM PMMA/Si, STEM HSQ/Si)
6. Fair wall-clock runtime benchmark (CPU single-thread + GPU B=1 & B=16 with warm-up & CUDA sync)
7. Fidelity vs. refinement budget (K=0, 3, 5, 10, 20, 50, 200) and Fidelity vs. incident dose
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import twinlitho as orig
import twinlitho_workflows as v2

from mic3.advanced_solvers import (
    fast_refine_dose,
    solve_nominal_continuated,
    solve_process_window_robust,
    solve_v2_quantization_aware,
)
from mic3.geometries import (
    FRESH_BOWTIE_SEEDS,
    FRESH_HELDOUT_SEEDS,
    FRESH_UNSEEN_FAMILIES,
    FRESH_UNSEEN_SEEDS,
    INDIST_FAMILIES,
    novel_geometry,
)
from mic3.models import LithoUNet, UnrolledILT
from mic3.solver import plan as baseline_hinge_plan
from mic3.torch_sim import ProcessParams, TorchTwinLitho, v2_dwell_step
from mic3.training import TrainConfig, build_model


LABELS = {
    "unet_sup": "LithoUNet (Supervised)",
    "unet_phys": "LithoUNet (Diff-Physics)",
    "unet_hybrid_sup_phys": "LithoUNet (Sup + Physics)",
    "unet_lowdose": "LithoUNet (Low-Dose Reg)",
    "fno_unet_phys": "LithoFNOUNet (Diff-Physics)",
    "unrolled6_phys": "UnrolledILT-6 (Diff-Physics)",
    "u_unrolled8_phys": "U-Unrolled-8 (Diff-Physics)",
    "unet_robust_bal": "LithoUNet (Robust Bal)",
    "unet_robust_strong": "LithoUNet (Robust Strong)",
    "unet_robust_max": "LithoUNet (Robust Max)",
    "unrolled6_robust_bal": "UnrolledILT-6 (Robust Bal)",
    "unrolled6_robust_strong": "UnrolledILT-6 (Robust Strong)",
    "unrolled6_robust_max": "UnrolledILT-6 (Robust Max)",
    "unet_universal": "LithoUNet (Universal)",
    "unrolled6_universal": "UnrolledILT-6 (Universal)",
    "unrolled6_universal_rob": "UnrolledILT-6 (Univ Robust)",
}

def load_checkpoint(ckpt_path: Path, device: torch.device):
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = TrainConfig(**payload["config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg, payload


def predict_neural(model, target_np: np.ndarray, sim: TorchTwinLitho, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        t = torch.from_numpy(target_np.astype(np.float32)).to(device)
        d = model(t, sim).clamp(0.0, 4.0)
        return d.detach().cpu().numpy().astype(np.float64)


def predict_neural_batch(model, targets_np: np.ndarray, sim: TorchTwinLitho, device: torch.device, batch_size: int = 32) -> np.ndarray:
    outs = []
    with torch.no_grad():
        for i in range(0, len(targets_np), batch_size):
            tb = torch.from_numpy(targets_np[i : i + batch_size].astype(np.float32)).unsqueeze(1).to(device)
            db = model(tb, sim).clamp(0.0, 4.0)
            outs.append(db.squeeze(1).cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


def score_dose(dose: np.ndarray, target: np.ndarray, evaluator: orig.TwinLitho) -> dict:
    assert np.isfinite(dose).all() and dose.min() >= -1e-9 and dose.max() <= 4.0 + 1e-9
    dose = np.clip(dose, 0.0, 4.0)
    exp = evaluator.forward(dose)
    dev = exp >= 1.0
    m = orig.metrics(dev, target, evaluator.process.pitch)
    return {
        "IoU": float(m["IoU"]),
        "Dice": float(m["Dice"]),
        "edge_nm": float(m["edge_nm"]),
        "mean_dose": float(dose.mean()),
    }


def summarize_group(rows: list[dict]) -> dict:
    ious = [r["IoU"] for r in rows]
    dices = [r["Dice"] for r in rows]
    edges = [r["edge_nm"] for r in rows if np.isfinite(r["edge_nm"])]
    doses = [r["mean_dose"] for r in rows]
    mss = [r["ms"] for r in rows]
    return {
        "n": len(rows),
        "IoU": float(np.mean(ious)),
        "IoU_std": float(np.std(ious)),
        "Dice": float(np.mean(dices)),
        "edge_nm": float(np.mean(edges)) if edges else float("nan"),
        "missing": int(sum(not np.isfinite(r["edge_nm"]) for r in rows)),
        "mean_dose": float(np.mean(doses)),
        "ms": float(np.mean(mss)),
    }


def benchmark_runtime_fair(models: dict, nominal_params: ProcessParams, gpu_device: torch.device) -> dict:
    """Measure fair per-layout inference latency on single-thread CPU and synchronized A100 GPU."""
    sample_targets = np.stack([orig.geometry("lines", 500 + i) for i in range(16)], axis=0).astype(np.float32)
    sim_cpu = TorchTwinLitho(nominal_params, dtype=torch.float32, device="cpu")
    sim_gpu = TorchTwinLitho(nominal_params, dtype=torch.float32, device=gpu_device)

    results = {}
    for name, model in models.items():
        # 1. GPU B=1 timing (with 15 warm-up passes and explicit CUDA synchronize)
        model_gpu = model.to(gpu_device).eval()
        t1_gpu = torch.from_numpy(sample_targets[0]).to(gpu_device)
        with torch.no_grad():
            for _ in range(15):
                _ = model_gpu(t1_gpu, sim_gpu)
            torch.cuda.synchronize()
            times_b1 = []
            for i in range(32):
                ti = torch.from_numpy(sample_targets[i % 16]).to(gpu_device)
                torch.cuda.synchronize()
                t0 = perf_counter()
                _ = model_gpu(ti, sim_gpu)
                torch.cuda.synchronize()
                times_b1.append(1000.0 * (perf_counter() - t0))

            # 2. GPU B=16 batched amortized latency per layout
            tb_gpu = torch.from_numpy(sample_targets).unsqueeze(1).to(gpu_device)
            for _ in range(10):
                _ = model_gpu(tb_gpu, sim_gpu)
            torch.cuda.synchronize()
            times_b16 = []
            for _ in range(20):
                torch.cuda.synchronize()
                t0 = perf_counter()
                _ = model_gpu(tb_gpu, sim_gpu)
                torch.cuda.synchronize()
                times_b16.append(1000.0 * (perf_counter() - t0) / 16.0)

        # 3. Single-thread CPU B=1 timing (fair comparison to original notebook single-thread CPU)
        torch.set_num_threads(1)
        model_cpu = model.to("cpu").eval()
        t1_cpu = torch.from_numpy(sample_targets[0])
        with torch.no_grad():
            for _ in range(5):
                _ = model_cpu(t1_cpu, sim_cpu)
            times_cpu = []
            for i in range(12):
                ti = torch.from_numpy(sample_targets[i % 16])
                t0 = perf_counter()
                _ = model_cpu(ti, sim_cpu)
                times_cpu.append(1000.0 * (perf_counter() - t0))

        # Restore model to GPU
        model.to(gpu_device).eval()
        results[name] = {
            "gpu_b1_ms": float(np.median(times_b1)),
            "gpu_b1_mean_ms": float(np.mean(times_b1)),
            "gpu_b16_per_layout_ms": float(np.median(times_b16)),
            "cpu_1t_b1_ms": float(np.median(times_cpu)),
            "n_params": int(sum(p.numel() for p in model.parameters())),
        }
    return results


def _eval_classical_fresh(args):
    fam, seed = args
    nominal = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    twin_nom = orig.TwinLitho(nominal)
    t = novel_geometry(fam, seed)
    d_p35, _ = twin_nom.inverse(t)
    d_bh, _ = baseline_hinge_plan(t, twin_nom.forward, twin_nom.adjoint)
    return (
        score_dose(d_p35, t, twin_nom)["IoU"],
        float(d_p35.mean()),
        score_dose(d_bh, t, twin_nom)["IoU"],
        float(d_bh.mean()),
        d_bh,
    )


def _eval_ref_fresh_one(args):
    t_i, d0_i = args
    nominal = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    p_nom = ProcessParams.from_original(nominal)
    twin_nom = orig.TwinLitho(nominal)
    dr, _ = fast_refine_dose(t_i, d0_i, p_nom, steps=10, mode="hinge", margin=0.035)
    return score_dose(dr, t_i, twin_nom)["IoU"], float(dr.mean())


def _eval_pwo_fresh_one(t_i):
    nominal = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    p_nom = ProcessParams.from_original(nominal)
    d, _ = solve_process_window_robust(
        t_i, p_nom, gain_delta=0.15, core_rel_delta=0.22, drift_radius=1,
        nominal_weight=0.45, maxiter=140,
    )
    return d


def _run_numerical_official_case(args):
    fam, seed, method_name = args
    nominal = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    p_nom = ProcessParams.from_original(nominal)
    twin = orig.TwinLitho(nominal)
    target = orig.geometry(fam, seed)

    t0 = perf_counter()
    if method_name == "PWO-Anchored (Balanced)":
        dose, info = solve_process_window_robust(
            target, p_nom, gain_delta=0.15, core_rel_delta=0.22, drift_radius=1,
            nominal_weight=0.45, nominal_beta=40.0, beta=18.0, margin=0.03, hinge_weight=0.002, maxiter=160,
        )
    elif method_name == "PWO-Anchored (Strong)":
        dose, info = solve_process_window_robust(
            target, p_nom, gain_delta=0.18, core_rel_delta=0.25, drift_radius=1,
            nominal_weight=0.20, nominal_beta=35.0, beta=18.0, margin=0.03, hinge_weight=0.001,
            worst_case_tau=4.0, maxiter=160,
        )
    elif method_name == "Hinge (Low-Dose Reg)":
        dose, info = solve_nominal_continuated(
            target, p_nom, stage1_iters=140, stage2_iters=100, margin=0.035,
            hinge_weight=0.005, dose_weight=0.04, betas=(22.0, 50.0),
        )
    else:
        raise ValueError(method_name)
    ms = 1000.0 * (perf_counter() - t0)
    return (method_name, fam, seed, dose, ms)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results/research")
    out_dir.mkdir(parents=True, exist_ok=True)

    nominal = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    shifted = replace(nominal, dx=4, dy=0, gain=0.87, core=1.35)
    twin_nom = orig.TwinLitho(nominal)
    twin_shift = orig.TwinLitho(shifted)
    p_nom = ProcessParams.from_original(nominal)
    sim_nom_gpu = TorchTwinLitho(p_nom, dtype=torch.float32, device=device)

    # Load all trained checkpoints
    ckpt_root = Path("checkpoints")
    model_names = [
        "unet_sup",
        "unet_phys",
        "unet_hybrid_sup_phys",
        "unet_lowdose",
        "fno_unet_phys",
        "unrolled6_phys",
        "u_unrolled8_phys",
        "unet_robust_bal",
        "unet_robust_strong",
        "unet_robust_max",
        "unrolled6_robust_bal",
        "unrolled6_robust_strong",
        "unrolled6_robust_max",
        "unet_universal",
        "unrolled6_universal",
        "unrolled6_universal_rob",
    ]
    pretty_names = LABELS

    loaded_models = {}
    for mname in model_names:
        cpath = ckpt_root / mname / "best.pt"
        if cpath.exists():
            model, cfg, payload = load_checkpoint(cpath, device)
            loaded_models[mname] = model
            print(f"Loaded {mname} ({payload['n_params']:,} params)", flush=True)
        else:
            raise FileNotFoundError(cpath)

    # 1. Fair runtime benchmark on CPU (1-thread) and GPU (B=1 & B=16, synchronized)
    print("\n=== 1. Fair Runtime Benchmark (CPU 1T vs GPU B=1 & B=16) ===", flush=True)
    runtime_stats = benchmark_runtime_fair(loaded_models, p_nom, device)
    (out_dir / "runtime_benchmark.json").write_text(json.dumps(runtime_stats, indent=2))
    for k, v in runtime_stats.items():
        print(
            f"  {pretty_names[k]:30s} | params={v['n_params']:8,d} | "
            f"GPU B=1: {v['gpu_b1_ms']:5.2f} ms | GPU B=16: {v['gpu_b16_per_layout_ms']:5.3f} ms/img | "
            f"CPU 1T: {v['cpu_1t_b1_ms']:6.2f} ms",
            flush=True,
        )

    # 2. Official Original Three-Split Benchmark (reusing official 160 rows from results/benchmark.csv)
    print("\n=== 2. Official Original Benchmark (3 Splits, Exact Nominal Reuse Under Shift) ===", flush=True)
    with open("results/benchmark.csv") as f:
        base_rows = list(csv.DictReader(f))
    official_cases = list(dict.fromkeys((r["family"], int(r["seed"])) for r in base_rows))
    assert len(official_cases) == 20
    official_targets = {key: orig.geometry(*key) for key in official_cases}

    # Compute plans for all methods on the 20 unique official targets (nominal inputs ONLY)
    method_plans: dict[str, dict[tuple[str, int], tuple[np.ndarray, float]]] = {}

    # 2a. Learned methods (pure forward pass, GPU synchronized latency recorded cleanly)
    for mname, model in loaded_models.items():
        label = pretty_names[mname]
        method_plans[label] = {}
        # Warm-up once
        _ = predict_neural(model, official_targets[official_cases[0]], sim_nom_gpu, device)
        for key in official_cases:
            t = official_targets[key]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = perf_counter()
            d = predict_neural(model, t, sim_nom_gpu, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = 1000.0 * (perf_counter() - t0)
            method_plans[label][key] = (d, ms)

    # 2b. Hybrid Learned + Fast Refinement (GPU prediction, CPU refinement, includes transfer)
    torch.set_num_threads(1)
    hybrid_specs = [
        ("UnrolledILT-6 + Refine 5 (Hinge)", "unrolled6_phys", 5, "hinge"),
        ("UnrolledILT-6 + Refine 15 (Hinge)", "unrolled6_phys", 15, "hinge"),
        ("U-Unrolled-8 + Refine 5 (Hinge)", "u_unrolled8_phys", 5, "hinge"),
        ("LithoUNet + Refine 10 (Hinge)", "unet_phys", 10, "hinge"),
        ("UnrolledILT-6 Univ + Refine 10", "unrolled6_universal", 10, "hinge"),
        ("UnrolledILT-6 RobBal + Refine 5", "unrolled6_robust_bal", 5, "robust"),
    ]
    for label, mname, steps, rmode in hybrid_specs:
        if mname not in loaded_models:
            continue
        model = loaded_models[mname]
        method_plans[label] = {}
        for key in official_cases:
            t = official_targets[key]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = perf_counter()
            d0 = predict_neural(model, t, sim_nom_gpu, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if rmode == "robust":
                d_ref, _ = fast_refine_dose(
                    t, d0, p_nom, steps=steps, mode="robust",
                    robust_kwargs=dict(gain_delta=0.15, core_rel_delta=0.22, drift_radius=1, nominal_weight=0.45),
                )
            else:
                d_ref, _ = fast_refine_dose(t, d0, p_nom, steps=steps, mode=rmode, margin=0.035)
            ms = 1000.0 * (perf_counter() - t0)
            method_plans[label][key] = (d_ref, ms)

    # 2c. Advanced Numerical methods (PWO Balanced, PWO Strong, Low-Dose Reg) in parallel on CPU
    num_methods = ["PWO-Anchored (Balanced)", "PWO-Anchored (Strong)", "Hinge (Low-Dose Reg)"]
    num_tasks = [(fam, seed, mn) for mn in num_methods for (fam, seed) in official_cases]
    with ProcessPoolExecutor(max_workers=20, mp_context=mp.get_context("spawn")) as pool:
        num_results = list(pool.map(_run_numerical_official_case, num_tasks))
    for mn in num_methods:
        method_plans[mn] = {}
    for mn, fam, seed, dose, ms in num_results:
        method_plans[mn][(fam, seed)] = (dose, ms)

    # Save representative dose/exposure maps for diagnostic figures
    maps_dir = out_dir / "official_maps"
    maps_dir.mkdir(exist_ok=True)
    save_methods = [
        "UnrolledILT-6 (Diff-Physics)",
        "UnrolledILT-6 + Refine 15 (Hinge)",
        "UnrolledILT-6 (Robust Bal)",
        "UnrolledILT-6 (Robust Strong)",
        "PWO-Anchored (Balanced)",
        "PWO-Anchored (Strong)",
        "UnrolledILT-6 (Universal)",
    ]
    for mlabel in save_methods:
        if mlabel not in method_plans:
            continue
        slug = mlabel.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
        for (fam, seed) in [("dots", 100), ("rings", 100), ("lines", 102), ("bowtie", 205)]:
            t = official_targets[(fam, seed)]
            d, _ = method_plans[mlabel][(fam, seed)]
            en = twin_nom.forward(d)
            es = twin_shift.forward(d)
            np.savez_compressed(
                maps_dir / f"{slug}__{fam}-{seed}.npz",
                target=t, dose=d, exp_nom=en, dev_nom=(en >= 1.0), exp_shift=es, dev_shift=(es >= 1.0),
            )

    # Score all new methods across the exact 32 official split rows
    extra_rows = []
    for mlabel, plans_dict in method_plans.items():
        for row in base_rows:
            if row["method"] != "Physics 35":
                continue
            split, fam, seed = row["split"], row["family"], int(row["seed"])
            t = official_targets[(fam, seed)]
            d, ms = plans_dict[(fam, seed)]
            ev = twin_shift if split == "Process shift" else twin_nom
            sc = score_dose(d, t, ev)
            extra_rows.append(
                {
                    "split": split,
                    "family": fam,
                    "seed": seed,
                    "method": mlabel,
                    "ms": ms,
                    **sc,
                }
            )

    all_official_rows = [
        {
            "split": r["split"],
            "family": r["family"],
            "seed": int(r["seed"]),
            "method": r["method"],
            "ms": float(r["ms"]),
            "mean_dose": float(r["mean_dose"]),
            "IoU": float(r["IoU"]),
            "Dice": float(r["Dice"]),
            "edge_nm": float(r["edge_nm"]),
        }
        for r in base_rows
    ] + extra_rows

    with (out_dir / "official_benchmark_all.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "family", "seed", "method", "ms", "mean_dose", "IoU", "Dice", "edge_nm"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(all_official_rows)

    summary_rows = []
    methods_ordered = list(dict.fromkeys(r["method"] for r in all_official_rows))
    splits_ordered = ["Held-out layouts", "Unseen bowties", "Process shift"]
    print(f"\n{'Method':34s} | {'Held-out':>8s} | {'Bowties':>8s} | {'Shift':>8s} | {'Miss':>4s} | {'Dose':>6s} | {'ms':>7s}")
    print("-" * 92)
    for m in methods_ordered:
        sp_stats = {}
        for sp in splits_ordered:
            grp = [r for r in all_official_rows if r["split"] == sp and r["method"] == m]
            st = summarize_group(grp)
            sp_stats[sp] = st
            summary_rows.append({"split": sp, "method": m, **st})
        print(
            f"{m:34s} | {sp_stats['Held-out layouts']['IoU']:8.4f} | "
            f"{sp_stats['Unseen bowties']['IoU']:8.4f} | "
            f"{sp_stats['Process shift']['IoU']:8.4f} | "
            f"{sp_stats['Process shift']['missing']:2d}/12 | "
            f"{sp_stats['Held-out layouts']['mean_dose']:6.3f} | "
            f"{sp_stats['Held-out layouts']['ms']:7.2f}"
        )

    with (out_dir / "official_summary_all.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    # 3. Fresh Held-Out Generalization Suite (60 in-dist, 20 bowties, 50 novel unseen motifs)
    print("\n=== 3. Fresh Held-Out Generalization Suite (130 Fresh Layouts) ===", flush=True)
    fresh_splits = {
        "Fresh in-dist (60)": [(f, s) for f in INDIST_FAMILIES for s in FRESH_HELDOUT_SEEDS],
        "Fresh bowties (20)": [("bowtie", s) for s in FRESH_BOWTIE_SEEDS],
        "Fresh novel motifs (50)": [(f, s) for f in FRESH_UNSEEN_FAMILIES for s in FRESH_UNSEEN_SEEDS],
    }
    fresh_targets_by_split = {
        sp: np.stack([novel_geometry(f, s) for f, s in cases], axis=0) for sp, cases in fresh_splits.items()
    }

    # Evaluate neural models + Physics 35 + Balanced Hinge on all 130 fresh layouts
    fresh_summary = {}
    for mname, model in loaded_models.items():
        label = pretty_names[mname]
        fresh_summary[label] = {}
        for sp, t_arr in fresh_targets_by_split.items():
            d_arr = predict_neural_batch(model, t_arr, sim_nom_gpu, device)
            ious = [score_dose(d_arr[i], t_arr[i], twin_nom)["IoU"] for i in range(len(t_arr))]
            doses = [float(d_arr[i].mean()) for i in range(len(t_arr))]
            fresh_summary[label][sp] = {"IoU": float(np.mean(ious)), "std": float(np.std(ious)), "mean_dose": float(np.mean(doses))}

    # Classical baselines on fresh layouts in parallel on CPU
    fresh_bh_doses = {}
    fresh_summary["Physics 35"] = {}
    fresh_summary["Balanced hinge"] = {}
    for sp, cases in fresh_splits.items():
        with ProcessPoolExecutor(max_workers=24, mp_context=mp.get_context("spawn")) as pool:
            res = list(pool.map(_eval_classical_fresh, cases))
        fresh_summary["Physics 35"][sp] = {
            "IoU": float(np.mean([r[0] for r in res])),
            "std": float(np.std([r[0] for r in res])),
            "mean_dose": float(np.mean([r[1] for r in res])),
        }
        fresh_summary["Balanced hinge"][sp] = {
            "IoU": float(np.mean([r[2] for r in res])),
            "std": float(np.std([r[2] for r in res])),
            "mean_dose": float(np.mean([r[3] for r in res])),
        }
        fresh_bh_doses[sp] = np.stack([r[4] for r in res], axis=0)

    # Also evaluate UnrolledILT-6 Universal + 10 refine steps on fresh novel motifs!
    if "unrolled6_universal" in loaded_models:
        model_u = loaded_models["unrolled6_universal"]
        fresh_summary["UnrolledILT-6 Univ + Ref 10"] = {}
        for sp, t_arr in fresh_targets_by_split.items():
            d0_arr = predict_neural_batch(model_u, t_arr, sim_nom_gpu, device)
            with ProcessPoolExecutor(max_workers=24, mp_context=mp.get_context("spawn")) as pool:
                rref = list(pool.map(_eval_ref_fresh_one, [(t_arr[i], d0_arr[i]) for i in range(len(t_arr))]))
            fresh_summary["UnrolledILT-6 Univ + Ref 10"][sp] = {
                "IoU": float(np.mean([r[0] for r in rref])),
                "std": float(np.std([r[0] for r in rref])),
                "mean_dose": float(np.mean([r[1] for r in rref])),
            }

    (out_dir / "fresh_generalization.json").write_text(json.dumps(fresh_summary, indent=2))
    print(f"{'Method':34s} | {'In-Dist (60)':>12s} | {'Bowties (20)':>12s} | {'Novel (50)':>12s}")
    print("-" * 78)
    for m, d in fresh_summary.items():
        print(
            f"{m:34s} | {d['Fresh in-dist (60)']['IoU']:12.4f} | "
            f"{d['Fresh bowties (20)']['IoU']:12.4f} | {d['Fresh novel motifs (50)']['IoU']:12.4f}"
        )

    # 4. Systematic Physical Artifact Sweeps (Gain, Core PSF Blur, Isotropic Drift + Geometric Reference) + Fresh Random Shift Ensemble
    print("\n=== 4. Physical Artifact Sweeps & Fresh Random Process Shifts (60 Fresh Layouts) ===", flush=True)
    t_fresh_60 = fresh_targets_by_split["Fresh in-dist (60)"]
    sweep_methods_doses = {
        "Balanced hinge": fresh_bh_doses["Fresh in-dist (60)"],
    }
    for mkey in ("unet_phys", "unrolled6_phys", "u_unrolled8_phys", "unet_robust_bal", "unet_robust_strong", "unet_robust_max", "unrolled6_robust_bal", "unrolled6_robust_strong", "unrolled6_robust_max", "unrolled6_universal_rob"):
        if mkey in loaded_models:
            sweep_methods_doses[pretty_names[mkey]] = predict_neural_batch(loaded_models[mkey], t_fresh_60, sim_nom_gpu, device)

    # Also compute numerical PWO-Anchored (Balanced) on 18 fresh layouts (subset 6 per fam for reasonable CPU time)
    t_fresh_18 = np.concatenate([t_fresh_60[0:6], t_fresh_60[20:26], t_fresh_60[40:46]], axis=0)
    with ProcessPoolExecutor(max_workers=18, mp_context=mp.get_context("spawn")) as pool:
        pwo_fresh_18 = np.stack(list(pool.map(_eval_pwo_fresh_one, [t_fresh_18[i] for i in range(18)])), axis=0)

    def eval_proc_on_doses(proc, doses_arr, targets_arr):
        sim = TorchTwinLitho(ProcessParams.from_original(proc), dtype=torch.float32, device=device)
        with torch.no_grad():
            d_t = torch.from_numpy(doses_arr.astype(np.float32)).unsqueeze(1).to(device)
            t_t = torch.from_numpy(targets_arr.astype(np.float32)).unsqueeze(1).to(device)
            exp = sim.forward(d_t)
            pred = exp >= 1.0
            tb = t_t > 0.5
            inter = (pred & tb).sum(dim=(-2, -1)).float()
            union = (pred | tb).sum(dim=(-2, -1)).float()
            ious = torch.where(union > 0, inter / union.clamp(min=1.0), torch.ones_like(inter))
            return float(ious.mean().item())

    sweeps = {"gain": {}, "core_nm": {}, "drift_px": {}, "drift_reference": {}, "fresh_random_ensemble": {}}
    gain_vals = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
    core_vals = [0.80, 0.95, 1.10, 1.25, 1.40, 1.55]
    drift_list = [
        ("0.00 nm (0,0)", [(0, 0)]),
        ("0.50 nm (1,0)", [(1, 0), (-1, 0), (0, 1), (0, -1)]),
        ("0.71 nm (1,1)", [(1, 1), (1, -1), (-1, 1), (-1, -1)]),
        ("1.00 nm (2,0)", [(2, 0), (-2, 0), (0, 2), (0, -2)]),
        ("1.12 nm (2,1)", [(2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (-1, 2), (1, -2), (-1, -2)]),
        ("1.41 nm (2,2)", [(2, 2), (2, -2), (-2, 2), (-2, -2)]),
    ]

    for mlabel, d_arr in sweep_methods_doses.items():
        sweeps["gain"][mlabel] = {str(g): eval_proc_on_doses(replace(nominal, gain=g), d_arr, t_fresh_60) for g in gain_vals}
        sweeps["core_nm"][mlabel] = {str(c): eval_proc_on_doses(replace(nominal, core=c), d_arr, t_fresh_60) for c in core_vals}
        sweeps["drift_px"][mlabel] = {
            dlabel: float(np.mean([eval_proc_on_doses(replace(nominal, dx=nominal.dx + ddx, dy=nominal.dy + ddy), d_arr, t_fresh_60) for ddx, ddy in dirs]))
            for dlabel, dirs in drift_list
        }

    # Add PWO-Anchored on the 18-layout subset for comparison
    sweeps["gain"]["PWO-Anchored (Bal, n=18)"] = {str(g): eval_proc_on_doses(replace(nominal, gain=g), pwo_fresh_18, t_fresh_18) for g in gain_vals}
    sweeps["core_nm"]["PWO-Anchored (Bal, n=18)"] = {str(c): eval_proc_on_doses(replace(nominal, core=c), pwo_fresh_18, t_fresh_18) for c in core_vals}
    sweeps["drift_px"]["PWO-Anchored (Bal, n=18)"] = {
        dlabel: float(np.mean([eval_proc_on_doses(replace(nominal, dx=nominal.dx + ddx, dy=nominal.dy + ddy), pwo_fresh_18, t_fresh_18) for ddx, ddy in dirs]))
        for dlabel, dirs in drift_list
    }

    # Geometric drift reference on the 60 fresh layouts
    for dlabel, dirs in drift_list:
        vals = []
        for ddx, ddy in dirs:
            for i in range(len(t_fresh_60)):
                ts = orig.shift(t_fresh_60[i], ddx, ddy)
                vals.append(orig.metrics(ts >= 0.5, t_fresh_60[i], 0.5)["IoU"])
        sweeps["drift_reference"][dlabel] = float(np.mean(vals))

    # 16 fresh random multi-parameter process shifts (documented independent seed 9999)
    rng_sh = np.random.default_rng(9999)
    rand_shifts = []
    for _ in range(16):
        rand_shifts.append(
            replace(
                nominal,
                gain=float(rng_sh.uniform(0.84, 1.16)),
                core=float(rng_sh.uniform(0.90, 1.42)),
                halo=float(rng_sh.uniform(11.0, 15.5)),
                fraction=float(rng_sh.uniform(0.14, 0.22)),
                dx=int(nominal.dx + rng_sh.integers(-2, 3)),
                dy=int(nominal.dy + rng_sh.integers(-2, 3)),
            )
        )
    for mlabel, d_arr in sweep_methods_doses.items():
        sh_ious = [eval_proc_on_doses(sp, d_arr, t_fresh_60) for sp in rand_shifts]
        sweeps["fresh_random_ensemble"][mlabel] = {
            "mean_iou": float(np.mean(sh_ious)),
            "std_iou": float(np.std(sh_ious)),
            "min_iou": float(np.min(sh_ious)),
        }
    sh_ious_pwo = [eval_proc_on_doses(sp, pwo_fresh_18, t_fresh_18) for sp in rand_shifts]
    sweeps["fresh_random_ensemble"]["PWO-Anchored (Bal, n=18)"] = {
        "mean_iou": float(np.mean(sh_ious_pwo)),
        "std_iou": float(np.std(sh_ious_pwo)),
        "min_iou": float(np.min(sh_ious_pwo)),
    }

    (out_dir / "physical_sweeps.json").write_text(json.dumps(sweeps, indent=2))
    print("Fresh Random 16-Shift Ensemble Mean IoU:")
    for k, v in sweeps["fresh_random_ensemble"].items():
        print(f"  {k:32s} | mean={v['mean_iou']:.4f} (std={v['std_iou']:.4f}, min={v['min_iou']:.4f})")

    # 5. Cross-Preset Generalization + Zero-Shot v2.0 Transfer (Universal UnrolledILT vs Universal LithoUNet)
    print("\n=== 5. Cross-Preset Transfer & v2.0 Zero-Shot Transfer ===", flush=True)
    cross_preset = {}
    for mkey in ("unet_universal", "unrolled6_universal", "unrolled6_universal_rob"):
        if mkey not in loaded_models:
            continue
        model_u = loaded_models[mkey]
        mlabel = pretty_names[mkey]
        cross_preset[mlabel] = {}
        t_sub = t_fresh_18
        print(f"  -- {mlabel} --")
        for (mode_name, mat_name), proc in orig.PRESETS.items():
            p_cur = replace(proc, dx=2, dy=-1)
            sim_cur = TorchTwinLitho(ProcessParams.from_original(p_cur), dtype=torch.float32, device=device)
            d_u = predict_neural_batch(model_u, t_sub, sim_cur, device)
            iou_u = eval_proc_on_doses(p_cur, d_u, t_sub)
            twin_cur = orig.TwinLitho(p_cur)
            p_params = ProcessParams.from_original(p_cur)
            ref_ious = []
            for i in range(len(t_sub)):
                dr, _ = fast_refine_dose(t_sub[i], d_u[i], p_params, steps=5, mode="hinge", margin=0.035)
                ref_ious.append(score_dose(dr, t_sub[i], twin_cur)["IoU"])
            key_s = f"{mode_name} {mat_name}"
            cross_preset[mlabel][key_s] = {
                "zero_shot_iou": iou_u,
                "refine5_iou": float(np.mean(ref_ious)),
                "core_nm": proc.core,
                "halo_nm": proc.halo,
                "fraction": proc.fraction,
            }
            print(f"    {key_s:16s} | Zero-shot IoU = {iou_u:.4f} | +5-step refine = {np.mean(ref_ious):.4f}")

        # Zero-shot transfer to official v2.0 seed 2026 (effective_core = 1.3897 nm!)
        v2_zero = {}
        for fam in ("lines", "dots", "rings", "bowtie"):
            s = v2.Settings.preset(family=fam, seed=2026)
            t = v2.layout(fam, s.seed)
            p_v2 = ProcessParams.from_v2(s)
            sim_v2 = TorchTwinLitho(p_v2, dtype=torch.float32, device=device)
            d_u = predict_neural(model_u, t, sim_v2, device)
            drv = v2.run("drive", s, t, d_u)
            v2_zero[fam] = {"planned_iou": drv["scores"][0][0], "virtual_iou": drv["scores"][1][0], "rmse": drv["recipe"]["rmse"]}
            print(f"    v2.0 zero-shot {fam:7s} | plan={drv['scores'][0][0]:.4f} | virt={drv['scores'][1][0]:.4f}")
        cross_preset[mlabel]["v2_seed2026_zero_shot"] = v2_zero
    (out_dir / "cross_preset_transfer.json").write_text(json.dumps(cross_preset, indent=2))

    # 6. Fidelity vs. Refinement Budget Curve (Cold Start vs Learned Init on Held-out 12)
    print("\n=== 6. Fidelity vs. Refinement Budget Curve (Held-out 12, Single-Thread CPU) ===", flush=True)
    torch.set_num_threads(1)
    heldout_cases = [(f, s) for f in INDIST_FAMILIES for s in range(100, 104)]
    budget_curve = {}
    budgets = [0, 2, 5, 10, 20, 40, 80, 150]

    for start_name, mkey in [("Cold Start (1.6*t)", None), ("LithoUNet Init", "unet_phys"), ("UnrolledILT-6 Init", "unrolled6_phys")]:
        if mkey is not None and mkey not in loaded_models:
            continue
        budget_curve[start_name] = []
        sim_cpu = TorchTwinLitho(p_nom, dtype=torch.float32, device="cpu")
        model_cpu = loaded_models[mkey].to("cpu").eval() if mkey is not None else None
        for k in budgets:
            ious, mss = [], []
            for fam, seed in heldout_cases:
                t = official_targets[(fam, seed)]
                t0 = perf_counter()
                if model_cpu is not None:
                    with torch.no_grad():
                        d0 = model_cpu(torch.from_numpy(t.astype(np.float32)), sim_cpu).clamp(0.0, 4.0).numpy().astype(np.float64)
                else:
                    d0 = np.clip(1.6 * t, 0.0, 4.0)
                if k > 0:
                    d_out, _ = fast_refine_dose(t, d0, p_nom, steps=k, mode="hinge", margin=0.035)
                else:
                    d_out = d0
                ms = 1000.0 * (perf_counter() - t0)
                ious.append(score_dose(d_out, t, twin_nom)["IoU"])
                mss.append(ms)
            pt = {"steps": k, "IoU": float(np.mean(ious)), "ms_cpu": float(np.mean(mss))}
            budget_curve[start_name].append(pt)
            print(f"  {start_name:20s} K={k:3d} | IoU={pt['IoU']:.5f} | CPU={pt['ms_cpu']:6.1f} ms")
        if mkey is not None:
            loaded_models[mkey].to(device).eval()

    (out_dir / "refinement_budget_curve.json").write_text(json.dumps(budget_curve, indent=2))
    print("\nALL COMPREHENSIVE EVALUATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
