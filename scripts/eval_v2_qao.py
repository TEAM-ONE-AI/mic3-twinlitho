"""Evaluate Margin-Adaptive Convex Hinge + Exact Discrete QAO on official v2.0 (seed 2026) and fresh v2.0 seeds (3001..3010).

Preserves existing results/v2/ (commit de7e902) untouched and writes QAO exports to results/v2_qao/.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import twinlitho_workflows as w

from mic3.advanced_solvers import solve_v2_quantization_aware
from mic3.geometries import FRESH_V2_SEEDS
from mic3.solver import plan as baseline_plan
from mic3.torch_sim import ProcessParams, v2_dwell_step


def _v2_adjoint(model):
    s = model.s
    return lambda v: model.blur(w.shift(v, -s.dx, -s.dy, s.gain))


def run_official_v2_qao(out_root: Path = Path("results/v2_qao"), prune_zero_impact: bool = False):
    rows = []
    for family in ("lines", "dots", "rings", "bowtie"):
        s = w.Settings.preset(family=family, seed=2026)
        model = w.Model(s)
        t = w.layout(family, s.seed)
        base = w.run("inverse", s)
        p = ProcessParams.from_v2(s)
        step, lo, hi = v2_dwell_step(threshold_uC_cm2=s.threshold_uC_cm2)

        t0 = perf_counter()
        dose, diag = solve_v2_quantization_aware(
            t,
            p,
            dose_step=step,
            lo_tick=lo,
            hi_tick=hi,
            margin_schedule=(0.035, 0.015, 0.005),
            maxiter_per_stage=450,
            polish_passes=12,
            prune_zero_impact=prune_zero_impact,
        )
        ms = 1000.0 * (perf_counter() - t0)

        folder = out_root / family
        folder.mkdir(parents=True, exist_ok=True)
        inverse = w.run("forward", s, t, dose)
        inverse.update(
            workflow="inverse",
            score_names=["Uniform", "Adaptive Hinge + Discrete QAO"],
            scores=[base["scores"][0], inverse["scores"][0]],
        )
        w.save_json(folder / "inverse.json", inverse)
        loaded = w.load_result(folder / "inverse.json")
        assert s == loaded[0] and np.array_equal(t, loaded[1]) and np.array_equal(dose, loaded[2])
        forward = w.run("forward", *loaded)
        assert forward["developed"] == inverse["developed"]
        drive = w.run("drive", *loaded)
        rec = drive["recipe"]
        for name, result in (("forward", forward), ("drive", drive), ("virtual_recipe", rec)):
            w.save_json(folder / f"{name}.json", result)
        w.save_csv(folder / "virtual_recipe.csv", rec)

        rows.append(
            {
                "family": family,
                "seed": s.seed,
                "orig_inverse_iou": base["scores"][1][0],
                "planned_iou": drive["scores"][0][0],
                "virtual_iou": drive["scores"][1][0],
                "planned_dice": drive["scores"][0][1],
                "virtual_dice": drive["scores"][1][1],
                "planned_edge_nm": drive["scores"][0][2],
                "virtual_edge_nm": drive["scores"][1][2],
                "mean_dose": float(dose.mean()),
                "rmse": rec["rmse"],
                "estimated_us": rec["estimated_us"],
                "skipped": rec["skipped"],
                "clipped": rec["clipped"],
                "n_commands": len(rec["commands"]),
                "ms": ms,
                **diag,
            }
        )

    with (out_root / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _eval_fresh_v2_one(args):
    family, seed = args
    s = w.Settings.preset(family=family, seed=seed)
    model = w.Model(s)
    t = w.layout(family, seed)
    p = ProcessParams.from_v2(s)
    step, lo, hi = v2_dwell_step(threshold_uC_cm2=s.threshold_uC_cm2)

    # 1. Original v2.0 baseline
    t0 = perf_counter()
    base = w.run("inverse", s)
    ms_orig = 1000.0 * (perf_counter() - t0)
    drv_orig = w.run("drive", s, t, np.asarray(base["planned_dose"]))

    # 2. Existing de7e902 Balanced Hinge (m=0.035, maxiter=200)
    t0 = perf_counter()
    d_bh, _ = baseline_plan(t, model.forward, _v2_adjoint(model))
    ms_bh = 1000.0 * (perf_counter() - t0)
    drv_bh = w.run("drive", s, t, d_bh)

    # 3. Adaptive Hinge + Discrete QAO (unpruned)
    t0 = perf_counter()
    d_qao, diag_qao = solve_v2_quantization_aware(
        t, p, dose_step=step, lo_tick=lo, hi_tick=hi, margin_schedule=(0.035, 0.015, 0.005),
        maxiter_per_stage=450, polish_passes=12, prune_zero_impact=False,
    )
    ms_qao = 1000.0 * (perf_counter() - t0)
    drv_qao = w.run("drive", s, t, d_qao)

    # 4. Adaptive Hinge + Discrete QAO (shot-pruned for faster write time)
    t0 = perf_counter()
    d_qao_p, diag_qao_p = solve_v2_quantization_aware(
        t, p, dose_step=step, lo_tick=lo, hi_tick=hi, margin_schedule=(0.035, 0.015, 0.005),
        maxiter_per_stage=450, polish_passes=12, prune_zero_impact=True,
    )
    ms_qao_p = 1000.0 * (perf_counter() - t0)
    drv_qao_p = w.run("drive", s, t, d_qao_p)

    def pack(method_name, drv, ms, dose_arr):
        rec = drv["recipe"]
        return {
            "family": family,
            "seed": seed,
            "method": method_name,
            "planned_iou": drv["scores"][0][0],
            "virtual_iou": drv["scores"][1][0],
            "virtual_dice": drv["scores"][1][1],
            "virtual_edge_nm": drv["scores"][1][2] if drv["scores"][1][2] is not None else float("nan"),
            "mean_dose": float(dose_arr.mean()),
            "rmse": rec["rmse"],
            "estimated_us": rec["estimated_us"],
            "skipped": rec["skipped"],
            "clipped": rec["clipped"],
            "n_commands": len(rec["commands"]),
            "ms": ms,
        }

    return [
        pack("Original v2.0", drv_orig, ms_orig, np.asarray(base["planned_dose"])),
        pack("Balanced hinge (de7e902)", drv_bh, ms_bh, d_bh),
        pack("Adaptive Hinge + Discrete QAO", drv_qao, ms_qao, d_qao),
        pack("Adaptive Hinge + QAO (Pruned)", drv_qao_p, ms_qao_p, d_qao_p),
    ]


def main():
    print("=== Official v2.0 Seed 2026: Adaptive Hinge + Discrete QAO ===", flush=True)
    rows_qao = run_official_v2_qao(Path("results/v2_qao"), prune_zero_impact=False)
    for r in rows_qao:
        print(
            f"  {r['family']:7s} | orig={r['orig_inverse_iou']:.4f} | plan={r['planned_iou']:.5f} "
            f"| virt={r['virtual_iou']:.5f} | rmse={r['rmse']:.2e} | skip={r['skipped']} "
            f"| us={r['estimated_us']:.1f} | dose={r['mean_dose']:.3f} | margin={r['selected_margin']} "
            f"| moves={r['accepted_moves']} | ms={r['ms']:.0f}"
        )
    print(
        f"  MEAN    | plan={np.mean([r['planned_iou'] for r in rows_qao]):.5f} "
        f"| virt={np.mean([r['virtual_iou'] for r in rows_qao]):.5f} "
        f"| rmse={np.mean([r['rmse'] for r in rows_qao]):.2e} "
        f"| us={np.mean([r['estimated_us'] for r in rows_qao]):.1f}"
    )

    print("\n=== Official v2.0 Seed 2026: Shot-Pruned QAO ===", flush=True)
    rows_pruned = run_official_v2_qao(Path("results/v2_qao_pruned"), prune_zero_impact=True)
    for r in rows_pruned:
        print(
            f"  {r['family']:7s} | plan={r['planned_iou']:.5f} | virt={r['virtual_iou']:.5f} "
            f"| rmse={r['rmse']:.2e} | us={r['estimated_us']:.1f} | pruned={r['pruned_shots']} | cmds={r['n_commands']}"
        )

    print("\n=== Fresh v2.0 Held-Out Evaluation (seeds 3001..3010, n=40) ===", flush=True)
    cases = [(f, sd) for f in ("lines", "dots", "rings", "bowtie") for sd in FRESH_V2_SEEDS]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        nested = list(pool.map(_eval_fresh_v2_one, cases))
    fresh_rows = [row for sub in nested for row in sub]

    out_fresh = Path("results/v2_qao/fresh_v2_benchmark.csv")
    with out_fresh.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fresh_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(fresh_rows)

    for mname in dict.fromkeys(r["method"] for r in fresh_rows):
        sub = [r for r in fresh_rows if r["method"] == mname]
        ring_sub = [r for r in sub if r["family"] == "rings"]
        print(
            f"  {mname:30s} | plan={np.mean([r['planned_iou'] for r in sub]):.4f} "
            f"| virt={np.mean([r['virtual_iou'] for r in sub]):.4f} "
            f"| rings_virt={np.mean([r['virtual_iou'] for r in ring_sub]):.4f} "
            f"| rmse={np.mean([r['rmse'] for r in sub]):.2e} "
            f"| us={np.mean([r['estimated_us'] for r in sub]):.1f} "
            f"| skip={np.mean([r['skipped'] for r in sub]):.1f}"
        )


if __name__ == "__main__":
    main()
