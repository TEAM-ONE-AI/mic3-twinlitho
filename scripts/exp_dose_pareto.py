"""Measure the Fidelity vs. Mean Incident Dose Pareto frontier on fresh held-out layouts (and official held-out).

Uses dose-regularized convex balanced hinge + soft-IoU optimization across lambda_dose values,
showing how much incident electron dose can be saved while preserving high pattern fidelity.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
import twinlitho as orig

from mic3.advanced_solvers import _scipy_lbfgsb_torch, balanced_hinge_loss_torch, soft_iou_loss
from mic3.geometries import FRESH_HELDOUT_SEEDS, INDIST_FAMILIES
from mic3.torch_sim import ProcessParams, TorchTwinLitho


def _solve_dose_reg(args):
    fam, seed, lam_dose, margin = args
    nominal = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    shifted = replace(nominal, dx=4, dy=0, gain=0.87, core=1.35)
    p_nom = ProcessParams.from_original(nominal)
    sim = TorchTwinLitho(p_nom, dtype=torch.float64)
    twin_nom = orig.TwinLitho(nominal)
    twin_sh = orig.TwinLitho(shifted)
    t = orig.geometry(fam, seed)
    t_t = torch.tensor(t, dtype=torch.float64)
    d0 = np.clip(orig.shift(t, -nominal.dx, -nominal.dy) * 1.4, 0.0, 4.0)

    def loss_fn(d):
        e = sim.forward(d)
        return balanced_hinge_loss_torch(e, t_t, margin=margin) + lam_dose * d.mean()

    dose, _ = _scipy_lbfgsb_torch(loss_fn, d0, maxiter=200)
    m_nom = orig.metrics(twin_nom.forward(dose) >= 1.0, t, 0.5)
    m_sh = orig.metrics(twin_sh.forward(dose) >= 1.0, t, 0.5)
    return {
        "fam": fam,
        "seed": seed,
        "lam_dose": lam_dose,
        "margin": margin,
        "nom_iou": float(m_nom["IoU"]),
        "shift_iou": float(m_sh["IoU"]),
        "mean_dose": float(dose.mean()),
    }


def main():
    # Evaluate on 18 fresh held-out layouts (6 per family, seeds 10000..10005)
    cases = [(f, s) for f in INDIST_FAMILIES for s in FRESH_HELDOUT_SEEDS[:6]]
    lambdas = [0.0, 0.01, 0.05, 0.2, 0.6, 1.5, 4.0, 10.0, 25.0]
    tasks = [(f, s, lam, 0.035) for lam in lambdas for (f, s) in cases]

    with ProcessPoolExecutor(max_workers=24, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(_solve_dose_reg, tasks))

    curve = []
    print(f"{'lam_dose':>8s} | {'Mean Dose':>9s} | {'Fresh Nom IoU':>13s} | {'Shift IoU':>9s}")
    print("-" * 48)
    for lam in lambdas:
        sub = [r for r in rows if r["lam_dose"] == lam]
        pt = {
            "lam_dose": lam,
            "mean_dose": float(np.mean([r["mean_dose"] for r in sub])),
            "nom_iou": float(np.mean([r["nom_iou"] for r in sub])),
            "shift_iou": float(np.mean([r["shift_iou"] for r in sub])),
        }
        curve.append(pt)
        print(f"{lam:8.2f} | {pt['mean_dose']:9.4f} | {pt['nom_iou']:13.4f} | {pt['shift_iou']:9.4f}")

    out = Path("results/research")
    out.mkdir(parents=True, exist_ok=True)
    (out / "dose_pareto.json").write_text(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
