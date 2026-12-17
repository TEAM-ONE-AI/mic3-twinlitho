"""Generate high-quality numerical L-BFGS-B solutions on independent training seeds (1000..1399).

Strictly uses non-bowtie families (lines, dots, rings) and nominal SEM PMMA/Si (dx=2, dy=-1)
for the amortized optimization ablation. Saved to gitignored data/ directory.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np
import twinlitho as orig

from mic3.data import resolve_data_dir
from mic3.geometries import INDIST_FAMILIES
from mic3.solver import plan


def _solve_one(args):
    fam, seed = args
    nominal = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    twin = orig.TwinLitho(nominal)
    target = orig.geometry(fam, seed)
    dose, _ = plan(target, twin.forward, twin.adjoint, margin=0.035)
    iou = orig.metrics(twin.forward(dose) >= 1.0, target, nominal.pitch)["IoU"]
    return target.astype(np.float32), dose.astype(np.float32), iou


def main():
    t0 = perf_counter()
    seeds = list(range(1000, 1400))  # 400 per family x 3 = 1200 layouts (strictly disjoint from eval)
    cases = [(fam, s) for fam in INDIST_FAMILIES for s in seeds]
    with ProcessPoolExecutor(max_workers=32) as pool:
        res = list(pool.map(_solve_one, cases))
    targets = np.stack([r[0] for r in res], axis=0)
    doses = np.stack([r[1] for r in res], axis=0)
    ious = np.array([r[2] for r in res], dtype=np.float64)

    out_path = resolve_data_dir() / "supervised_train_1200.npz"
    np.savez_compressed(out_path, targets=targets, doses=doses, ious=ious, seeds=np.array(seeds))
    print(
        f"Saved {len(cases)} numerical solutions to {out_path} in {perf_counter() - t0:.1f}s "
        f"| mean nominal IoU = {ious.mean():.5f} (min={ious.min():.4f})"
    )


if __name__ == "__main__":
    main()
