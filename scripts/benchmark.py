"""Score fixed nominal plans on the original splits, including exact reuse under shift."""
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import numpy as np
from twinlitho import PRESETS, TwinLitho, geometry, metrics
from mic3.solver import plan

out = Path("results")
nominal = replace(PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
twin = TwinLitho(nominal)
with open("runs/official/results/benchmark.csv") as f:
    rows = list(csv.DictReader(f))

# Use the notebook's case list. Never provide the evaluator or its scores to the planner.
plans = {}
for row in rows:
    key = row["family"], int(row["seed"])
    if key in plans:
        continue
    target = geometry(*key)
    start = perf_counter()
    dose, status = plan(target, twin.forward, twin.adjoint)
    ms = 1000 * (perf_counter() - start)
    plans[key] = (target, dose, ms)
    print(*key, status, flush=True)
assert len(plans) == 20

shift = TwinLitho(replace(nominal, dx=4, dy=0, gain=0.87, core=1.35))
extra = []
maps = out / "original"
maps.mkdir(exist_ok=True)
for row in rows:
    if row["method"] != "Physics 35":
        continue
    split, family, seed = row["split"], row["family"], int(row["seed"])
    target, dose, ms = plans[family, seed]
    evaluator = shift if split == "Process shift" else twin
    exposure = evaluator.forward(dose)
    developed = exposure >= 1
    extra.append(dict(split=split, family=family, seed=seed, method="Balanced hinge",
                      ms=ms, mean_dose=dose.mean(), **metrics(developed, target, nominal.pitch)))
    suffix = "shift" if evaluator is shift else "nominal"
    np.savez_compressed(maps / f"{family}-{seed}-{suffix}.npz", target=target, dose=dose,
                        exposure=exposure, developed=developed, error=developed - target)
assert len(extra) == 32
with (out / "benchmark.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows + extra)

summary = []
for split, method in dict.fromkeys((r["split"], r["method"]) for r in rows + extra):
    group = [r for r in rows + extra if (r["split"], r["method"]) == (split, method)]
    avg = {k: float(np.nanmean([float(r[k]) for r in group]))
           for k in ("IoU", "Dice", "edge_nm", "mean_dose", "ms")}
    missing = sum(not np.isfinite(float(r["edge_nm"])) for r in group)
    summary.append(dict(split=split, method=method, n=len(group), **avg, missing=missing))
with (out / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
