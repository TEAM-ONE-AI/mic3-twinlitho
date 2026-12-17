"""Generate and independently score localized LP witnesses on sparse cases."""
import csv
from dataclasses import replace
from pathlib import Path
import numpy as np
import twinlitho as tl
from mic3.budget import counts
from mic3.dot_rescue import focal_plans
from mic3.solver import plan


def main() -> None:
    p = tl.Process(dx=2, dy=-1)
    a = tl.TwinLitho(p)
    b = replace(p, core=1.32, gain=.86)
    budgets = list(range(21))
    rows = []
    with Path("results/dot_frontier.csv").open() as f:
        bounds = {(int(r["seed"]), r["stress"], int(r["budget"])): int(r["tp_upper"])
                  for r in csv.DictReader(f) if r["tp_upper"]}
    for seed in sorted({key[0] for key in bounds}):
        t = tl.geometry("dots", seed)
        n = int(t.sum())
        hinge = plan(t, a.forward, a.adjoint)[0]
        doses = focal_plans(t,p,hinge,budgets)
        for stress, s in (("blur_gain", b), ("combined", replace(b,dx=0,dy=0))):
            model = tl.TwinLitho(s)
            for k,d in zip(budgets,doses,strict=True):
                ntp, nfp = counts(a.forward(d), t)
                tp, fp = counts(model.forward(d), t)
                assert np.isfinite(d).all() and d.min() >= 0 and d.max() <= p.cap
                assert nfp <= k and ntp == n
                assert tp <= bounds.get((seed,stress,int(nfp)), n)
                rows.append(dict(seed=seed,stress=stress,budget=k,nominal_fp=nfp,nominal_iou=ntp/(n+nfp),
                                 shifted_tp=tp,shifted_fp=fp,shifted_iou=tp/(n+fp)))
    with Path("results/focal_sweep.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
