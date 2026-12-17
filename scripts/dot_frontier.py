"""Conditional upper bounds and feasible witnesses under identical budgets."""
from dataclasses import replace
from pathlib import Path
import csv
import numpy as np
import twinlitho as tl

from mic3.budget import counts
from mic3.local_bound import local_limits, combine
from mic3.dot_rescue import localized
from mic3.solver import plan


def main() -> None:
    p = tl.Process(dx=2, dy=-1)
    a = tl.TwinLitho(p)
    b = replace(p, core=1.32, gain=.86)
    rows = []
    for seed in [52003,53005,53007,53010,53018]:
        t = tl.geometry("dots", seed)
        n = int(t.sum())
        budgets = list(range(21)) + [25,30,40,50,60,80,100,120,160,200]
        hinge = plan(t, a.forward, a.adjoint)[0]
        doses = localized(t,p,hinge,budgets)
        for stress, s in (("blur_gain", b), ("combined", replace(b,dx=0,dy=0))):
            upper = combine(local_limits(t,p,s,12,tighten=True),12)
            model = tl.TwinLitho(s)
            for k,d in zip(budgets,doses,strict=True):
                ntp, nfp = counts(a.forward(d), t)
                tp, fp = counts(model.forward(d), t)
                assert np.isfinite(d).all() and d.min() >= 0 and d.max() <= p.cap
                assert nfp <= k and ntp == n
                bound = upper[k] if k <= 12 else n
                assert tp <= bound
                rows.append(dict(seed=seed, stress=stress, foreground=n, budget=k, nominal_fp=nfp,
                                 nominal_iou=ntp/(n+nfp), shifted_tp=tp, shifted_fp=fp, shifted_iou=tp/(n+fp),
                                 tp_upper=bound if k<=12 else "", iou_upper=bound/n if k<=12 else ""))
        print(seed, flush=True)
    with Path("results/dot_frontier.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
