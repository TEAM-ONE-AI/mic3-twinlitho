"""Frozen open-loop sweep on 60 fresh layouts plus one pre-existing diagnostic."""
import csv
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import twinlitho as tl
from eval_comprehensive import load_checkpoint, predict_neural
from mic3.budget import counts, budget_plans
from mic3.solver import plan
from mic3.torch_sim import ProcessParams, TorchTwinLitho


def main() -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    net, _, _ = load_checkpoint(Path("checkpoints/unet_robust_max/best.pt"), device)
    p = tl.Process(dx=2, dy=-1)
    a = tl.TwinLitho(p)
    sim = TorchTwinLitho(ProcessParams.from_original(p), device=device, dtype=torch.float32)
    conditions = {"nominal": p, "blur_gain": replace(p, core=1.32, gain=.86),
                  "combined": replace(p, core=1.32, gain=.86, dx=0, dy=0),
                  "drift": replace(p, dx=0, dy=0)}
    rng = np.random.default_rng(90706)
    for i in range(16):
        conditions[f"random_{i}"] = replace(p, gain=rng.uniform(.84, 1.16), core=rng.uniform(.90, 1.42),
            fraction=rng.uniform(.14, .22), halo=rng.uniform(11, 15.5),
            dx=p.dx + int(rng.integers(-2,3)), dy=p.dy + int(rng.integers(-2,3)))
    cases = [("dots", 52003)] + [(f,s) for s in range(53000,53020) for f in ("lines","dots","rings")]
    rows = []
    for family, seed in cases:
        t = tl.geometry(family, seed)
        n = int(t.sum())
        hinge = plan(t, a.forward, a.adjoint)[0]
        robust = predict_neural(net, t, sim, device)
        fractions = [0., .01, .025, .05, .1, .2, .5, 1.]
        budgets = [int(n*f) for f in fractions]
        if seed == 52003:
            budgets = list(range(13)) + [15, 20, 30, 45, 60, 90, 120]
            fractions = [k/n for k in budgets]
        candidates = budget_plans(t, p, hinge, robust, budgets)
        choices = [("hinge", -1, -1, hinge, None, ""), ("robust", -1, -1, robust, None, "")]
        choices += [("mixture", f, k, d, score, w) for f,k,(d,score,w) in zip(fractions,budgets,candidates,strict=True)]
        for method, ratio, k, d, prior, weights in choices:
            row = dict(family=family,seed=seed,method=method,foreground=n,fp_ratio=ratio,budget=k,
                       prior_iou=prior,weights=weights,mean_dose=float(d.mean()))
            for name, proc in conditions.items():
                tp, fp = counts(tl.TwinLitho(proc).forward(d), t)
                row[name] = float(tp / (n + fp))
                if name == "nominal":
                    row.update(nominal_fp=int(fp), nominal_fn=int(n-tp))
                    assert k < 0 or fp <= k
            row["random_mean"] = float(np.mean([row[f"random_{i}"] for i in range(16)]))
            rows.append(row)
        print(family, seed, flush=True)
    with Path("results/budget_sweep.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
