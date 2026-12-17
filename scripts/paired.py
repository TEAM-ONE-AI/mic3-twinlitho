"""Identical 18 masks and 16 perturbations for all four planners, scored upstream."""
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import twinlitho as tl

from eval_comprehensive import LABELS, _eval_pwo_fresh_one, load_checkpoint, predict_neural_batch
from mic3.torch_sim import ProcessParams, TorchTwinLitho


def main() -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    p = replace(tl.PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
    cases = [(f, s) for f in ("lines", "dots", "rings") for s in range(10000, 10006)]
    ts = np.stack([tl.geometry(*key) for key in cases])
    sim = TorchTwinLitho(ProcessParams.from_original(p), device=device, dtype=torch.float32)
    rng = np.random.default_rng(9999)
    shifts = [replace(p, gain=rng.uniform(.84, 1.16), core=rng.uniform(.9, 1.42),
                      halo=rng.uniform(11, 15.5), fraction=rng.uniform(.14, .22),
                      dx=int(p.dx + rng.integers(-2, 3)), dy=int(p.dy + rng.integers(-2, 3)))
              for _ in range(16)]
    records = []
    for key in ("unrolled6_phys", "unet_robust_max", "unrolled6_universal_rob", "pwo"):
        if key == "pwo":
            doses = [_eval_pwo_fresh_one(t) for t in ts]
        else:
            model, _, _ = load_checkpoint(Path("checkpoints") / key / "best.pt", device)
            doses = predict_neural_batch(model, ts, sim, device, batch_size=4)
        scores = []
        for j, proc in enumerate(shifts):
            twin = tl.TwinLitho(proc)
            for (family, seed), t, d in zip(cases, ts, doses, strict=True):
                assert np.isfinite(d).all() and d.min() >= 0 and d.max() <= 4
                iou = tl.metrics(twin.forward(d) >= 1, t, p.pitch)["IoU"]
                scores.append(iou)
                records.append(dict(method=LABELS.get(key, "PWO-Anchored (Balanced)"),
                                    family=family, seed=seed, shift=j, IoU=iou))
        print(key, np.mean(scores), flush=True)
    with Path("results/paired.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
