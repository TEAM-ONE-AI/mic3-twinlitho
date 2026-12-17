"""Fresh stress test. No public target or public shift is used."""
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import twinlitho as tl

from mic3.exposure_bound import upper_exposure, impossible_pixels
from mic3.solver import plan


def main() -> None:
    nominal = tl.Process(dx=2, dy=-1)
    model = tl.TwinLitho(nominal)
    rows = []
    for family in ("lines", "dots", "rings"):
        for seed in range(52000, 52020):
            t = tl.geometry(family, seed)
            fg = t > 0
            d, _ = plan(t, model.forward, model.adjoint)
            scale = min(1., .999999 / model.forward(d)[~fg].max())
            d *= scale
            e = model.forward(d)
            assert e[~fg].max() < 1 and d.min() >= 0 and d.max() <= nominal.cap
            for name, changes in [
                ("drift", dict(dx=0, dy=0)),
                ("blur_gain", dict(core=1.32, gain=.86)),
                ("combined", dict(dx=0, dy=0, core=1.32, gain=.86)),
            ]:
                b = replace(nominal, **changes)
                u = upper_exposure(t, nominal, b)
                measured = tl.TwinLitho(b).forward(d)
                assert np.all(measured <= u)
                # IoU <= recall. Any target pixel with upper exposure < 1 is missed.
                miss = impossible_pixels(t, nominal, b, u)
                assert np.all(measured[miss] < 1)
                upper = float((fg & ~miss).sum() / fg.sum())
                actual = tl.metrics(measured >= 1, t, b.pitch)["IoU"]
                assert actual <= upper
                rows.append(dict(family=family, seed=seed, stress=name, foreground=int(fg.sum()),
                                 unavoidable_misses=int(miss.sum()), iou_upper=upper,
                                 max_target_upper=float(u[fg].max()), dose_scale=scale,
                                 nominal_iou=tl.metrics(e >= 1, t, nominal.pitch)["IoU"],
                                 shifted_iou=actual))
    with Path("results/conditional_bound.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for stress in ("drift", "blur_gain", "combined"):
        for family in ("lines", "dots", "rings"):
            group = [r for r in rows if r["stress"] == stress and r["family"] == family]
            print(stress, family, [round(float(np.mean([r[k] for r in group])), 5)
                                   for k in ("nominal_iou", "shifted_iou", "iou_upper")],
                  "zero", [r["seed"] for r in group if r["iou_upper"] == 0])


if __name__ == "__main__":
    main()
