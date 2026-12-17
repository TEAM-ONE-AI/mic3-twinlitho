"""Paired v2.0 evaluation under unchanged default instrument and process settings."""
import csv
from pathlib import Path
import numpy as np
import twinlitho_workflows as w
from mic3.solver import plan

OUT = Path("results/v2")

def adjoint(model):
    s = model.s
    return lambda v: model.blur(w.shift(v, -s.dx, -s.dy, s.gain))


def evaluate(family):
    s = w.Settings.preset(family=family, seed=2026)
    model = w.Model(s)
    t = w.layout(family, s.seed)
    base = w.run("inverse", s)
    dose, diagnostics = plan(t, model.forward, adjoint(model))
    folder = OUT / family
    folder.mkdir(parents=True, exist_ok=True)
    inverse = w.run("forward", s, t, dose)
    inverse.update(workflow="inverse", score_names=["Uniform", "Balanced hinge"],
                   scores=[base["scores"][0], inverse["scores"][0]])
    w.save_json(folder / "inverse.json", inverse)
    loaded = w.load_result(folder / "inverse.json")
    assert s == loaded[0] and np.array_equal(t, loaded[1]) and np.array_equal(dose, loaded[2])
    forward = w.run("forward", *loaded)
    assert forward["developed"] == inverse["developed"]
    drive = w.run("drive", *loaded)
    recipe = drive["recipe"]
    for name, result in (("forward", forward), ("drive", drive), ("virtual_recipe", recipe)):
        w.save_json(folder / f"{name}.json", result)
    return dict(family=family, seed=s.seed, baseline=base["scores"][1][0],
                planned=drive["scores"][0][0], delivered=drive["scores"][1][0],
                **{k: recipe[k] for k in ("rmse", "estimated_us", "skipped", "clipped")},
                **diagnostics)


if __name__ == "__main__":
    rows = [evaluate(f) for f in ("lines", "dots", "rings", "bowtie")]
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for k in ("baseline", "planned", "delivered"):
        print(k, np.mean([r[k] for r in rows]))
