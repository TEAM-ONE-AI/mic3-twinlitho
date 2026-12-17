"""Choose an operating point from the frozen sweep using only planning data."""
import csv
from pathlib import Path
import numpy as np


def select(choices: list[dict], floor: float) -> int:
    """Highest predicted planning-window IoU, breaking ties by nominal IoU."""
    valid = [i for i, row in enumerate(choices) if float(row["nominal"]) >= floor]
    if not valid:
        raise ValueError(f"No candidate reaches nominal IoU {floor}")
    return max(valid, key=lambda i: (float(choices[i]["prior_iou"]), float(choices[i]["nominal"])))


def main() -> None:
    with Path("results/budget_sweep.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "mixture" and 53000 <= int(r["seed"]) < 53020]
    cases = sorted({(int(r["seed"]), r["family"]) for r in rows})
    assert len(cases) == 60
    rng = np.random.default_rng(90707)
    ii = rng.integers(20, size=(10000, 20, 1))
    jj = rng.integers(16, size=(10000, 1, 16))
    selected, summary = [], []
    for floor in (.98, .95, .90, .85, .80):
        sample = []
        delta = []
        for seed, family in cases:
            group = [r for r in rows if int(r["seed"]) == seed and r["family"] == family]
            assert len(group) == 8
            inputs = [{k: r[k] for k in ("nominal","prior_iou")} for r in group]
            r = group[select(inputs, floor)]
            zero = next(x for x in group if int(x["budget"]) == 0)
            sample.append(r)
            selected.append(dict(floor=floor, seed=seed, family=family,
                                 fp_ratio=r["fp_ratio"], nominal=r["nominal"], prior_iou=r["prior_iou"]))
            delta.append([100*(float(r[f"random_{i}"])-float(zero[f"random_{i}"])) for i in range(16)])
        by_seed = np.array(delta).reshape(20,3,16).mean(axis=1)
        lo, hi = np.quantile(by_seed[ii,jj].mean(axis=(1,2)), [.025,.975])
        means = {k:np.mean([float(r[k]) for r in sample])
                 for k in ("nominal","combined","blur_gain","drift","random_mean")}
        summary.append(dict(floor=floor, min_nominal=min(float(r["nominal"]) for r in sample),
                            **means, random_delta_pp=by_seed.mean(), low95_pp=lo, high95_pp=hi))
    for name, records in (("floor_choices", selected), ("floor_summary", summary)):
        with Path(f"results/{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
