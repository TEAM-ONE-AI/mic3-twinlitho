"""Paired changes from a zero-FP budget with crossed seed/process resampling."""
from pathlib import Path
import csv
import numpy as np


def main() -> None:
    with Path("results/budget_sweep.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if 53000 <= int(r["seed"]) < 53020]
    table = {(r["method"],float(r["fp_ratio"]),int(r["seed"]),r["family"]):r for r in rows}
    assert len(table) == len(rows) == 600
    for r in rows:
        if r["method"] == "mixture":
            assert int(r["nominal_fp"]) <= int(r["budget"])
    groups = sorted({key[:2] for key in table})
    rng = np.random.default_rng(90707)
    ii = rng.integers(20, size=(10000, 20, 1))
    jj = rng.integers(16, size=(10000, 1, 16))
    summary = []
    for family in ("all", "lines", "dots", "rings"):
        families = ("lines","dots","rings") if family == "all" else (family,)
        def get(group: tuple, columns: list[str]) -> np.ndarray:
            # Shared geometry seeds stay together across all three families.
            return np.array([[[float(table[(*group, seed, fam)][c]) for c in columns]
                               for fam in families] for seed in range(53000,53020)]).mean(axis=1)
        proc = [f"random_{i}" for i in range(16)]
        base = get(("mixture", 0.), proc)
        cols = ["nominal", "blur_gain", "combined", "drift", "random_mean", "nominal_fp", "nominal_fn"]
        for group in groups:
            avg = dict(zip(cols, get(group, cols).mean(axis=0)))
            diff = (get(group,proc) - base)*100
            lo, hi = np.quantile(diff[ii,jj].mean(axis=(1,2)), [.025,.975])
            summary.append(dict(family=family, method=group[0], fp_ratio=group[1], **avg,
                                random_delta_pp=diff.mean(), low95_pp=lo, high95_pp=hi))
    with Path("results/budget_summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
