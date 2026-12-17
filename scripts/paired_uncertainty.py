"""Crossed bootstrap over geometry seeds and process shifts, with families fixed."""
import csv
import json
from pathlib import Path

import numpy as np


def main() -> None:
    with Path("results/paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    families = ("lines", "dots", "rings")
    table = {(r["method"], int(r["seed"]), int(r["shift"]), r["family"]): float(r["IoU"]) for r in rows}
    assert len(table) == len(rows) == 4 * 6 * 16 * 3

    def matrix(method: str) -> np.ndarray:
        # Keep the three correlated layouts sharing a procedural seed together.
        return np.array([[[table[method, seed, j, family] for family in families]
                          for j in range(16)] for seed in range(10000, 10006)]).mean(axis=-1)

    base = "PWO-Anchored (Balanced)"
    rng = np.random.default_rng(81421)
    seeds = rng.integers(6, size=(20000, 6, 1))
    shifts = rng.integers(16, size=(20000, 1, 16))
    result = {}
    for method in sorted({r["method"] for r in rows} - {base}):
        delta = 100 * (matrix(method) - matrix(base))
        boot = delta[seeds, shifts].mean(axis=(1, 2))
        result[method] = dict(reference=base, mean_delta_pp=float(delta.mean()),
                              bootstrap_95_pp=np.quantile(boot, [.025, .975]).tolist(),
                              positive_shifts=int(np.sum(delta.mean(axis=0) > 0)))
    text = json.dumps(result, indent=2)
    print(text)
    Path("results/paired_uncertainty.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
