"""Run upstream notebook cells in order, preserving outputs outside the checkout."""
import csv
import json
import os
from pathlib import Path
import numpy as np

repo = Path("data/vendor/TwinLitho").resolve()
out = Path("runs/official")
out.mkdir(parents=True, exist_ok=True)
os.chdir(out)
scope = {}
for cell in json.loads((repo / "TwinLitho_Challenge.ipynb").read_text())["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)

assert scope["V2_SOURCE"] == (repo / "twinlitho_workflows.py").read_text()
assert scope["RESIST_CSV"] == (repo / "twinlitho_resists/parameters.csv").read_text()
def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))

actual = rows("results/benchmark.csv")
expected = rows(repo / "reference-results/benchmark.csv")
assert len(actual) == len(expected) == 128
for a, b in zip(actual, expected):
    for k in ("split", "family", "seed", "method"):
        assert a[k] == b[k]
    for k in ("IoU", "Dice", "edge_nm", "mean_dose"):
        np.testing.assert_allclose(float(a[k]), float(b[k]), atol=1e-8, equal_nan=True)
print("All 128 non-timing rows agree with the official CSV.")
