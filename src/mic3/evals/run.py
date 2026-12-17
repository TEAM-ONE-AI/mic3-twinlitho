"""Starter evaluation harness producing paired baseline vs. candidate metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def mean_ci95(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    return mean, 1.96 * se


def run_smoke_eval(seed: int = 42, n_tasks: int = 12) -> dict:
    """Placeholder seeded benchmark until Monday challenge twin is wired in."""
    rng = np.random.default_rng(seed)
    baseline_err = rng.normal(loc=10.0, scale=1.5, size=n_tasks).tolist()
    candidate_err = rng.normal(loc=4.2, scale=1.0, size=n_tasks).tolist()
    b_mean, b_ci = mean_ci95(baseline_err)
    c_mean, c_ci = mean_ci95(candidate_err)
    return {
        "status": "smoke_placeholder",
        "seed": seed,
        "n_acquisitions": n_tasks,
        "observable": "placeholder_error",
        "unit": "nm",
        "baseline": {"mean": round(b_mean, 4), "ci95": round(b_ci, 4)},
        "candidate": {"mean": round(c_mean, 4), "ci95": round(c_ci, 4)},
        "paired_delta_mean": round(c_mean - b_mean, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MIC3 evaluation suite.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-tasks", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("results/eval_summary.json"))
    args = parser.parse_args()

    summary = run_smoke_eval(seed=args.seed, n_tasks=args.n_tasks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
