"""Virtual v2 feedback experiment. The planner receives only a measured exposure map."""
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
import twinlitho_workflows as w

from mic3.solver import plan

CASES = tuple((family, 41001 + i) for i, family in enumerate(("lines", "dots", "rings", "bowtie") * 2))
MARGINS = {"wide": 0.035, "medium": 0.015, "narrow": 0.005}


def estimate(s: w.Settings, delivered: np.ndarray, measured: np.ndarray) -> w.Settings:
    """Register integer drift, then fit core width and least-squares gain."""
    def fit(core: float, dx: int, dy: int) -> tuple[float, float]:
        model = w.Model(replace(s, core=core, dx=dx, dy=dy, gain=1.0))
        pred = model.forward(delivered)
        gain = float(np.clip(np.sum(pred * measured) / max(np.sum(pred**2), 1e-12), .7, 1.3))
        return float(np.mean((gain * pred - measured)**2)), gain

    _, x, y = min((fit(s.core, x, y)[0], x, y)
                  for x in range(s.dx - 3, s.dx + 4) for y in range(s.dy - 3, s.dy + 4))
    res = minimize_scalar(lambda c: fit(c, x, y)[0], bounds=(.75, 1.55), method="bounded")
    return replace(s, dx=x, dy=y, core=float(res.x), gain=fit(res.x, x, y)[1])


def predict(s: w.Settings, target: np.ndarray, action: str) -> np.ndarray:
    if action == "qao":
        from mic3.torch_sim import ProcessParams
        from mic3.advanced_solvers import solve_v2_quantization_aware
        return solve_v2_quantization_aware(target, ProcessParams.from_v2(s), polish_passes=12)[0]
    m = w.Model(s)
    def adjoint(v: np.ndarray) -> np.ndarray:
        return m.blur(w.shift(v, -s.dx, -s.dy, s.gain))
    return plan(target, m.forward, adjoint, MARGINS[action])[0]


def trial(index: int, action: str, fitted: dict | None = None) -> dict[str, Any]:
    """Score only after planning. Each action writes a fresh virtual specimen."""
    family, seed = CASES[index]
    s = w.Settings.preset(family=family, seed=seed)
    t = w.layout(family, seed)
    if fitted is None and action != "wide":
        raise ValueError("First trial must be nominal wide")
    d = predict(replace(s, **(fitted or {})), t, action)
    rec = w.recipe(d, s)
    delivered = np.asarray(rec["delivered_dose"])
    rng = np.random.default_rng(81471 + index)
    plant = replace(s, dx=s.dx + int(rng.integers(-2, 3)), dy=s.dy + int(rng.integers(-2, 3)),
                    gain=float(rng.uniform(.85, 1.15)), core=float(rng.uniform(.95, 1.40)))
    exposure = w.Model(plant).forward(delivered)
    mask = w.develop(exposure)
    row = dict(family=family, seed=seed, action=action, iou=w.score(mask, t, delivered)[0],
               missed=int((mask < t).sum()), excess=int((mask > t).sum()),
               write_us=round(rec["estimated_us"], 2))
    if fitted is None:
        measured = exposure + rng.normal(0, .01, t.shape)
        fit = estimate(s, delivered, measured)
        row["fit"] = {k: getattr(fit, k) for k in ("dx", "dy", "gain", "core")}
    return row


def fixed_action(rows: list[dict]) -> str:
    """A strong deterministic alternative with the same observations and budget."""
    if len(rows) >= 3 or max(r["iou"] for r in rows) >= .999:
        return "accept"
    return "qao" if len(rows) == 1 else "narrow"
