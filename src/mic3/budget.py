"""Plan before scoring, allowing a controlled number of nominal background errors."""
from dataclasses import replace
import numpy as np
import twinlitho as tl


def counts(exposure: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TP and FP over the two spatial axes."""
    mask = exposure >= 1
    tp = np.count_nonzero(mask & (target > 0), axis=(-2, -1))
    return tp, np.count_nonzero(mask, axis=(-2, -1)) - tp


def calibration_processes(p: tl.Process) -> list[tl.Process]:
    """Fixed planning prior, independent of all realized evaluation conditions."""
    return [replace(p, core=p.core * blur, gain=p.gain * gain, dx=p.dx + dx, dy=p.dy + dy)
            for blur, gain in ((1.2, .85), (.8, 1.15), (1., 1.), (1.2, 1.15), (.8, .85))
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]


def budget_plans(t: np.ndarray, p: tl.Process, hinge: np.ndarray, robust: np.ndarray,
                 budgets: list[int]) -> list[tuple[np.ndarray, float, str]]:
    """Select bounded dose mixtures under nominal FP budgets and a fixed TP floor.

    Compare hinge, robust neural and a uniform dose boost. Score convex
    mixtures via linearity, with no simulator information from the evaluation.
    """
    model = tl.TwinLitho(p)
    en = model.forward(hinge)
    scale = min(1., .999999 / en[t == 0].max())
    base = hinge * scale
    min_tp = int(counts(model.forward(base), t)[0])
    anchors = [base, robust, np.full_like(t, p.cap)]
    if not all(np.isfinite(d).all() and d.min() >= 0 and d.max() <= p.cap for d in anchors):
        raise ValueError("Invalid dose anchor")
    # Denser samples near the original plan, plus every nominal FP transition
    # needed to reach an individual budget on each monotone boost segment.
    ref = np.stack([model.forward(d) for d in anchors])
    weights = []
    for i, j, maximum in ((0, 1, 1.), (0, 2, .20), (1, 2, .20)):
        alphas = list(maximum * np.linspace(0, 1, 41)**2)
        if j == 2:
            mask = (t == 0) & (ref[i] < 1) & (ref[j] > 1)
            crossings = np.sort((1 - ref[i][mask]) / (ref[j][mask] - ref[i][mask]))
            nfp = int(counts(ref[i], t)[1])
            for k in budgets:
                if 0 <= k - nfp < len(crossings):
                    alphas.append(max(0., min(maximum, crossings[k - nfp] - 1e-9)))
        for alpha in alphas:
            w = np.zeros(3)
            w[i], w[j] = 1-alpha, alpha
            weights.append(w)
    w = np.unique(weights, axis=0)
    def mix(maps: np.ndarray) -> np.ndarray:
        return (w @ maps.reshape(3, -1)).reshape(-1, *t.shape)
    tp, fp = counts(mix(ref), t)
    score = np.zeros(len(w))
    prior = calibration_processes(p)
    for condition in prior:
        m = tl.TwinLitho(condition)
        a, b = counts(mix(np.stack([m.forward(d) for d in anchors])), t)
        score += a / (t.sum() + b)
    score /= len(prior)
    chosen = []
    for k in budgets:
        valid = np.flatnonzero((tp >= min_tp) & (fp <= k))
        for idx in valid[np.argsort(-score[valid], kind="stable")]:
            dose = np.clip(np.tensordot(w[idx], anchors, axes=1), 0, p.cap)
            ntp, nfp = counts(model.forward(dose), t)
            if ntp >= min_tp and nfp <= k:
                chosen.append((dose, float(score[idx]), ",".join(map(str, w[idx]))))
                break
        else:
            raise RuntimeError("Zero-FP anchor must be feasible")
    return chosen
