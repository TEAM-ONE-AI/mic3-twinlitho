"""Localized open-loop dose increments for sparse, separated features."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import label
import twinlitho as tl
from mic3.budget import counts


def localized(t: np.ndarray, p: tl.Process, hinge: np.ndarray, budgets: list[int]) -> list[np.ndarray]:
    """Grow a bank of monotone dose plans using a low-gain planning prior.

    Try each small aperture around each dot, choosing steps by added
    planning IoU per nominal false positive. Never decrease nominal recall.
    """
    a = tl.TwinLitho(p)
    base = hinge * min(1., .999999/a.forward(hinge)[t == 0].max())
    parts, n = label(t)
    if n > 40 or n == 0:
        raise ValueError("Designed for 1 to 40 sparse components")
    models = [a] + [tl.TwinLitho(replace(p, gain=g, core=c))
                    for g, c in ((.83, 1.36), (.87, 1.28), (.91, 1.36))]
    yy, xx = np.indices(t.shape)
    changes = []
    for idx in range(1, n+1):
        cy, cx = np.argwhere(parts == idx).mean(axis=0)
        dist = np.hypot(yy - cy + p.dy, xx - cx + p.dx)
        changes.append((p.cap - base) * (dist <= 3.5))
    # Dilated apertures must not overlap. Assign overlaps to the first dot.
    changes = np.stack(changes)
    changes *= np.cumsum(changes > 0, axis=0) == 1
    maps = np.array([[m.forward(d) for d in changes] for m in models])
    current = np.stack([m.forward(base) for m in models])
    active = np.any(maps > 0, axis=1)
    # Only pixels able to cross threshold affect counts. Include the
    # already-exposed pixels in the constant term.
    variable = (current < 1) & (current + maps.sum(axis=1) >= 1 - 1e-10) & active
    fixed_tp, fixed_fp = counts(current, t)
    alphas = np.arange(1, 41) / 40
    table = [m[:, v] for m, v in zip(maps, variable)]
    values = [e[v].copy() for e, v in zip(current, variable)]
    fg = [t[v] > 0 for v in variable]
    remaining = list(range(n))
    history = [(0., 0, base)]
    dose = base.copy()
    prior = float(np.mean(fixed_tp[1:] / (t.sum() + fixed_fp[1:])))
    history[0] = prior, 0, base
    last_fp = 0
    while remaining and last_fp < max(budgets):
        # Sparse separated dots permit a one-shot search per component.
        score = np.zeros((len(remaining), len(alphas)))
        for j, columns in enumerate(table):
            # For each changing pixel, find the first amplitude crossing 1.
            inc = columns[remaining]
            threshold = np.divide(1-values[j], inc, out=np.full_like(inc, np.inf), where=inc>0)
            threshold[:, values[j] >= 1] = 0
            bins = np.searchsorted(alphas, threshold)
            def hits(mask: np.ndarray) -> np.ndarray:
                return np.stack([np.bincount(row[mask], minlength=len(alphas)+1)[:-1].cumsum()
                                 for row in bins])
            fp = fixed_fp[j] + hits(~fg[j])
            if j == 0:
                cost = fp
            else:
                score += (fixed_tp[j] + hits(fg[j])) / (t.sum()+fp) / (len(table)-1)
        ratio = (score-prior) / np.maximum(1, cost-last_fp)
        ratio[cost > max(budgets)] = -np.inf
        # Save the best feasible extension for every budget before committing.
        for k in budgets:
            if k <= last_fp:
                continue
            r, c = np.unravel_index(np.argmax(np.where(cost <= k, score, -1.)), score.shape)
            if cost[r,c] <= k and score[r,c] > prior:
                history.append((score[r,c], int(cost[r,c]), dose+alphas[c]*changes[remaining[r]]))
        if ratio.max() <= 0:
            break
        r, c = np.unravel_index(ratio.argmax(), ratio.shape)
        idx = remaining.pop(r)
        dose = dose + alphas[c]*changes[idx]
        last_fp, prior = int(cost[r,c]), float(score[r,c])
        history.append((prior, last_fp, dose))
        for j in range(len(values)):
            values[j] += alphas[c]*table[j][idx]
    return [max((entry for entry in history if entry[1] <= k), key=lambda x:x[0])[2] for k in budgets]


def focal_plans(t: np.ndarray, p: tl.Process, hinge: np.ndarray,
                budgets: list[int]) -> list[np.ndarray]:
    """Maximize predicted exposure at one dot core with k relaxed background constraints.

    Prefer a large, central dot. Free writing pixels within 3 nm of its center.
    A cropped LP proposes solutions, then the original full-field model checks
    actual nominal errors. No test process or shifted scores enter selection.
    """
    from scipy.optimize import linprog
    from mic3.exposure_bound import kernel

    parts, n = label(t)
    center = (np.array(t.shape)-1)/2
    dots = [np.argwhere(parts == j) for j in range(1, n+1)]
    dot = min(dots, key=lambda x: (-len(x), np.linalg.norm(x.mean(axis=0)-center)))
    cy, cx = dot.mean(axis=0)
    y, x = np.indices(t.shape)
    dist = (y-cy)**2 + (x-cx)**2
    write = (y+p.dy-cy)**2 + (x+p.dx-cx)**2 <= (3/p.pitch)**2
    near = dist <= (6.5/p.pitch)**2
    focus = (dist == dist[t > 0].min()) & (t > 0)
    wy, wx = np.where(write)

    def coefficients(model: tl.TwinLitho, where: np.ndarray) -> np.ndarray:
        iy, ix = np.where(where)
        k = np.pad(kernel(model.process), max(t.shape))
        h = len(k)//2
        return k[h+iy[:,None]-wy-p.dy, h+ix[:,None]-wx-p.dx]

    a = tl.TwinLitho(p)
    risk = tl.TwinLitho(replace(p, core=p.core+.24, gain=.85*p.gain))
    fixed = hinge.copy()
    fixed[write] = 0.
    offset = a.forward(fixed)[near]
    mat = coefficients(a, near)
    goal = coefficients(risk, focus)
    target = risk.forward(fixed)[focus]
    fg = t[near] > 0
    order = np.argsort(np.where(fg, np.inf, dist[near]), kind="stable")
    if np.any((a.forward(hinge) >= 1) != t):
        raise ValueError("This construction requires a nominally exact starting plan")
    bank = [(float(risk.forward(hinge)[focus].min()), 0, hinge)]
    for k in budgets:
        sign = np.where(fg, -1, 1)
        sign[order[:min(k, int((~fg).sum()))]] = 0
        # Maximize the weakest focal pixel, with a small nominal safety margin.
        lhs = np.vstack((np.column_stack((sign[:,None]*mat, np.zeros(len(mat)))),
                         np.column_stack((-goal, np.ones(len(goal))))))
        rhs = np.r_[sign*(1-offset) - 1e-4*(sign!=0), target]
        fit = linprog(np.r_[np.zeros(len(wy)), -1.], A_ub=lhs, b_ub=rhs, bounds=(0,p.cap))
        if not fit.success:
            continue
        d = fixed.copy()
        d[write] = np.clip(fit.x[:-1], 0, p.cap)
        tp, fp = counts(a.forward(d), t)
        if tp == t.sum() and fp <= k:
            bank.append((float(risk.forward(d)[focus].min()), int(fp), d))
    return [max((entry for entry in bank if entry[1] <= k), key=lambda x:x[0])[2] for k in budgets]
