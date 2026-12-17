"""Finite-grid dual certificates for bounded counts of nominal false positives."""
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import distance_transform_edt, label
import twinlitho as tl
from mic3.exposure_bound import _stencils, kernel


def territories(t: np.ndarray) -> np.ndarray:
    """Assign each nominal pixel to exactly one connected component."""
    components, n = label(t)
    if not n:
        raise ValueError("Empty target")
    near = distance_transform_edt(t == 0, return_distances=False, return_indices=True)
    return components[tuple(near)]


def combine(local: np.ndarray, budget: int) -> np.ndarray:
    """Max-plus knapsack over disjoint regions, costs 0..budget."""
    if budget < 0 or local.shape[1] < budget + 1:
        raise ValueError("Missing local bounds")
    best = np.zeros(budget + 1, dtype=int)
    for row in local:
        best = np.array([max(best[k-j] + row[j] for j in range(k+1))
                         for k in range(budget+1)])
    return best


def _tighten(weights: np.ndarray, a: tl.Process, objective: np.ndarray,
             allowed: np.ndarray, center: tuple[int, int]) -> np.ndarray:
    """Search for cheaper nonnegative dual weights. Verify on the full grid later."""
    yy, xx = np.indices(weights.shape)
    cy, cx = center
    rows, cols = np.where(allowed & (abs(yy-cy)<=6) & (abs(xx-cx)<=6))
    if not len(rows):
        return weights
    y, x = np.where((abs(yy+a.dy-cy)<=12) & (abs(xx+a.dx-cx)<=12))
    h = kernel(a)
    pad = max(weights.shape)
    h = np.pad(h, pad)
    mid = len(h)//2
    mat = h[mid + rows[:,None]-y-a.dy, mid + cols[:,None]-x-a.dx]
    target = objective[y,x]
    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        r = target - w @ mat
        grad = np.clip(r / 1e-6, 0., 1.)
        return float(w.sum() + a.cap * (grad @ (r - 5e-7*grad))), 1. - a.cap * (mat @ grad)
    res = minimize(loss, weights[rows,cols], method="L-BFGS-B", jac=True,
                   bounds=[(0.,None)]*len(rows), options={"maxiter":100, "ftol":1e-11})
    trial = np.zeros_like(weights)
    trial[rows,cols] = np.maximum(0., res.x)
    return trial


def local_limits(t: np.ndarray, p: tl.Process, b: tl.Process, budget: int, *, tighten: bool = False) -> np.ndarray:
    """Upper bound on shifted target hits for each component and local FP count.

    Given nominal operator A and shifted B, a nonnegative vector w supported
    on a region's background gives
      (Bd)_i <= sum(w) + cap ||(B' e_i - A' w)_+||_1 + sum_FP w_j (U_j - 1).
    U_j bounds nominal exposure on each exceptional pixel j. Each opposite
    background pair bounds j by a kernel comparison. With k local FPs
    including j, at most k-1 disjoint pairs can be spoiled. Use the kth
    smallest intact-pair candidate bound, then charge the k largest penalties.
    """
    if p.gain * p.cap < 1 or budget < 0:
        raise ValueError("Invalid process or budget")
    regions = territories(t)
    pairs, q, _ = _stencils(p, b)
    pairs = sorted(pairs, key=lambda x: x[2])
    a_model, b_model = tl.TwinLitho(p), tl.TwinLitho(b)
    radius = len(q)//2
    table = np.zeros((int(regions.max()), budget+1), dtype=int)
    valid_nominal = tl.shift(np.ones_like(t, dtype=bool), p.dx, p.dy)
    for region, row in enumerate(table, start=1):
        inside = regions == region
        bg = inside & (t == 0) & valid_nominal
        # Each direction is unique up to sign. Distinct pairs share only the center.
        usable = [(dy, dx, limit, tl.shift(bg, dx, dy) & tl.shift(bg, -dx, -dy))
                  for dy, dx, limit in pairs]
        bounds = np.full((budget, *t.shape), p.cap * p.gain)
        rank = np.zeros_like(t, dtype=int)
        for _, _, limit, valid in usable:
            y, x = np.where(valid & (rank < budget) & bg)
            bounds[rank[y,x], y,x] = limit
            rank[valid] += 1
        for y, x in np.argwhere(inside & (t > 0)):
            weights = np.zeros_like(t, dtype=float)
            for i, j in np.ndindex(len(q), len(q)):
                yy, xx = y + p.dy - b.dy + i - radius, x + p.dx - b.dx + j - radius
                if not (0 <= yy < t.shape[0] and 0 <= xx < t.shape[1]):
                    continue
                mass = q[i] * q[j] * b.gain / p.gain
                if bg[yy, xx]:
                    weights[yy, xx] += mass
                else:
                    for dy, dx, limit, valid in usable:
                        if valid[yy, xx]:
                            weights[yy-dy,xx-dx] += mass * limit / 2
                            weights[yy+dy,xx+dx] += mass * limit / 2
                            break
            assert np.all(weights >= 0) and not weights[~bg].any()
            unit = np.zeros_like(weights)
            unit[y, x] = 1
            objective = b_model.adjoint(unit)
            candidates = [weights]
            if tighten:
                center = (y + p.dy - b.dy, x + p.dx - b.dx)
                candidates.append(_tighten(weights, p, objective, bg, center))
            best = np.full(budget+1, np.inf)
            for w in candidates:
                assert np.all(w >= 0) and not w[~bg].any()
                r = objective - a_model.adjoint(w)
                base = w.sum() + p.cap*np.maximum(r, 0).sum() + 1e-9
                best[0] = min(best[0], base)
                use = w > 0
                penalties = np.sort((bounds[:,use] - 1) * w[use], axis=1)
                for k in range(1, budget+1):
                    best[k] = min(best[k], base + penalties[k-1, -k:].sum())
            row += (best >= 1)
    return table
