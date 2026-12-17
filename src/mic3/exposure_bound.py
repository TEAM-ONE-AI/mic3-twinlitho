"""Upper bounds for *any* capped plan that keeps nominal background unexposed.

For nonnegative dose d <= C and nonnegative coefficients w, a kernel k
satisfies k*d <= sum_j w_j(k_j*d) + C ||(k - sum_j w_j k_j)_+||_1.
We apply this twice, first to interpolate from opposite background pixels,
then to represent broader blur by smoothing nominal exposure. Both residuals
use actual truncated discrete upstream kernels. The weights are heuristic,
the inequality does not require the approximation to be good.
"""
from functools import lru_cache

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import fftconvolve
import twinlitho as tl


def kernel(p: tl.Process) -> np.ndarray:
    sim = tl.TwinLitho(p)
    side = max(sim.core.size, sim.halo.size)
    c, h = [np.pad(k, (side - k.size) // 2) for k in (sim.core, sim.halo)]
    return p.gain * ((1 - p.fraction) * np.outer(c, c) + p.fraction * np.outer(h, h))


@lru_cache(maxsize=16)
def _stencils(p: tl.Process, b: tl.Process) -> tuple:
    if p.pitch != b.pitch or p.cap != b.cap or b.core < p.core:
        raise ValueError("Require common pitch and dose cap, with unchanged or broader core")
    k = kernel(p)
    padded = np.pad(k, 4)
    pairs = []
    for dy in range(5):
        for dx in range(-4, 5):
            if dy == 0 and dx <= 0:
                continue
            factor = np.exp(.5 * (dx**2 + dy**2) * (p.pitch / p.core)**2)
            if factor >= p.gain * p.cap:
                continue
            pair = (np.roll(padded, (dy, dx), (0, 1)) + np.roll(padded, (-dy, -dx), (0, 1))) / 2
            penalty = p.cap * np.maximum(padded - factor * pair, 0).sum()
            pairs.append((dy, dx, factor + penalty))
    sigma = np.sqrt(b.core**2 - p.core**2) / p.pitch
    q = tl.gaussian(sigma) if sigma else np.ones(1)
    approx = fftconvolve(k, np.outer(q, q)) * (b.gain / p.gain)
    actual = kernel(b)
    size = max(len(approx), len(actual))
    approx, actual = [np.pad(v, (size - len(v)) // 2) for v in (approx, actual)]
    residual = p.cap * np.maximum(actual - approx, 0).sum()
    return pairs, q, residual


def upper_exposure(target: np.ndarray, nominal: tl.Process, shifted: tl.Process) -> np.ndarray:
    """Conditional pointwise shifted-exposure upper bound in threshold units."""
    pairs, q, residual = _stencils(nominal, shifted)
    valid = tl.shift(np.ones_like(target, dtype=float), nominal.dx, nominal.dy)
    bg = valid * (target == 0)
    cap = nominal.gain * nominal.cap
    envelope = np.where(bg, min(1., cap), cap)
    for dy, dx, limit in pairs:
        usable = tl.shift(bg, dx, dy) * tl.shift(bg, -dx, -dy)
        envelope = np.where(usable, np.minimum(envelope, limit), envelope)
    # Convolve *savings* from the trivial cap. Unknown pixels outside the field
    # get no savings, including cropped regions lost to the nominal drift.
    savings = (cap - envelope) * valid
    for axis in (0, 1):
        savings = convolve1d(savings, q, axis=axis, mode="constant")
    savings = tl.shift(savings, shifted.dx - nominal.dx, shifted.dy - nominal.dy)
    bound = (cap - savings) * shifted.gain / nominal.gain + residual
    # Conservative numerical allowance for double-precision convolutions.
    return np.minimum(bound, shifted.cap * shifted.gain) + 1e-9


def impossible_pixels(target: np.ndarray, nominal: tl.Process, shifted: tl.Process,
                      upper: np.ndarray) -> np.ndarray:
    """Also preserve strict background inequalities under translation alone."""
    missed = upper < 1
    if (nominal.core, nominal.halo, nominal.fraction) == (shifted.core, shifted.halo, shifted.fraction):
        if shifted.gain <= nominal.gain:
            valid = tl.shift(np.ones_like(target, dtype=float), nominal.dx, nominal.dy)
            bg = valid * (target == 0)
            missed |= tl.shift(bg, shifted.dx - nominal.dx, shifted.dy - nominal.dy) > 0
    visible = tl.shift(np.ones_like(target, dtype=float), shifted.dx, shifted.dy)
    return (target > 0) & (missed | (visible == 0))
