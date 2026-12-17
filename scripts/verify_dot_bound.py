"""Independently verify one fresh layout using upstream adjoints on the finite grid."""
from dataclasses import replace
import csv
from pathlib import Path

import numpy as np
import twinlitho as tl


def main() -> None:
    p = tl.Process(dx=2, dy=-1)
    t = tl.geometry("dots", 52003)
    a = tl.TwinLitho(p)
    b = tl.TwinLitho(replace(p, core=1.32, gain=.86))
    q = tl.gaussian(np.sqrt(b.process.core**2 - p.core**2) / p.pitch)
    window = np.outer(q, q) * b.process.gain
    radius = len(q) // 2
    rows = []
    for y, x in np.argwhere(t > 0):
        e = np.zeros_like(t)
        e[y, x] = 1.
        weights = np.zeros_like(t)
        for i, j in np.ndindex(window.shape):
            yy, xx = y + i - radius, x + j - radius
            if not (0 <= yy < len(t) and 0 <= xx < len(t)):
                continue
            if not t[yy, xx]:
                weights[yy, xx] += window[i, j]
                continue
            # Interpolate this foreground location from the nearest opposite
            # background pair. The verifier below accepts any nonnegative weights.
            pairs = [(r*r + c*c, r, c) for r in range(5) for c in range(-4, 5)
                     if 0 <= yy-r and yy+r < len(t) and abs(c) <= xx < len(t)-abs(c)
                     and not t[yy-r, xx-c] and not t[yy+r, xx+c]]
            if pairs:
                dist, r, c = min(pairs)
                w = .5 * window[i, j] * np.exp(.5 * dist * (p.pitch/p.core)**2)
                weights[yy-r, xx-c] += w
                weights[yy+r, xx+c] += w

        # For every 0 <= d <= cap with (Ad)_background < 1:
        # e.T B d <= sum(weights) + cap * sum(positive(B.T e - A.T weights)).
        assert np.all(weights >= 0) and not weights[t > 0].any()
        residual = b.adjoint(e) - a.adjoint(weights)
        limit = weights.sum() + p.cap * np.maximum(residual, 0).sum() + 1e-9
        rows.append(dict(seed=52003, row=y, col=x, exposure_upper=limit))
    print(len(rows), max(r["exposure_upper"] for r in rows))
    assert len(rows) == 60 and all(r["exposure_upper"] < 1 for r in rows)
    with Path("results/dot_certificate.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
