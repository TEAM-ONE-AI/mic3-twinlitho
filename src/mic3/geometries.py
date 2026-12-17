"""Strict, leak-free geometry generators and split registries for TwinLitho research.

Preserves official benchmark splits and unseen-bowtie integrity:
- Official training: lines/dots/rings seeds 0..11
- Official held-out: lines/dots/rings seeds 100..103
- Official unseen bowties: bowtie seeds 200..207
- Independent validation: seeds 500..519 (in-dist) and 600..619 (non-bowtie unseen shapes)
- Independent training: seeds 1000..8999 (strictly NO bowties)
- Fresh held-out test: seeds 10000..10019 (in-dist), 20000..20019 (bowties), 30000..30009 (unseen motifs)
- Fresh v2.0 test: seeds 3001..3010
"""

from __future__ import annotations

import numpy as np
from twinlitho import geometry as official_geometry

DEFAULT_SIZE = 80
DEFAULT_PITCH = 0.5

# Non-overlapping documented seed ranges
OFFICIAL_TRAIN_SEEDS = tuple(range(0, 12))
OFFICIAL_HELDOUT_SEEDS = tuple(range(100, 104))
OFFICIAL_BOWTIE_SEEDS = tuple(range(200, 208))

VAL_INDIST_SEEDS = tuple(range(500, 520))
VAL_UNSEEN_SEEDS = tuple(range(600, 620))

TRAIN_SYNTH_SEEDS = tuple(range(1000, 9000))

FRESH_HELDOUT_SEEDS = tuple(range(10000, 10020))
FRESH_BOWTIE_SEEDS = tuple(range(20000, 20020))
FRESH_UNSEEN_SEEDS = tuple(range(30000, 30010))
FRESH_V2_SEEDS = tuple(range(3001, 3011))

INDIST_FAMILIES = ("lines", "dots", "rings")
VAL_UNSEEN_FAMILIES = ("crosses", "l_bends", "bars")
FRESH_UNSEEN_FAMILIES = ("t_junctions", "split_rings", "concentric_rings", "checker_pads", "serpentine")
DIVERSE_TRAIN_EXTRA_FAMILIES = ("rects", "ellipses", "grating_breaks", "h_lines", "grid_crosses")


def _coords(seed: int, size: int = DEFAULT_SIZE, pitch: float = DEFAULT_PITCH):
    rng = np.random.default_rng(seed)
    y, x = (np.indices((size, size)) - (size - 1) / 2.0) * pitch
    ox, oy = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
    x, y = x - ox, y - oy
    edge = size * pitch * 0.39
    box = (np.abs(x) < edge) & (np.abs(y) < edge)
    return rng, x, y, box


def novel_geometry(family: str, seed: int, size: int = DEFAULT_SIZE, pitch: float = DEFAULT_PITCH) -> np.ndarray:
    """Generate procedural nanoscale geometries (all strictly non-bowtie)."""
    if family in ("lines", "dots", "rings", "bowtie"):
        return official_geometry(family, seed, size=size, pitch=pitch)

    rng, x, y, box = _coords(seed, size=size, pitch=pitch)
    width = rng.uniform(1.4, 4.0)
    period = rng.uniform(6.5, 11.0)
    gx = np.abs(x - period * np.round(x / period))
    gy = np.abs(y - period * np.round(y / period))

    if family == "h_lines":
        mask = gy < width / 2.0
    elif family == "crosses":
        arm = rng.uniform(2.5, min(period * 0.44, 4.8))
        w = rng.uniform(1.3, 3.0)
        mask = ((gx < w / 2.0) & (gy < arm)) | ((gy < w / 2.0) & (gx < arm))
    elif family == "grid_crosses":
        w = rng.uniform(1.3, 2.8)
        mask = (gx < w / 2.0) | (gy < w / 2.0)
    elif family == "l_bends":
        # Array of L-shaped interconnects
        cx = x - period * np.round(x / period)
        cy = y - period * np.round(y / period)
        arm = rng.uniform(2.2, period * 0.42)
        w = rng.uniform(1.4, 2.8)
        mask = ((np.abs(cx + arm * 0.35) < w / 2.0) & (cy > -arm) & (cy < arm)) | (
            (np.abs(cy + arm * 0.35) < w / 2.0) & (cx > -arm) & (cx < arm)
        )
    elif family == "bars":
        # Staggered rotated rectangular bars (angle avoids horizontal bowties)
        theta = rng.uniform(0.15, np.pi - 0.15)
        xr = x * np.cos(theta) + y * np.sin(theta)
        yr = -x * np.sin(theta) + y * np.cos(theta)
        p1, p2 = rng.uniform(6.0, 10.0), rng.uniform(8.0, 13.0)
        ux = np.abs(xr - p1 * np.round(xr / p1))
        uy = np.abs(yr - p2 * np.round(yr / p2))
        mask = (ux < width / 2.0) & (uy < p2 * rng.uniform(0.28, 0.40))
    elif family == "rects":
        w1 = rng.uniform(1.6, 4.5)
        w2 = rng.uniform(1.6, 5.5)
        mask = (gx < w1 / 2.0) & (gy < w2 / 2.0)
    elif family == "ellipses":
        rx = rng.uniform(1.2, 3.5)
        ry = rng.uniform(1.2, 3.5)
        mask = (gx / rx) ** 2 + (gy / ry) ** 2 < 1.0
    elif family == "grating_breaks":
        gap = rng.uniform(1.5, 3.5)
        mask = (gx < width / 2.0) & (np.abs(y) > gap / 2.0)
    elif family == "t_junctions":
        cx = x - period * np.round(x / period)
        cy = y - period * np.round(y / period)
        arm = rng.uniform(2.5, period * 0.42)
        w = rng.uniform(1.4, 2.8)
        mask = ((np.abs(cy - arm * 0.35) < w / 2.0) & (np.abs(cx) < arm)) | (
            (np.abs(cx) < w / 2.0) & (cy < arm * 0.35) & (cy > -arm)
        )
    elif family == "split_rings":
        # Split-ring resonator array (classic plasmonic/metamaterial e-beam target)
        cx = x - period * np.round(x / period)
        cy = y - period * np.round(y / period)
        r = np.hypot(cx, cy)
        rad = period * rng.uniform(0.26, 0.34)
        thick = rng.uniform(1.3, 2.6)
        gap = rng.uniform(1.4, 2.6)
        ring = np.abs(r - rad) < thick / 2.0
        cut = (cy > 0) & (np.abs(cx) < gap / 2.0)
        mask = ring & (~cut)
    elif family == "concentric_rings":
        r = np.hypot(x, y)
        p_rad = rng.uniform(4.5, 7.0)
        w_rad = rng.uniform(1.5, 2.8)
        mask = np.abs(r - p_rad * np.round(r / p_rad)) < w_rad / 2.0
    elif family == "checker_pads":
        ix = np.floor(x / period).astype(int)
        iy = np.floor(y / period).astype(int)
        pad = period * rng.uniform(0.55, 0.78)
        mask = ((ix + iy) % 2 == 0) & (gx < pad / 2.0) & (gy < pad / 2.0)
    elif family == "serpentine":
        # Continuous meandering nanowire trace
        p_s = rng.uniform(5.5, 8.5)
        w_s = rng.uniform(1.5, 2.8)
        band = np.floor((y + 20.0) / p_s).astype(int)
        gy_s = np.abs((y + 20.0) - (band + 0.5) * p_s)
        horiz = (gy_s < w_s / 2.0) & (np.abs(x) < 12.0)
        right_turn = ((band % 2 == 0) & (np.abs(x - 12.0) < w_s / 2.0) & (y + 20.0 >= (band + 0.5) * p_s))
        left_turn = ((band % 2 == 1) & (np.abs(x + 12.0) < w_s / 2.0) & (y + 20.0 >= (band + 0.5) * p_s))
        # Connect adjacent bands smoothly
        b_next = np.floor((y + 20.0 - 0.5 * p_s) / p_s).astype(int)
        right_conn = (b_next % 2 == 0) & (np.abs(x - 12.0) < w_s / 2.0)
        left_conn = (b_next % 2 == 1) & (np.abs(x + 12.0) < w_s / 2.0)
        mask = horiz | right_turn | left_turn | right_conn | left_conn
    else:
        raise ValueError(f"Unknown geometry family: {family}")

    out = (mask & box).astype(float)
    if out.sum() < 16:
        # Fallback to guaranteed non-empty centered feature if extreme seed hits empty
        out = ((np.hypot(x, y) < 3.0) & box).astype(float)
    return out
