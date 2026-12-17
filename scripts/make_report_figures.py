"""Figures for the 2-page report (docs/report.tex), in the Team One brand style.

Run from the repo root:  PYTHONPATH=data/vendor/TwinLitho .venv/bin/python scripts/make_report_figures.py
(or `make figures`). Reads only committed files under results/ and writes docs/figures/report_fig{1,2}.png.
Prints every number drawn so the captions can be checked against it.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

import twinlitho as tl

R = Path("results")
OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Team One tokens (Paper theme)
PAPER, INK, MUTED, RULE, FAINT = "#F4F2EC", "#0E110F", "#565C58", "#D6D2C7", "#8F9590"
GREEN, GREEN_TINT, OCHRE, SLATE = "#1F5A3D", "#DDE7DF", "#9A5B12", "#35557A"
CM_INK = LinearSegmentedColormap.from_list("ink", [PAPER, "#D6D4CC", "#8F9590", "#2E3430", INK])

for f in list(Path.home().glob(".local/share/fonts/geist/*.otf")) + list(
        Path.home().glob(".local/share/fonts/newsreader/Newsreader16pt-*.ttf")):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Geist", "font.size": 7.0,
    "axes.labelsize": 7.0, "axes.titlesize": 7.2, "axes.titleweight": "medium",
    "axes.labelcolor": MUTED, "axes.edgecolor": RULE, "axes.linewidth": 0.6,
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 4,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "legend.fontsize": 6.0,
})


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255


def error_rgb(dev, target):
    """Ink = correct feature, paper = correct background, slate = missed, ochre = extra."""
    dev, t = np.asarray(dev) > 0.5, np.asarray(target) > 0.5
    img = np.ones(t.shape + (3,)) * rgb(PAPER)
    img[dev & t] = rgb(INK)
    img[t & ~dev] = rgb(SLATE)
    img[dev & ~t] = rgb(OCHRE)
    return img


def iou(dev, t):
    dev, t = np.asarray(dev) > 0.5, np.asarray(t) > 0.5
    return float((dev & t).sum() / (dev | t).sum())


def pixmap(ax, img, title, note=None, note_color=INK, **kw):
    ax.imshow(img, interpolation="nearest", **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(RULE)
    ax.set_title(title)
    if note:
        ax.text(0.0, -0.05, note, transform=ax.transAxes, ha="left", va="top", fontsize=6.2,
                family="Geist Mono", color=note_color)


# ---------------------------------------------------------------- Figure 1: nominal planning and delivery
def fig1() -> None:
    summ = {(r["split"], r["method"]): float(r["IoU"]) for r in rows(R / "summary.csv")}
    methods = [("Uniform", "Uniform", RULE), ("ML", "Official ML", SLATE),
               ("Physics 35", "Official physics", OCHRE), ("Balanced hinge", "Ours", GREEN)]
    splits = [("Held-out layouts", "Held-out\n(12)"), ("Unseen bowties", "Bowties\n(8)"), ("Process shift", "Shift\n(12)")]
    fig = plt.figure(figsize=(7.2, 1.62))
    gs = fig.add_gridspec(1, 5, width_ratios=[2.0, 1, 1, 1, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    w = 0.2
    for j, (m, lab, col) in enumerate(methods):
        vals = [summ[(s, m)] for s, _ in splits]
        xs = np.arange(3) + (j - 1.5) * w
        ax.bar(xs, vals, w * 0.92, color=col, label=lab)
        print(f"[fig1] {m}: " + ", ".join(f"{s} {v:.4f}" for (s, _), v in zip(splits, vals)))
        if m == "Balanced hinge":
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.02, f"{v * 100:.1f}", ha="center", va="bottom", fontsize=5.4, color=GREEN,
                        family="Geist Mono")
    ax.set_xticks(range(3), [s for _, s in splits])
    ax.set_ylim(0, 1.42)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_ylabel("Mean IoU (%)")
    ax.grid(axis="y", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(-0.02, 1.03), handlelength=0.8, columnspacing=0.8, handletextpad=0.3, labelspacing=0.25)
    ax.set_title("a  Original benchmark")

    z = np.load(R / "original/rings-100-nominal.npz")
    t = z["target"]
    ax = fig.add_subplot(gs[1])
    pixmap(ax, z["dose"], "b  Planned dose", "0 to 4 (cap)", cmap=CM_INK, vmin=0, vmax=4)
    ax = fig.add_subplot(gs[2])
    v = iou(z["developed"], t)
    pixmap(ax, error_rgb(z["developed"], t), "c  Developed", f"IoU {v * 100:.1f}%", GREEN)
    print(f"[fig1] rings-100 nominal IoU {v:.4f}, dose max {z['dose'].max():.3f}")

    for k, (folder, ttl, col) in enumerate(((R / "v2/rings", "d  v2.0 ring, hinge", OCHRE),
                                             (R / "v2_qao_pruned/rings", "e  v2.0 ring, ours", GREEN))):
        d = json.loads((folder / "drive.json").read_text())
        tt = np.asarray(d["target"])
        pl, de = np.asarray(d["planned_dose"]), np.asarray(d["delivered_dose"])
        rmse = float(np.sqrt(np.mean((pl - de) ** 2)))
        v = iou(d["developed"], tt)
        ax = fig.add_subplot(gs[3 + k])
        pixmap(ax, error_rgb(d["developed"], tt), ttl, f"IoU {v * 100:.1f}%\nRMSE {rmse:.0e}" if rmse < 1e-6
               else f"IoU {v * 100:.1f}%\nRMSE {rmse:.3f}", col)
        print(f"[fig1] {folder}: delivered IoU {v:.4f}, planned-vs-delivered RMSE {rmse:.3g}")
    fig.savefig(OUT / "report_fig1_planning.png")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: shift, certified limit, feedback
def fig2() -> None:
    summ = {(r["split"], r["method"]): float(r["IoU"]) for r in rows(R / "research/official_summary_all.csv")}
    fig = plt.figure(figsize=(7.2, 1.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.3, 0.8, 1.1, 1.3], wspace=0.6)

    ax = fig.add_subplot(gs[0])
    groups = [
        (["Balanced hinge"], OCHRE, "o", "hinge"),
        (["PWO-Anchored (Balanced)", "PWO-Anchored (Strong)"], SLATE, "s", "process-window opt."),
        (["LithoUNet (Robust Bal)", "LithoUNet (Robust Strong)", "LithoUNet (Robust Max)",
          "UnrolledILT-6 (Robust Bal)", "UnrolledILT-6 (Robust Strong)", "UnrolledILT-6 (Robust Max)",
          "UnrolledILT-6 (Univ Robust)"], GREEN, "^", "robust networks"),
    ]
    for names, col, mk, lab in groups:
        xs = [summ[("Held-out layouts", n)] for n in names]
        ys = [summ[("Process shift", n)] for n in names]
        ax.scatter(xs, ys, s=12, color=col, marker=mk, label=lab, linewidths=0, zorder=3)
        for n, x, y in zip(names, xs, ys):
            print(f"[fig2] {n}: nominal {x:.4f} shift {y:.4f}")
    rm = ("Held-out layouts", "LithoUNet (Robust Max)"), ("Process shift", "LithoUNet (Robust Max)")
    ax.annotate("Robust Max", (summ[rm[0]], summ[rm[1]]), (0.9215, 0.3045), fontsize=5.6, color=GREEN,
                family="Geist Mono")
    ax.set_xlim(0.9, 1.005)
    ax.set_ylim(0.15, 0.33)
    ax.set_xticks([0.9, 0.95, 1.0], ["90", "95", "100"])
    ax.set_yticks([0.15, 0.2, 0.25, 0.3], ["15", "20", "25", "30"])
    ax.set_xlabel("Held-out IoU, nominal (%)")
    ax.set_ylabel("Shift IoU (%)")
    ax.grid(color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.1)
    ax.set_title("a  Open-loop trade-off")

    td = tl.geometry("dots", 52003)
    cert = rows(R / "dot_certificate.csv")
    up = np.full(td.shape, np.nan)
    for r in cert:
        up[int(r["row"]), int(r["col"])] = float(r["exposure_upper"])
    crop = (slice(14, 64), slice(17, 67))
    img = np.ones(td.shape + (3,)) * rgb(PAPER)
    m = ~np.isnan(up)
    fr = np.clip((up[m] - 0.9) / 0.1, 0, 1)[:, None]
    img[m] = rgb("#5FAE82") * (1 - fr) + rgb(GREEN) * fr
    ax = fig.add_subplot(gs[1])
    mx = max(float(r["exposure_upper"]) for r in cert)
    pixmap(ax, img[crop], "b  Certified dots", f"bound ≤ {mx:.3f} < 1")
    print(f"[fig2] dots-52003: {int(td.sum())} target px, {len(cert)} certified, max upper exposure {mx:.6f}")

    ax = fig.add_subplot(gs[2])
    fr_rows = [r for r in rows(R / "dot_frontier.csv") if r["seed"] == "52003" and r["stress"] == "blur_gain"]
    fo_rows = [r for r in rows(R / "focal_sweep.csv") if r["seed"] == "52003" and r["stress"] == "blur_gain"]
    ub = [(int(r["budget"]), int(r["tp_upper"])) for r in fr_rows if r["tp_upper"] != ""]
    wt = [(int(r["budget"]), int(r["shifted_tp"])) for r in fo_rows if int(r["budget"]) <= 12]
    ax.step([b for b, _ in ub], [u for _, u in ub], where="post", color=GREEN, lw=1.2, label="bound")
    ax.fill_between([b for b, _ in ub], [u for _, u in ub], 30, step="post", color=GREEN_TINT, lw=0)
    ax.scatter([b for b, _ in wt], [v for _, v in wt], s=7, color=INK, zorder=3, label="best plan")
    ax.set_xlim(-0.3, 12.3)
    ax.set_ylim(0, 30)
    ax.set_xlabel("Allowed nominal false positives")
    ax.set_ylabel("Target px developed")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.8), handletextpad=0.3, handlelength=1.0, labelspacing=0.25)
    ax.text(0.3, 26.5, "excluded by\nthe bound", fontsize=5.8, color=GREEN, va="center")
    ax.set_title("c  Bound vs feasible plans")
    print(f"[fig2] upper bound {ub}")
    print(f"[fig2] witnesses {wt}")

    fb = json.loads((R / "feedback.json").read_text())
    ax = fig.add_subplot(gs[3])
    cases = fb["llm"]
    for i, c in enumerate(cases):
        first, best = c[0]["iou"], max(x["iou"] for x in c)
        ax.plot([first, best], [i, i], color=RULE, lw=1.0, zorder=1)
        ax.scatter([first], [i], s=10, color=OCHRE, zorder=3, linewidths=0)
        ax.scatter([best], [i], s=10, color=GREEN, zorder=3, linewidths=0)
        ax.text(1.04, i, f"{len(c)}", va="center", fontsize=5.4, color=MUTED, family="Geist Mono")
        print(f"[fig2] {c[0]['family']}-{c[0]['seed']}: first {first:.4f} best {best:.4f} trials {len(c)}")
    ax.set_yticks(range(len(cases)), [f"{c[0]['family']}-{c[0]['seed']}" for c in cases], fontsize=5.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("IoU (%): first trial → best")
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title("d  Closed-loop recovery")
    print(f"[fig2] mean first {np.mean([c[0]['iou'] for c in cases]):.4f}, "
          f"mean best {np.mean([max(x['iou'] for x in c) for c in cases]):.4f}, trials {sum(map(len, cases))}")
    fig.savefig(OUT / "report_fig2_robustness.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
