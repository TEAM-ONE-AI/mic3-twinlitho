"""Plot the stored exposure and hard development without changing the dose maps."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

def plot(path, title, target, dose, exposure, developed, delivered=None):
    panels = [("Target", target, "gray", 1), ("Planned dose", dose, "inferno", 4)]
    if delivered is not None:
        panels.append(("Delivered dose", delivered, "inferno", 4))
    panels += [("Exposure", exposure, "viridis", 2),
               ("Developed", developed, "gray", 1),
               ("Error", np.array(developed, float) - target,
                ListedColormap(["#429add", "#111620", "#ff7352"]), 1)]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.45 * len(panels), 3.45))
    fig.subplots_adjust(left=.018, right=.982, top=.79, bottom=.16, wspace=.06)
    for ax, (label, a, cmap, vmax) in zip(axes, panels):
        ax.imshow(a, cmap=cmap, vmin=-1 if label == "Error" else 0, vmax=vmax, interpolation="nearest")
        ax.axis("off")
        ax.set_title(label, fontsize=11)
    fig.text(.018, .90, title, fontsize=15, weight="bold")
    fig.text(.018, .058, "40 nm field   /   0.5 nm pixels      •      Dose 0–4   /   Exposure scale 0–2 (threshold 1)      •      Blue = missed   /   Coral = excess", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


for path in sorted(Path("results/v2").glob("*/drive.json")):
    d = json.loads(path.read_text())
    t = np.asarray(d["target"])
    for mode in ("inverse", "drive"):
        a = json.loads((path.parent / f"{mode}.json").read_text())
        title = f"v2.0   /   {path.parent.name.title()}   /   {mode}   /   Seed 2026     ·     IoU {a['scores'][-1][0]:.2%}"
        plot(path.parent / f"{mode}.png", title, t, a["planned_dose"], a["exposure"],
             a["developed"], a["delivered_dose"] if mode == "drive" else None)

for path in sorted(Path("results/original").glob("*.npz")):
    with np.load(path) as a:
        plot(path.with_suffix(".png"), "Original benchmark   /   " + path.stem,
             a["target"], a["dose"], a["exposure"], a["developed"])
