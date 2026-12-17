"""Recompute the original benchmark for each archived neural planner on CPU."""
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import twinlitho as tl

from eval_comprehensive import LABELS, load_checkpoint, predict_neural, score_dose
from mic3.torch_sim import ProcessParams, TorchTwinLitho


def main() -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    p = replace(tl.PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
    shifted = tl.TwinLitho(replace(p, dx=4, dy=0, gain=.87, core=1.35))
    nominal = tl.TwinLitho(p)
    sim = TorchTwinLitho(ProcessParams.from_original(p), device=device, dtype=torch.float32)
    reference = Path("results/research/official_benchmark_all.csv")
    with reference.open() as f:
        rows = list(csv.DictReader(f))
    out = Path("runs/cpu.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for name, label in LABELS.items():
            model, _, _ = load_checkpoint(Path("checkpoints") / name / "best.pt", device)
            doses = {}
            scores = {}
            for row in rows:
                if row["method"] != label:
                    continue
                key = row["family"], int(row["seed"])
                t = tl.geometry(*key)
                if key not in doses:
                    start = perf_counter()
                    d = predict_neural(model, t, sim, device)
                    doses[key] = d, (perf_counter() - start) * 1000
                dose, ms = doses[key]
                split = row["split"]
                metrics = score_dose(dose, t, shifted if split == "Process shift" else nominal)
                writer.writerow(dict(row, ms=ms, **metrics))
                scores.setdefault(split, []).append((metrics["IoU"], float(row["IoU"])))
            assert len(doses) == 20 and sorted(map(len, scores.values())) == [8, 12, 12]
            means = np.array([np.mean(v, axis=0) for v in scores.values()])
            # A few threshold flips can occur across floating-point implementations.
            np.testing.assert_allclose(means[:, 0], means[:, 1], atol=.001, rtol=0, err_msg=name)
            print(name, means[:, 0], flush=True)


if __name__ == "__main__":
    main()
