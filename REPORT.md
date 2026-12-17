# TwinLitho 3.21 · Threshold-aware inverse planning

## Original benchmark

The planning objective rewards the correct side of the resist threshold. Let t be the binary target, s = 2t − 1, A the nominal forward model and w half the reciprocal of the pixel's class frequency. We minimize half the sum of w × max(0, 0.035 − s × (Ad − 1))². The derivative is the adjoint applied to the negative signed, weighted violation. L-BFGS-B starts at 1.6t with bounds [0, 4], an iteration limit of 200, ftol 1e-10 and gtol 1e-6. All hard masks use the upstream threshold. No learned parameters enter our planner.

The original notebook ran on an AMD EPYC 7302 CPU, Linux x86-64, Python 3.12.3, one BLAS thread. All 128 baseline rows agreed with the upstream reference within tolerance for every non-timing column. The original notebook trains its ML baselines on lines, dots and rings with seeds 0–11 and uses experiment seed 2026. Our fixed planner uses no training data. The held-out masks are seeds 100–103 for each of those families and the unseen bowties use 200–207. Under shift the exact same held-out plans are reused. Only the scoring model changes. Timing covers planning per layout, excluding scoring and training. Reused plans carry their original prediction time.

| Mean per-layout IoU | Held-out (12) | Bowties (8) | Shift (12) |
|---|---:|---:|---:|
| Uniform | 0.1293 | 0.6517 | 0.0025 |
| Physics 35 | 0.3198 | 0.7950 | 0.0823 |
| ML | 0.2069 | 0.7944 | 0.0971 |
| ML + refine 5 | 0.2399 | 0.7615 | 0.0687 |
| Balanced hinge | 0.9990 | 1.0000 | 0.1811 |

| Balanced hinge | Dice | Edge nm | Missing edges | Mean dose | ms |
|---|---:|---:|---:|---:|---:|
| Held-out | 0.9995 | 0.00072 | 0/12 | 0.5366 | 583 |
| Bowties | 1.0000 | 0 | 0/8 | 0.3310 | 801 |
| Shift | 0.2691 | 1.9129 | 5/12 | 0.5366 | 583 |

[All metrics by method](results/summary.csv) exclude undefined contour distances from the edge mean. [Raw CSV](results/benchmark.csv) contains all 160 rows. The large nominal fidelity gain comes with more incident dose and longer planning time than Physics 35. A small nominal threshold margin gives little protection against simultaneous gain loss, broader blur and displacement. The shifted dots at seed 100 have zero IoU and no developed contour. Some optimizations reach the iteration limit even when binary IoU is perfect. See [termination log](results/solver.log).

![Shifted dots, seed 100](results/original/dots-100-shift.png)

## Separate v2.0 reproduction

The v2.0 layout generator and probe broadening differ from the original benchmark. We used the official layouts and default SEM PMMA/Si settings, seed 2026, 0.5 nm pixels, 30 keV, 2 nm probe FWHM and 300 µC/cm² reference threshold. The requested algorithm and margin were fixed in advance. The starting dose and solver tolerances above were implementation choices. These four known cases are a reproduction set. They do not measure performance on new samples.

| Family | Original inverse | Planned | Virtual | Dose RMSE | Skipped | Clipped | Time µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lines | 0 | 1 | 1 | 0.02516 | 4072 | 0 | 394.79 |
| Dots | 0 | 1 | 1 | 0.01616 | 4913 | 0 | 142.59 |
| Rings | 0 | 0.86032 | 0.86352 | 0.02138 | 700 | 0 | 532.34 |
| Bowtie | 0.75593 | 0.99887 | 0.99887 | 0.01693 | 501 | 0 | 291.41 |

Mean planned IoU was 96.48% versus 18.90% for the original inverse method. Mean delivered IoU was 96.56%. The default virtual instrument uses 10 pA, 0.01 µs ticks, 0.01–100 µs dwell, 0.1 µs settling, serpentine order and blanking during movement. Small positive doses can round to zero. The slight IoU gain after quantization is specific to these masks. Dots, rings and bowtie reached the 200-iteration cap. Forward re-import reproduced the masks. The [local portal checks](results/portal.jsonl) independently reconstructed the virtual recipes and agreed with both Python IoUs for each pair.

![Delivered ring](results/v2/rings/drive.png)

## LLM-guided virtual trial

On a separate development ring (seed 42), a Codex session controlled the simulator through scripts/controller.py. Observing 1608 missed pixels and 250 excess pixels, it switched from the reference to balanced hinge. Excess pixels then dominated, so it tried a narrower 0.020 margin and accepted the best delivered trial. Virtual IoU moved from 21.00% to 95.66% to 97.35%. The last trial increased dose RMSE versus the preceding one. The [action log](results/controller.jsonl) records the measurements and decisions. This is one development example. Its decisions never feed the reported evaluations. The offline replay reuses recorded actions. A fresh live demonstration requires a tool-using LLM. No physical equipment was involved.
