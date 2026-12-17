# TEAM ONE · TwinLitho: Planning Electron-Beam Doses That Survive the Instrument

[![Code license: AGPL v3](https://img.shields.io/badge/license-AGPL_v3-blue.svg)](LICENSE)
[![Content license: CC BY-SA 4.0](https://img.shields.io/badge/content-CC_BY--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)

**MIC Hackathon 3 · Challenge 3.21 (TwinLitho, autonomous lithography)**

Read the 2-page report in **[docs/TwinLitho_Report.pdf](docs/TwinLitho_Report.pdf)** (LaTeX source [docs/report.tex](docs/report.tex)) and run the walkthrough in **[notebooks/reproduce.ipynb](notebooks/reproduce.ipynb)**. The portal-ready v2.0 submissions are in **[results/v2_qao_pruned/](results/v2_qao_pruned/)**: one `inverse.json` + `drive.json` pair per layout.

We plan electron-beam doses through the challenge's own simulator, certify where a fixed (open-loop) plan must fail under process shift, and recover with one virtual measurement. Everything runs in simulation. No hardware is involved.

## Headline results

| Evaluation | Metric | Official baseline | Ours |
|---|---|---:|---:|
| Original benchmark, held-out layouts (n = 12) | mean IoU | 32.0% | **99.9%** (balanced threshold hinge, 0/12 missing contours) |
| Original benchmark, unseen bowties (n = 8) | mean IoU | 79.5% | **100.0%** |
| Original benchmark, process shift (n = 12) | mean IoU | 8.2% | 18.1% (hinge) · 30.0% (robust U-Net, at 91.8% nominal) |
| v2.0 official layouts, seed 2026 (n = 4) | delivered IoU | 18.9% (original inverse) | **100%** on all four, planned = delivered (RMSE ≈ 1e-16), 0 skipped shots, 314 µs mean write time |
| v2.0 fresh layouts, seeds 3001–3010 (n = 40) | delivered IoU | 37.2% | **99.98%** (hinge without grid-aware planning: 98.0%) |
| Closed-loop feedback, fresh v2.0 cases with hidden drift/gain/blur (n = 8) | IoU, first trial → best of ≤ 3 | — | **43.6% → 99.95%** (7/8 exact, 17 trials) |

- **Planning through the simulator.** A class-balanced squared hinge on the resist threshold (margin 0.035), exact adjoint gradients, and L-BFGS-B with dose bounds [0, 4]. No learned parameters ([src/mic3/solver.py](src/mic3/solver.py)).
- **Planned equals delivered (v2.0).** We lower the margin adaptively, then run coordinate ascent on binary IoU over the 31 dwell-tick dose levels of the virtual instrument. Shot pruning is guarded so that every target pixel keeps a 1% gain margin ([src/mic3/advanced_solvers.py](src/mic3/advanced_solvers.py)). All pairs pass the portal's `evaluatePair` locally (`make check-portal`). Limitation: an exact plan has no margin, and a 1% gain loss drops the official ring to 81.8% ([results/gain_check.csv](results/gain_check.csv)).
- **Open-loop robustness has limits.** Process-window optimisation and robust networks trade nominal for shifted accuracy. On 18 fresh layouts × 16 random shifts, the robust U-Net beats balanced PWO by +0.9 pp, 95% interval [−0.4, 2.2] ([results/paired_uncertainty.json](results/paired_uncertainty.json)). For the fresh layout `dots-52003` under a 1.32 nm core and gain 0.86, a finite-grid certificate bounds every target pixel's exposure by 0.995 < 1 for any capped plan with a clean nominal background ([results/dot_certificate.csv](results/dot_certificate.csv)). This is conditional on that layout and stress, not a bound on the public shift.
- **Closing the loop.** One noisy virtual exposure map gives a fit of drift, gain and blur, followed by a replan. An LLM agent picked the actions and ties a fixed rule trial for trial, with no measured advantage ([results/feedback.json](results/feedback.json), `make feedback` replays both). The hidden process comes from the same model family that we fit, so this does not test model mismatch.
- **Learned planners.** A physics-unrolled network (348k parameters, trained without bowties) reaches 99.4% held-out and 99.9% on bowties in 88 ms on one CPU thread, against 583 ms for the hinge ([results/research/](results/research/)).

## Fresh-clone installation

Linux or macOS with Git, Make, [uv](https://docs.astral.sh/uv/), Python 3.12 and Node.js (tested with 24.24). `make setup` clones the upstream simulator [KenanElibol/TwinLitho](https://github.com/KenanElibol/TwinLitho) at the pinned revision `a38f81a` into `data/vendor/TwinLitho` and installs CPU PyTorch and the pinned dependencies into `.venv`.

```bash
git clone https://github.com/TEAM-ONE-AI/mic3-twinlitho.git
cd mic3-twinlitho
make setup
make verify        # tests, portal checks on the v2.0 pairs, controller replay, feedback replay (CPU, a few minutes)
```

## End-to-end reproduction

All commands run on CPU unless noted. Each one writes the CSV/JSON files under `results/` that the report cites.

```bash
make eval          # original benchmark (official notebook cells + hinge planner) and v2.0 hinge pairs -> results/{summary,benchmark}.csv, results/v2/
make qao           # grid-aware v2.0 planner on the official and 40 fresh layouts -> results/v2_qao*/
make feedback      # replay the recorded LLM decisions and the fixed rule -> checks results/feedback.json
make robustness    # paired fresh-shift comparison and nominal false-positive budget sweep (about 1 h each)
make bounds        # finite-grid certificate and feasible plans on sparse dots
make learned       # supervised data, 16 networks (GPU via labcl-gpu-run), full evaluation -> results/research/
make rescore       # re-score the stored network checkpoints on CPU (uses the checkpoints in `checkpoints/`)
make report        # figures (scripts/make_report_figures.py) and docs/TwinLitho_Report.pdf (lualatex, Geist + Newsreader fonts)
```

`make learned` logs to MLflow (`MLFLOW_EXPERIMENT_NAME=mic3-twinlitho`, `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` by default). Network checkpoints (`checkpoints/<name>/best.pt`, about 120 MB in total) are in git.

### Live controller

`scripts/controller.py` (one development ring, three trials) and `scripts/feedback.py start|act|finish` (eight cases, three trials each) give a tool-using LLM bounded virtual actions. The planner never sees a score before it commits a plan. Use a fresh `--out` directory for each session.

```bash
export PYTHONPATH=$PWD/data/vendor/TwinLitho OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/feedback.py start --out runs/live-01
.venv/bin/python scripts/feedback.py act --out runs/live-01 --actions qao qao qao medium wide qao qao medium --reason "..."
.venv/bin/python scripts/feedback.py finish --out runs/live-01
```

## Repository layout

- `docs/`: 2-page Team One report ([TwinLitho_Report.pdf](docs/TwinLitho_Report.pdf), [report.tex](docs/report.tex)), figures and brand logo
- `src/mic3/`: hinge planner (`solver.py`), grid-aware and process-window planners (`advanced_solvers.py`), differentiable simulator (`torch_sim.py`), networks and training (`models.py`, `training.py`, `geometries.py`), feedback loop (`feedback.py`), false-positive budgets and bounds (`budget.py`, `exposure_bound.py`, `local_bound.py`, `dot_rescue.py`)
- `scripts/`: one script per experiment (see the Makefile targets above) and `make_report_figures.py`
- `results/`: per-layout and summary CSVs, v2.0 JSON pairs with recipes and maps, logs, controller and feedback traces
- `tests/`: unit and physics checks (exact agreement of the PyTorch simulator with both upstream models, adjoint tests, bound sanity, split disjointness)
- `notebooks/reproduce.ipynb`: plans one layout live and prints the headline numbers from `results/`
