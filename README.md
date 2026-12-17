# TwinLitho · MIC 3.21

See [the report](REPORT.md) for all three original splits, the separate v2.0 reproduction and a live LLM-guided development trial.

## Reproduce

From the repository root on Linux with Git, Make, uv, Python 3.12 and Node.js (tested with 24.24.0), run

```sh
make setup && make test && make eval && make replay
```

Setup fetches [Kenan Elibol's TwinLitho](https://github.com/KenanElibol/TwinLitho) at revision a38f81a28e0f599bdeae4a293a512353fcd6b4f6. It installs the pinned Python dependencies into .venv. The original notebook cells execute headlessly under runs/official. Full evaluation regenerates results/ and checks the four JSON pairs against evaluatePair from the pinned challenge.html locally. No credentials, hardware connection or external submission are required. Timings and optimizer termination may vary by platform.

- results/benchmark.csv and summary.csv cover the original protocol. results/original/ contains raw maps and figures. Error is developed minus target.
- Each results/v2/{lines,dots,rings,bowtie}/ directory contains the matching inverse.json and drive.json files for the [portal](https://kenanelibol.github.io/TwinLitho/challenge.html), a forward re-import, virtual recipe and map panels. Use both files from one directory per entry.
- results/controller.jsonl records a development session. make replay checks that sequence against fresh simulations. It does not call an LLM.

## Live controller

Give a tool-using LLM the goal of maximizing delivered IoU on the development ring in at most three virtual trials. It can only choose reference, hinge with a margin between 0.005 and 0.15, or accept. Have it use a fresh output directory and review the returned JSON before each next action.

```sh
export PYTHONPATH=$PWD/data/vendor/TwinLitho OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/controller.py reference --out runs/live-01 --reason "Measure the starting point"
```

Use the same directory for subsequent calls. Supply --margin only for hinge. End with accept to save the best observed drive plan as selected.json. This development tool fixes the geometry and all instrument parameters. Keep its observations separate from test evaluation.
