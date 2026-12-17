SHELL := /bin/bash
.SHELLFLAGS := -eo pipefail -c
UPSTREAM := data/vendor/TwinLitho
REV := a38f81a28e0f599bdeae4a293a512353fcd6b4f6
PY := .venv/bin/python
export PYTHONPATH := $(CURDIR)/$(UPSTREAM)
export MPLBACKEND := Agg
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: setup test baseline eval replay

setup:
	if [ ! -d $(UPSTREAM)/.git ]; then git clone https://github.com/KenanElibol/TwinLitho.git $(UPSTREAM) && git -C $(UPSTREAM) checkout --detach $(REV); fi
	test "$$(git -C $(UPSTREAM) rev-parse HEAD)" = "$(REV)"
	git -C $(UPSTREAM) diff --exit-code HEAD
	test -x $(PY) || uv venv --python 3.12
	uv pip install --python $(PY) -r requirements.txt -e '.[dev]'
	node --version

test:
	.venv/bin/pytest -q

baseline:
	mkdir -p results
	$(PY) scripts/baseline.py 2>&1 | tee results/baseline.log

eval: baseline
	$(PY) scripts/v2.py | tee results/v2.log
	node scripts/verify.cjs | tee results/portal.jsonl
	$(PY) scripts/benchmark.py | tee results/solver.log
	$(PY) scripts/maps.py
	cat results/summary.csv

replay:
	$(PY) scripts/replay.py
