SHELL := /bin/bash
.SHELLFLAGS := -eo pipefail -c
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
UPSTREAM := data/vendor/TwinLitho
REV := a38f81a28e0f599bdeae4a293a512353fcd6b4f6
PY := .venv/bin/python
export PYTHONPATH := $(CURDIR)/$(UPSTREAM)
export MLFLOW_EXPERIMENT_NAME ?= mic3-twinlitho
export MLFLOW_TRACKING_URI ?= http://127.0.0.1:5000
export MLFLOW_DISABLE_AGENT_HINT := 1
export MPLBACKEND := Agg
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: setup test baseline eval replay qao check-portal feedback robustness bounds learned rescore figures report verify

## Environment: pinned upstream simulator + Python 3.12 venv (CPU torch by default)
setup:
	if [ ! -d $(UPSTREAM)/.git ]; then git clone https://github.com/KenanElibol/TwinLitho.git $(UPSTREAM) && git -C $(UPSTREAM) checkout --detach $(REV); fi
	test "$$(git -C $(UPSTREAM) rev-parse HEAD)" = "$(REV)"
	git -C $(UPSTREAM) diff --exit-code HEAD
	test -x $(PY) || uv venv --python 3.12
	uv pip install --python $(PY) --no-deps --default-index $(TORCH_INDEX) 'torch==2.11.0'
	uv pip install --python $(PY) -r requirements.txt -e '.[dev,ml]'
	node --version

test:
	.venv/bin/pytest -q

## Original three-split benchmark and the v2.0 reproduction (balanced hinge)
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

## v2.0 quantization-aware planning (official seed 2026 + 40 fresh layouts), portal checks
qao:
	$(PY) scripts/eval_v2_qao.py
	node scripts/verify_v2_dir.cjs results/v2_qao > results/v2_qao/portal.jsonl
	node scripts/verify_v2_dir.cjs results/v2_qao_pruned > results/v2_qao_pruned/portal.jsonl
	$(PY) scripts/check_delivery.py --write

check-portal:
	node scripts/verify_v2_dir.cjs results/v2_qao
	node scripts/verify_v2_dir.cjs results/v2_qao_pruned
	$(PY) scripts/check_delivery.py

## Closed-loop virtual feedback: replay the recorded LLM decisions and the fixed rule
feedback:
	$(PY) scripts/feedback.py replay --out runs/feedback-replay

## Open-loop robustness on fresh layouts and shifts (CPU, about 1 h each)
robustness:
	$(PY) scripts/paired.py
	$(PY) scripts/paired_uncertainty.py
	$(PY) scripts/budget_sweep.py
	$(PY) scripts/budget_summary.py
	$(PY) scripts/nominal_floor.py

## Finite-grid upper bounds and feasible witnesses for sparse dots
bounds:
	$(PY) scripts/conditional_bound.py
	$(PY) scripts/verify_dot_bound.py
	$(PY) scripts/dot_frontier.py
	$(PY) scripts/focal_sweep.py

## Learned planners: data, 16 models (GPU), full evaluation (GPU), CPU rescoring
learned:
	$(PY) scripts/gen_supervised_data.py
	$(PY) scripts/train_suite.py all
	$(PY) scripts/eval_comprehensive.py
	$(PY) scripts/exp_dose_pareto.py

rescore:
	$(PY) scripts/rescore.py

## Report figures and PDF (needs lualatex with Geist, Geist Mono and Newsreader fonts)
figures:
	$(PY) scripts/make_report_figures.py

report: figures
	cd docs && for i in 1 2; do lualatex -interaction=nonstopmode -jobname=TwinLitho_Report report.tex >/dev/null; done
	rm -f docs/TwinLitho_Report.{aux,log,out}

## Fast end-to-end check of stored artefacts (no training, no GPU)
verify: test check-portal replay feedback
