from pathlib import Path

import pytest

from mic3.data import resolve_data_dir
from mic3.evals.run import run_smoke_eval
from mic3.provenance import ProvenanceRecord, export_markdown, log_provenance
from mic3.safety import DoseBudget, SafetyBounds, SafetyViolation


def test_safety_budget_blocks_over_dose_and_out_of_bounds():
    bounds = SafetyBounds(
        max_dose_per_step=10.0,
        total_dose_budget=15.0,
        param_limits={"defocus_nm": (-200.0, 200.0)},
    )
    budget = DoseBudget(bounds=bounds)
    assert budget.request_acquisition(8.0, {"defocus_nm": 25.0}) == 7.0

    with pytest.raises(SafetyViolation, match="outside safe bounds"):
        budget.request_acquisition(5.0, {"defocus_nm": 500.0})

    with pytest.raises(SafetyViolation, match="remaining budget"):
        budget.request_acquisition(8.0)


def test_provenance_roundtrip(tmp_path: Path):
    jsonl = tmp_path / "provenance.jsonl"
    md = tmp_path / "PROVENANCE.md"
    rec = ProvenanceRecord(
        question="Safe electron dose ceiling for MOF imaging",
        citation="Example et al. (2025)",
        passage="Critical dose threshold observed at 20 e-/A^2.",
        conditions="300 kV STEM, room temperature",
        decision_changed="Set SafetyBounds.total_dose_budget=20.0",
    )
    log_provenance(rec, jsonl)
    export_markdown(jsonl, md)
    text = md.read_text(encoding="utf-8")
    assert "Example et al. (2025)" in text
    assert "total_dose_budget=20.0" in text


def test_resolve_data_dir_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MIC3_DATA_DIR", str(tmp_path))
    assert resolve_data_dir() == tmp_path.resolve()


def test_smoke_eval_deterministic():
    a = run_smoke_eval(seed=7, n_tasks=6)
    b = run_smoke_eval(seed=7, n_tasks=6)
    assert a == b
    assert a["unit"] == "nm"
