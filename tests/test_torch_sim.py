"""Rigorous numerical agreement and physics sanity tests for TorchTwinLitho."""

from dataclasses import replace

import numpy as np
import pytest
import torch
import twinlitho as orig
import twinlitho_workflows as v2

from mic3.geometries import (
    FRESH_BOWTIE_SEEDS,
    FRESH_HELDOUT_SEEDS,
    FRESH_UNSEEN_FAMILIES,
    FRESH_UNSEEN_SEEDS,
    INDIST_FAMILIES,
    OFFICIAL_BOWTIE_SEEDS,
    OFFICIAL_HELDOUT_SEEDS,
    OFFICIAL_TRAIN_SEEDS,
    TRAIN_SYNTH_SEEDS,
    VAL_INDIST_SEEDS,
    VAL_UNSEEN_FAMILIES,
    VAL_UNSEEN_SEEDS,
    novel_geometry,
)
from mic3.torch_sim import (
    ProcessEnsembleSim,
    ProcessParams,
    TorchTwinLitho,
    batched_variable_forward,
    build_symmetric_process_window,
    quantize_v2_dose_ste,
    v2_dwell_step,
)


@pytest.mark.parametrize("preset_key", list(orig.PRESETS.keys()))
@pytest.mark.parametrize("dx,dy,gain", [(0, 0, 1.0), (2, -1, 1.0), (-4, 3, 0.87), (4, 0, 1.13)])
def test_original_forward_and_adjoint_exact_match(preset_key, dx, dy, gain):
    proc = replace(orig.PRESETS[preset_key], dx=dx, dy=dy, gain=gain)
    ref = orig.TwinLitho(proc)
    sim64 = TorchTwinLitho(ProcessParams.from_original(proc), dtype=torch.float64)
    sim32 = TorchTwinLitho(ProcessParams.from_original(proc), dtype=torch.float32)

    rng = np.random.default_rng(1234)
    dose_np = rng.uniform(0.0, 4.0, size=(80, 80))
    sig_np = rng.normal(size=(80, 80))

    # Forward comparison
    exp_ref = ref.forward(dose_np)
    exp_t64 = sim64.forward(torch.from_numpy(dose_np)).numpy()
    exp_t32 = sim32.forward(torch.from_numpy(dose_np.astype(np.float32))).numpy()
    np.testing.assert_allclose(exp_t64, exp_ref, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(exp_t32, exp_ref, atol=2e-5, rtol=2e-5)

    # Adjoint comparison
    adj_ref = ref.adjoint(sig_np)
    adj_t64 = sim64.adjoint(torch.from_numpy(sig_np)).numpy()
    np.testing.assert_allclose(adj_t64, adj_ref, atol=1e-13, rtol=1e-13)

    # Autograd gradient == analytical adjoint
    d_var = torch.from_numpy(dose_np).requires_grad_(True)
    s_t = torch.from_numpy(sig_np)
    val = (sim64.forward(d_var) * s_t).sum()
    val.backward()
    np.testing.assert_allclose(d_var.grad.numpy(), adj_ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize(
    "mode,material",
    [("SEM", "PMMA/Si"), ("SEM", "HSQ/Si"), ("STEM", "PMMA/Si"), ("STEM", "HSQ/Si")],
)
def test_v2_forward_exact_match(mode, material):
    settings = v2.Settings.preset(mode=mode, material=material, family="rings", seed=2026)
    ref = v2.Model(settings)
    sim64 = TorchTwinLitho(ProcessParams.from_v2(settings), dtype=torch.float64)

    rng = np.random.default_rng(77)
    dose_np = rng.uniform(0.0, 4.0, size=(80, 80))
    exp_ref = ref.forward(dose_np)
    exp_t64 = sim64.forward(torch.from_numpy(dose_np)).numpy()
    np.testing.assert_allclose(exp_t64, exp_ref, atol=1e-13, rtol=1e-13)


def test_impulse_sign_and_axis_orientation():
    """Known-answer synthetic recovery: single impulse shifts by (+dx, +dy) and scales by gain."""
    proc = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=3, dy=-2, gain=1.25)
    sim = TorchTwinLitho(ProcessParams.from_original(proc), dtype=torch.float64)
    impulse = torch.zeros((80, 80), dtype=torch.float64)
    y0, x0 = 40, 35
    impulse[y0, x0] = 1.0
    exposure = sim.forward(impulse).numpy()

    # Peak must appear at (y0 + dy, x0 + dx) = (38, 38)
    py, px = np.unravel_index(np.argmax(exposure), exposure.shape)
    assert (py, px) == (y0 + proc.dy, x0 + proc.dx)
    # Interior total exposure must be slightly less than gain due to broad halo boundary clipping
    assert 0.85 * proc.gain < exposure.sum() <= proc.gain + 1e-12


def test_process_ensemble_and_batched_variable_match():
    base = ProcessParams.from_original(replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1))
    procs, weights = build_symmetric_process_window(base, drift_radius=1)
    assert np.isclose(sum(weights), 1.0)

    ens = ProcessEnsembleSim(procs, weights, dtype=torch.float64)
    rng = np.random.default_rng(99)
    doses = rng.uniform(0.0, 4.0, size=(3, 1, 80, 80))
    out_ens = ens(torch.from_numpy(doses)).numpy()

    for m_idx, p in enumerate(procs):
        ref = orig.TwinLitho(
            orig.Process(
                pitch=p.pitch,
                core=p.core,
                halo=p.halo,
                fraction=p.fraction,
                gain=p.gain,
                contrast=p.contrast,
                dx=p.dx,
                dy=p.dy,
                cap=p.cap,
            )
        )
        for b in range(3):
            np.testing.assert_allclose(out_ens[b, m_idx], ref.forward(doses[b, 0]), atol=1e-13, rtol=1e-13)

    # Also test batched_variable_forward with distinct process per batch element
    sub_procs = procs[:3]
    out_var = batched_variable_forward(torch.from_numpy(doses), sub_procs).numpy()
    for b in range(3):
        np.testing.assert_allclose(out_var[b, 0], out_ens[b, b], atol=1e-13, rtol=1e-13)


def test_v2_quantization_ste_exact_match():
    settings = v2.Settings.preset(family="rings", seed=2026)
    inst = v2.Instrument()
    step, lo, hi = v2_dwell_step(
        threshold_uC_cm2=settings.threshold_uC_cm2,
        current_pA=inst.current,
        tick_us=inst.tick,
        min_us=inst.min,
        max_us=inst.max,
    )
    rng = np.random.default_rng(2026)
    # Avoid exact half-integer tie boundary for floating-point rounding stability
    dose_np = rng.uniform(0.0, 4.0, size=(80, 80))
    dose_np[0, 0] = 0.0
    dose_np[0, 1] = 4.0
    dose_np[0, 2] = 0.01  # below half-tick -> skipped

    rec = v2.recipe(dose_np, settings, inst)
    delivered_ref = np.asarray(rec["delivered_dose"], dtype=np.float64)

    dose_t = torch.from_numpy(dose_np).requires_grad_(True)
    q = quantize_v2_dose_ste(dose_t, dose_step=step, lo_tick=lo, hi_tick=hi)
    np.testing.assert_allclose(q.detach().numpy(), delivered_ref, atol=1e-12, rtol=1e-12)

    # Verify straight-through gradient passes identity gradient
    q.sum().backward()
    np.testing.assert_allclose(dose_t.grad.numpy(), np.ones_like(dose_np), atol=1e-12)


def test_geometry_splits_disjoint_and_valid():
    seed_sets = [
        set(OFFICIAL_TRAIN_SEEDS),
        set(OFFICIAL_HELDOUT_SEEDS),
        set(OFFICIAL_BOWTIE_SEEDS),
        set(VAL_INDIST_SEEDS),
        set(VAL_UNSEEN_SEEDS),
        set(TRAIN_SYNTH_SEEDS),
        set(FRESH_HELDOUT_SEEDS),
        set(FRESH_BOWTIE_SEEDS),
        set(FRESH_UNSEEN_SEEDS),
    ]
    for i in range(len(seed_sets)):
        for j in range(i + 1, len(seed_sets)):
            assert seed_sets[i].isdisjoint(seed_sets[j]), f"Seed overlap between sets {i} and {j}"

    # Verify all novel geometry families generate valid non-empty binary 80x80 masks
    for fam in INDIST_FAMILIES + VAL_UNSEEN_FAMILIES + FRESH_UNSEEN_FAMILIES:
        m = novel_geometry(fam, 601)
        assert m.shape == (80, 80)
        assert set(np.unique(m)).issubset({0.0, 1.0})
        assert m.sum() >= 16
