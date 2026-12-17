from dataclasses import replace

import numpy as np
import pytest
import twinlitho_workflows as w

from mic3.advanced_solvers import discrete_coordinate_polish_v2
from mic3.feedback import estimate, fixed_action, trial
from mic3.torch_sim import ProcessParams


def test_recover_process_from_known_noisy_exposure():
    s = w.Settings.preset(family="rings", seed=62010)
    true = replace(s, dx=-1, dy=1, gain=.925, core=1.28)
    rng = np.random.default_rng(42)
    d = 2 * w.layout(s.family, s.seed)
    fit = estimate(s, d, w.Model(true).forward(d) + rng.normal(0, .01, d.shape))
    assert (fit.dx, fit.dy) == (-1, 1)
    assert fit.gain == pytest.approx(true.gain, abs=.002)
    assert fit.core == pytest.approx(true.core, abs=.01)


def test_same_three_trial_budget():
    with pytest.raises(ValueError):
        trial(0, "qao")
    assert fixed_action([{"iou": 1.0}]) == "accept"
    assert [fixed_action([{"iou": .1}] * i) for i in (1, 2, 3)] == ["qao", "narrow", "accept"]


def test_guard_keeps_fragile_pixels_and_prunes_safe_shots():
    s = w.Settings.preset(family="dots", seed=61001)
    m = w.Model(s)
    dose = np.zeros((80, 80))
    dose[20:60, 20:60] = 8 * (2/15)
    dose[20:60:2, 20:60:2] = 3 * (2/15)
    dose[30:50, 30:50] = 12 * (2/15)
    dose[40, 40] = 2/15
    before = m.forward(dose)
    target = w.develop(before)
    assert ((before >= 1) & (before < 1/.99)).any()
    after, info = discrete_coordinate_polish_v2(
        target, dose, ProcessParams.from_v2(s), dose_step=2/15, max_passes=0)
    # The long-range halo reaches fragile pixels from every low-tick shot.
    assert info["pruned_shots"] == 0
    e = m.forward(after)
    fg = target > 0
    assert np.all(e[fg] >= np.minimum(before[fg], 1/.99) - 1e-12)
    np.testing.assert_array_equal(w.develop(e), target)


def test_safe_shot_is_pruned():
    s = w.Settings.preset(family="lines", seed=61002)
    dose = np.full((80, 80), 4.)
    dose[40, 40] = 2/15
    target = w.develop(w.Model(s).forward(dose))
    after, info = discrete_coordinate_polish_v2(
        target, dose, ProcessParams.from_v2(s), dose_step=2/15, max_passes=0)
    assert info["pruned_shots"] == 1 and after[40, 40] == 0
    np.testing.assert_array_equal(w.develop(w.Model(s).forward(after)), target)
