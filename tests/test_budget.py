from dataclasses import replace
from itertools import product

import numpy as np
import twinlitho as tl

from mic3.budget import budget_plans, counts
from mic3.dot_rescue import focal_plans, localized
from mic3.local_bound import combine, local_limits, territories


def test_allocation_matches_enumeration():
    local = np.array([[0, 0, 3, 5], [1, 3, 3, 4], [0, 1, 1, 1]])
    brute = [max(sum(local[j,k] for j,k in enumerate(alloc))
                 for alloc in product(range(4), repeat=3) if sum(alloc) <= budget)
             for budget in range(4)]
    np.testing.assert_array_equal(combine(local, 3), brute)


def test_dual_with_clustered_exceptions_and_cropped_drift():
    # Exhaust all 512 binary 3x3 writing patterns in a larger field.
    p = tl.Process(core=.42, gain=1., fraction=.05, dx=2, dy=-1)
    b = replace(p, core=.51, gain=.88, dx=1)
    a, sim = tl.TwinLitho(p), tl.TwinLitho(b)
    t = np.zeros((10, 10))
    t[2:4, 2] = 1.
    t[3, 5:7] = 1.
    table = local_limits(t, p, b, 12, tighten=True)
    assert (np.diff(table, axis=1) >= 0).all()
    regions = territories(t)
    observed = set()
    for vals in product((0., 4.), repeat=9):
        d = np.zeros_like(t)
        d[3:6, 1:4] = np.reshape(vals, (3,3))
        nominal = a.forward(d) >= 1
        shifted = sim.forward(d) >= 1
        for j, row in enumerate(table, start=1):
            area = regions == j
            k = int((nominal & area & (t == 0)).sum())
            hits = int((shifted & area & (t > 0)).sum())
            if k <= 12:
                observed.add((k, hits))
                assert hits <= row[k]
    assert any(k > 0 and hits > 0 for k, hits in observed)


def test_budget_anchors_and_prior_are_nested():
    p = tl.Process()
    t = tl.geometry("dots", 54001)
    budgets = [0, 3, 10, 100]
    choices = budget_plans(t, p, 1.6*t, 4*t, budgets)
    assert np.all(np.diff([r[1] for r in choices]) >= -1e-10)
    for k, (d, _, _) in zip(budgets, choices, strict=True):
        assert d.min() >= 0 and d.max() <= 4.
        assert counts(tl.TwinLitho(p).forward(d), t)[1] <= k


def test_one_dot_lp_and_monotone_additions():
    p = tl.Process(dx=2, dy=-1)
    model = tl.TwinLitho(p)
    d = np.zeros((80,80))
    d[36:46,33:43] = 2.
    t = (model.forward(d)>=1).astype(float)
    assert t.sum() > 0
    for solve in (localized, focal_plans):
        budgets = [0, 3, 12]
        for k, dose in zip(budgets, solve(t,p,d,budgets), strict=True):
            tp, fp = counts(model.forward(dose), t)
            assert tp == t.sum() and fp <= k and dose.min() >= 0 and dose.max() <= p.cap


def test_floor_selection_requires_a_feasible_nominal_plan():
    import pytest
    from scripts.nominal_floor import select

    candidates = [dict(nominal=.949, prior_iou=.99),
                  dict(nominal=.951, prior_iou=.65),
                  dict(nominal=.97, prior_iou=.65)]
    assert select(candidates, .95) == 2
    assert select(candidates, .94) == 0
    with pytest.raises(ValueError):
        select(candidates, .98)
