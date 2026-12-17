from dataclasses import replace
import numpy as np
import pytest
import twinlitho as tl

from mic3.exposure_bound import upper_exposure


@pytest.mark.parametrize("dx,dy", [(-4, 3), (0, 0), (2, -1), (6, -6)])
def test_random_legal_doses_include_field_edges(dx, dy):
    rng = np.random.default_rng(832)
    p = tl.Process(dx=2, dy=-1)
    b = replace(p, dx=dx, dy=dy, gain=.88, core=1.28)
    for d in [rng.uniform(0, 2.2, (80, 80)), np.full((80, 80), 4.), 4.*(rng.random((80, 80)) < .24)]:
        t = tl.TwinLitho(p).forward(d) >= 1
        assert np.all(tl.TwinLitho(b).forward(d) <= upper_exposure(t, p, b))


def test_same_kernel_uniform_gain_limit():
    p = tl.Process()
    b = replace(p, gain=.88)
    t = np.zeros((80, 80))
    np.testing.assert_allclose(upper_exposure(t, p, b), .88, atol=2e-9, rtol=0)


def test_conditional_impossibility_on_development_dots():
    p = tl.Process(dx=2, dy=-1)
    b = replace(p, dx=0, dy=0, gain=.86, core=1.32)
    t = tl.geometry("dots", 51010)
    u = upper_exposure(t, p, b)
    assert u[t > 0].max() < .98
    # Without a nominal background constraint, cap dose can expose these dots.
    assert tl.TwinLitho(b).forward(4*np.ones_like(t))[t > 0].min() > 1


def test_reject_narrower_core():
    with pytest.raises(ValueError):
        upper_exposure(np.zeros((80, 80)), tl.Process(), tl.Process(core=.8))


def test_pure_translation_forces_misses_only_in_observed_background():
    from mic3.exposure_bound import impossible_pixels

    p = tl.Process(dx=2, dy=-1)
    b = replace(p, dx=0, dy=0)
    t = np.zeros((80, 80))
    t[30:34, 30:34] = 1
    t[0, 79] = 1  # corresponding nominal output outside the field
    missed = impossible_pixels(t, p, b, upper_exposure(t, p, b))
    assert missed.sum() == 10 and not missed[0, 79]
