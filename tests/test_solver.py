import numpy as np
import twinlitho_workflows as w
from mic3.solver import objective
from scripts.v2 import adjoint


def test_hinge_directional_derivative():
    # Development-only case exercises a nonzero translation with a nonunit gain.
    model = w.Model(w.Settings(seed=42, gain=0.95))
    loss = objective(w.layout("rings", 42), model.forward, adjoint(model))
    rng = np.random.default_rng(42)
    x = rng.uniform(.25, 2., w.N**2)
    v = rng.normal(size=x.size)
    h = 1e-6
    numerical = (loss(x + h*v)[0] - loss(x - h*v)[0]) / (2*h)
    np.testing.assert_allclose(loss(x)[1] @ v, numerical, rtol=1e-6)
