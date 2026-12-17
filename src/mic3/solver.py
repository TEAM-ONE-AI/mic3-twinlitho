"""Bounded inverse planning. Only the nominal forward model enters this module."""
import numpy as np
from scipy.optimize import minimize

MARGIN = 0.035

def objective(target, forward, adjoint, margin=MARGIN):
    sign = 2.0 * target - 1.0
    p = target.mean()
    weight = 0.5 / np.where(target, p, 1 - p)

    def loss(x):
        violation = np.maximum(0, margin - sign * (forward(x.reshape(target.shape)) - 1))
        grad = adjoint(-weight * sign * violation)
        return 0.5 * np.sum(weight * violation**2), grad.ravel()

    return loss


def plan(target, forward, adjoint, margin=MARGIN):
    fit = minimize(objective(target, forward, adjoint, margin), (1.6 * target).ravel(),
                   method="L-BFGS-B", jac=True, bounds=[(0., 4.)] * target.size,
                   options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-6})
    if fit.status not in (0, 1):
        raise RuntimeError(fit.message)
    dose = fit.x.reshape(target.shape)
    assert np.isfinite(dose).all() and dose.min() >= 0 and dose.max() <= 4
    return dose, dict(steps=fit.nit, loss=float(fit.fun), stop=fit.message)
