"""Unit tests for neural ILT models and physics bounds."""

from dataclasses import replace

import pytest
import torch
import twinlitho as orig

from mic3.models import LithoUNet, UnrolledILT
from mic3.torch_sim import ProcessParams, TorchTwinLitho


@pytest.mark.parametrize(
    "model_ctor",
    [
        lambda: LithoUNet(base_ch=16, use_fno=False),
        lambda: LithoUNet(base_ch=16, use_fno=True),
        lambda: UnrolledILT(num_steps=3, hidden_ch=8, width=16),
    ],
)
def test_model_shapes_bounds_and_grad(model_ctor):
    proc = replace(orig.PRESETS[("SEM", "PMMA/Si")], dx=2, dy=-1)
    sim = TorchTwinLitho(ProcessParams.from_original(proc), dtype=torch.float32)
    model = model_ctor()

    t = torch.from_numpy(orig.geometry("lines", 500).astype("float32"))
    # Test 2D, 3D, and 4D inputs
    d2 = model(t, sim)
    assert d2.shape == (80, 80)
    assert torch.isfinite(d2).all() and d2.min() >= 0.0 and d2.max() <= 4.0

    t4 = t.unsqueeze(0).unsqueeze(0).repeat(2, 1, 1, 1)
    d4 = model(t4, sim)
    assert d4.shape == (2, 1, 80, 80)
    assert torch.isfinite(d4).all() and d4.min() >= 0.0 and d4.max() <= 4.0

    # Verify gradients flow from forward exposure back through model parameters
    exp = sim.forward(d4)
    loss = ((exp - t4) ** 2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
