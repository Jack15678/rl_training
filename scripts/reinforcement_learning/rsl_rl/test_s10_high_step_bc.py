"""Causal data/split/recovery filtering and actual actor supervised-gradient check."""
from pathlib import Path
import tempfile
import numpy as np
import torch
from s10_high_step_bc import read_data, actor, loss

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)/"data.npz"
    x = np.zeros((7, 3, 174), np.float32)
    y = np.ones((7, 3, 16), np.float32)
    x[1:, :, 41:57] = y[:-1]
    expert = np.ones((7, 3), bool)
    expert[0, 0] = False  # Actual student prefix must never be a supervised label.
    np.savez(path, observation=x, action=y, valid=np.ones((7,3),bool), expert=expert,
        terminated=np.zeros((7,3),bool), elapsed=np.tile(np.arange(7)[:,None],(1,3)),
        success=np.array([True,True,False]), entry_case=np.array([0,7,0]), entry_scale=1., student_prefix_s=np.array([.02,0,0]))
    (observations, actions, stage, validation), manifest = read_data([path])
    assert len(observations) == 13 and validation.sum() == 7
    assert manifest[2]["accepted_samples"] == 0
    tail_data, _ = read_data([path], recovery_tail_only=True)
    assert len(tail_data[0]) == 7 and tail_data[3].all()
    model = actor()
    before = model[0].weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    observations[:,57:] = 1.
    loss(model(observations), actions).backward()
    assert model[0].weight.grad[:,57:].abs().sum() > 0
    optimizer.step()
    assert (before[:,57:]-model[0].weight[:,57:]).abs().sum() > 0
    x[1,0,41] = 2.
    with np.load(path) as z:
        data = {k:z[k] for k in z.files}
    data["observation"] = x
    np.savez(path, **data)
    try:
        read_data([path])
        raise AssertionError("Misaligned history admitted")
    except AssertionError as error:
        assert "causal alignment" in str(error)
print("BC causal alignment, whole-entry split, failed recovery exclusion and 174D actor gradient: PASS")
