"""Validate the frozen 57D/16D official behavior-retention dataset."""

import hashlib
import sys
from pathlib import Path

import torch

from onnx_actor_warmstart import warmstart_actor_mlp
from s10_flat_eval import RETENTION_CASES, command_cases


def main(dataset_path, actor_path):
    dataset_path = Path(dataset_path)
    actor_path = Path(actor_path)
    data = torch.load(dataset_path, weights_only=True)
    observations, actions = data["observations"], data["actions"]
    metadata = data["metadata"]
    assert observations.ndim == 2 and observations.shape[1] == 57
    assert actions.shape == (len(observations), 16)
    assert torch.isfinite(observations).all() and torch.isfinite(actions).all()
    assert not observations.requires_grad and not actions.requires_grad
    assert metadata["cases"] == list(RETENTION_CASES)
    assert all(metadata["sample_counts"][name] > 0 for name in RETENTION_CASES)
    assert metadata["source_sha256"] == hashlib.sha256(actor_path.read_bytes()).hexdigest()

    actor = torch.nn.Sequential(
        torch.nn.Linear(57, 512),
        torch.nn.ELU(),
        torch.nn.Linear(512, 256),
        torch.nn.ELU(),
        torch.nn.Linear(256, 128),
        torch.nn.ELU(),
        torch.nn.Linear(128, 16),
    ).eval()
    warmstart_actor_mlp(actor_path, actor)
    with torch.inference_mode():
        reproduced = torch.cat([actor(batch) for batch in observations.split(512)])
    max_action_error = float((reproduced - actions).abs().max())
    print(f"CPU/GPU official-action reproduction max error: {max_action_error:.9g}")
    assert max_action_error <= 1.0e-5

    cases = command_cases()
    for case_id in data["case_ids"].unique().tolist():
        name, command = cases[case_id]
        assert name in RETENTION_CASES
        mask = data["case_ids"] == case_id
        expected = torch.tensor(command).expand(mask.sum(), -1)
        torch.testing.assert_close(observations[mask, 6:9], expected, atol=0, rtol=0)
    print(
        f"Reference dataset check passed: {len(observations)} samples, "
        f"max official-action error {max_action_error:.3g}."
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
