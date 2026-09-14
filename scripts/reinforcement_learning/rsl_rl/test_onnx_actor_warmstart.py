import unittest
from pathlib import Path

import torch
import torch.nn as nn
from onnx.reference import ReferenceEvaluator

from onnx_actor_warmstart import (
    load_onnx_gemm_parameters,
    validate_onnx_actor_parameters,
    warmstart_actor_mlp,
)


POLICY_PATH = Path(__file__).resolve().parents[3] / "pretrained" / "s10" / "policy.onnx"


def build_mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 16),
    )


class TestOnnxActorWarmstart(unittest.TestCase):
    def test_real_policy_matches_onnx_reference(self):
        actor = build_mlp(57)
        warmstart_actor_mlp(POLICY_PATH, actor)
        observation = torch.zeros(1, 57)
        onnx_actions = ReferenceEvaluator(str(POLICY_PATH)).run(None, {"obs": observation.numpy()})[0]
        torch.testing.assert_close(actor(observation), torch.from_numpy(onnx_actions), atol=1.0e-5, rtol=1.0e-5)

    def test_real_policy_is_identical_without_expansion(self):
        parameters = load_onnx_gemm_parameters(POLICY_PATH)
        expected_actor = build_mlp(57)
        for layer, (weight, bias) in zip(
            (module for module in expected_actor if isinstance(module, nn.Linear)), parameters, strict=True
        ):
            layer.weight.data.copy_(weight)
            layer.bias.data.copy_(bias)

        warmstarted_actor = build_mlp(57)
        warmstart_actor_mlp(POLICY_PATH, warmstarted_actor)
        observation = torch.randn(32, 57)
        torch.testing.assert_close(
            warmstarted_actor(observation), expected_actor(observation), atol=1.0e-6, rtol=1.0e-6
        )

    def test_real_policy_is_functionally_identical_after_expansion(self):
        parameters = load_onnx_gemm_parameters(POLICY_PATH)
        old_actor = build_mlp(57)
        for layer, (weight, bias) in zip(
            (module for module in old_actor if isinstance(module, nn.Linear)), parameters, strict=True
        ):
            layer.weight.data.copy_(weight)
            layer.bias.data.copy_(bias)

        new_actor = build_mlp(174)
        warmstart_actor_mlp(POLICY_PATH, new_actor)
        proprioception = torch.randn(32, 57)
        arbitrary_heightmap = torch.randn(32, 117) * 100.0
        torch.testing.assert_close(
            new_actor(torch.cat((proprioception, arbitrary_heightmap), dim=-1)),
            old_actor(proprioception),
            atol=1.0e-6,
            rtol=1.0e-6,
        )
        first_layer = next(module for module in new_actor if isinstance(module, nn.Linear))
        self.assertEqual(torch.count_nonzero(first_layer.weight[:, 57:]).item(), 0)

    def test_bad_layer_count_and_shape_fail_clearly(self):
        parameters = load_onnx_gemm_parameters(POLICY_PATH)
        with self.assertRaisesRegex(ValueError, "Expected 4 actor layers"):
            validate_onnx_actor_parameters(parameters[:-1])
        wrong_shape = list(parameters)
        wrong_shape[0] = (wrong_shape[0][0][:, :-1], wrong_shape[0][1])
        with self.assertRaisesRegex(ValueError, "Actor layer 0 expected"):
            validate_onnx_actor_parameters(wrong_shape)
        with self.assertRaisesRegex(ValueError, "Target actor must contain 4 Linear layers"):
            warmstart_actor_mlp(POLICY_PATH, nn.Sequential(nn.Linear(174, 16)))
        with self.assertRaisesRegex(ValueError, "input width must be at least 57"):
            warmstart_actor_mlp(POLICY_PATH, build_mlp(56))


if __name__ == "__main__":
    unittest.main()
