"""Warm-start an RSL-RL 5.x actor MLP from a baseline ONNX actor."""

from pathlib import Path

import onnx
import torch
import torch.nn as nn
from onnx import helper, numpy_helper


OLD_LAYER_SHAPES = ((512, 57), (256, 512), (128, 256), (16, 128))


def load_onnx_gemm_parameters(path: str | Path) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Read effective PyTorch-format weights and biases from the four ONNX Gemm nodes."""
    model = onnx.load(str(path))
    initializers = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    gemm_nodes = [node for node in model.graph.node if node.op_type == "Gemm"]
    if len(gemm_nodes) != 4:
        raise ValueError(f"Expected exactly 4 Gemm layers in ONNX actor, found {len(gemm_nodes)}.")

    parameters = []
    for index, node in enumerate(gemm_nodes):
        if len(node.input) < 3 or node.input[1] not in initializers or node.input[2] not in initializers:
            raise ValueError(f"Gemm layer {index} must use initializer weight and bias inputs.")
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        if attrs.get("transA", 0):
            raise ValueError(f"Gemm layer {index} uses unsupported transA=1.")
        weight = initializers[node.input[1]]
        if not attrs.get("transB", 0):
            weight = weight.T
        weight = torch.from_numpy(weight.copy()) * float(attrs.get("alpha", 1.0))
        bias = torch.from_numpy(initializers[node.input[2]].copy()).reshape(-1) * float(attrs.get("beta", 1.0))
        parameters.append((weight, bias))

    validate_onnx_actor_parameters(parameters)
    return parameters


def validate_onnx_actor_parameters(parameters: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    if len(parameters) != len(OLD_LAYER_SHAPES):
        raise ValueError(f"Expected 4 actor layers, found {len(parameters)}.")
    for index, ((weight, bias), expected) in enumerate(zip(parameters, OLD_LAYER_SHAPES, strict=True)):
        if tuple(weight.shape) != expected or tuple(bias.shape) != (expected[0],):
            raise ValueError(
                f"Actor layer {index} expected weight/bias {expected}/{(expected[0],)}, "
                f"got {tuple(weight.shape)}/{tuple(bias.shape)}."
            )


def warmstart_actor_mlp(path: str | Path, target_mlp: nn.Module) -> None:
    """Copy the 57-D ONNX actor into a 57-D or expanded RSL-RL MLP."""
    parameters = load_onnx_gemm_parameters(path)
    layers = [module for module in target_mlp.modules() if isinstance(module, nn.Linear)]
    if len(layers) != len(OLD_LAYER_SHAPES):
        raise ValueError(f"Target actor must contain 4 Linear layers, found {len(layers)}.")
    input_dim = layers[0].in_features
    if input_dim < OLD_LAYER_SHAPES[0][1]:
        raise ValueError(f"Target actor input width must be at least 57, got {input_dim}.")
    target_shapes = ((512, input_dim), *OLD_LAYER_SHAPES[1:])
    for index, (layer, expected) in enumerate(zip(layers, target_shapes, strict=True)):
        if tuple(layer.weight.shape) != expected or tuple(layer.bias.shape) != (expected[0],):
            raise ValueError(
                f"Target actor layer {index} expected weight/bias {expected}/{(expected[0],)}, "
                f"got {tuple(layer.weight.shape)}/{tuple(layer.bias.shape)}."
            )

    with torch.no_grad():
        for index, (layer, (weight, bias)) in enumerate(zip(layers, parameters, strict=True)):
            if index == 0:
                layer.weight.zero_()
                layer.weight[:, :57].copy_(weight.to(device=layer.weight.device, dtype=layer.weight.dtype))
            else:
                layer.weight.copy_(weight.to(device=layer.weight.device, dtype=layer.weight.dtype))
            layer.bias.copy_(bias.to(device=layer.bias.device, dtype=layer.bias.dtype))
