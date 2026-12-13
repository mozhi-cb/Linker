"""Neural-network building blocks for Linker's Python CPU backend."""
import random

from .tensor import Tensor


class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.zero_grad()


class Linear(Module):
    """Fully connected layer: y = x @ weight + bias."""

    def __init__(self, in_features: int, out_features: int, seed: int = 0):
        if in_features < 1 or out_features < 1:
            raise ValueError("layer dimensions must be positive")
        rng = random.Random(seed)
        scale = (2.0 / in_features) ** 0.5
        self.weight = Tensor(
            [[rng.uniform(-scale, scale) for _ in range(out_features)] for _ in range(in_features)],
            requires_grad=True,
        )
        self.bias = Tensor([[0.0] * out_features], requires_grad=True)

    def __call__(self, inputs: Tensor) -> Tensor:
        if len(inputs.shape) != 2 or inputs.shape[1] != self.weight.shape[0]:
            raise ValueError(
                f"Linear expected input shape (batch, {self.weight.shape[0]}), got {inputs.shape}"
            )
        return inputs @ self.weight + self.bias

    def parameters(self):
        return [self.weight, self.bias]


class ReLU(Module):
    def __call__(self, inputs: Tensor) -> Tensor:
        return inputs.relu()


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def __call__(self, inputs: Tensor) -> Tensor:
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

    def parameters(self):
        result = []
        for layer in self.layers:
            result.extend(layer.parameters())
        return result
