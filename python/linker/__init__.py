"""Linker: a tiny, multi-language CPU neural-network library prototype."""
from .nn import Linear, ReLU, Sequential
from .optim import SGD
from .tensor import Tensor, mse

__version__ = "0.4.0"

__all__ = ["Tensor", "mse", "Linear", "ReLU", "Sequential", "SGD", "__version__"]
