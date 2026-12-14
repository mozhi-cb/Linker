"""Linker: a tiny, multi-language CPU neural-network library prototype."""
from .linkm import LinkmError, read_linkm, write_linkm
from .nn import Linear, ReLU, Sequential
from .optim import SGD
from .tensor import Tensor, cross_entropy, mse
from .text import CharVocab, next_char_windows, one_hot_row

__version__ = "0.4.0"

__all__ = [
    "Tensor", "mse", "cross_entropy", "Linear", "ReLU", "Sequential", "SGD",
    "CharVocab", "next_char_windows", "one_hot_row",
    "write_linkm", "read_linkm", "LinkmError",
    "__version__",
]
