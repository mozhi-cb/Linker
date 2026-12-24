"""Tiny 2-D eager-autograd tensor engine used by Linker's Python CPU backend."""
from __future__ import annotations

from math import prod
from numbers import Real
from typing import Callable, Sequence


def _flatten(value):
    if isinstance(value, Real):
        return (), [float(value)]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("tensor data must be a number or a non-empty rectangular list")
    child_shape, first = _flatten(value[0])
    flat = list(first)
    for item in value[1:]:
        shape, values = _flatten(item)
        if shape != child_shape:
            raise ValueError("tensor data must be rectangular")
        flat.extend(values)
    return (len(value),) + child_shape, flat


class Tensor:
    """A small eager tensor supporting autograd for 2-D CPU workloads."""

    def __init__(self, data, requires_grad: bool = False):
        self.shape, self.data = _flatten(data)
        self.requires_grad = bool(requires_grad)
        self.grad = [0.0] * len(self.data)
        self._prev: tuple[Tensor, ...] = ()
        self._backward: Callable[[], None] = lambda: None

    @classmethod
    def _result(cls, data: Sequence[float], shape: tuple[int, ...], parents=(), backward=None):
        out = object.__new__(cls)
        out.data = list(data)
        out.shape = shape
        out.requires_grad = any(parent.requires_grad for parent in parents)
        out.grad = [0.0] * len(out.data)
        out._prev = tuple(parents)
        out._backward = backward or (lambda: None)
        return out

    def item(self) -> float:
        if self.shape != ():
            raise ValueError("item() requires a scalar tensor")
        return self.data[0]

    def tolist(self):
        """Return nested Python lists (or a float for a scalar)."""
        if not self.shape:
            return self.data[0]

        def build(offset, dims):
            if len(dims) == 1:
                return self.data[offset:offset + dims[0]]
            stride = prod(dims[1:])
            return [build(offset + i * stride, dims[1:]) for i in range(dims[0])]

        return build(0, self.shape)

    def zero_grad(self):
        self.grad[:] = [0.0] * len(self.grad)

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        if self.shape == other.shape:
            mode = "same"
        elif other.shape == ():
            mode = "scalar"
        elif len(self.shape) == 2 and other.shape == (1, self.shape[1]):
            mode = "row"
        else:
            raise ValueError(f"cannot add tensor shapes {self.shape} and {other.shape}")

        if mode == "same":
            values = [a + b for a, b in zip(self.data, other.data)]
        elif mode == "scalar":
            values = [a + other.data[0] for a in self.data]
        else:
            cols = self.shape[1]
            values = [a + other.data[i % cols] for i, a in enumerate(self.data)]

        def backward():
            if self.requires_grad:
                for i, grad in enumerate(out.grad):
                    self.grad[i] += grad
            if other.requires_grad:
                if mode == "same":
                    for i, grad in enumerate(out.grad):
                        other.grad[i] += grad
                elif mode == "scalar":
                    other.grad[0] += sum(out.grad)
                else:
                    cols = self.shape[1]
                    for i, grad in enumerate(out.grad):
                        other.grad[i % cols] += grad

        out = Tensor._result(values, self.shape, (self, other), backward)
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        if self.shape == other.shape:
            values = [a * b for a, b in zip(self.data, other.data)]
        elif other.shape == ():
            values = [a * other.data[0] for a in self.data]
        else:
            raise ValueError(f"cannot multiply tensor shapes {self.shape} and {other.shape}")

        def backward():
            if self.requires_grad:
                if other.shape == ():
                    for i, grad in enumerate(out.grad):
                        self.grad[i] += grad * other.data[0]
                else:
                    for i, grad in enumerate(out.grad):
                        self.grad[i] += grad * other.data[i]
            if other.requires_grad:
                if other.shape == ():
                    other.grad[0] += sum(grad * self.data[i]
                                         for i, grad in enumerate(out.grad))
                else:
                    for i, grad in enumerate(out.grad):
                        other.grad[i] += grad * self.data[i]

        out = Tensor._result(values, self.shape, (self, other), backward)
        return out

    __rmul__ = __mul__

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError("matmul currently supports 2-D tensors only")
        rows, inner = self.shape
        inner_b, cols = other.shape
        if inner != inner_b:
            raise ValueError(f"matmul dimension mismatch: {self.shape} and {other.shape}")
        values = [0.0] * (rows * cols)
        for i in range(rows):
            for k in range(inner):
                left = self.data[i * inner + k]
                for j in range(cols):
                    values[i * cols + j] += left * other.data[k * cols + j]

        def backward():
            for i in range(rows):
                for k in range(inner):
                    for j in range(cols):
                        grad = out.grad[i * cols + j]
                        if self.requires_grad:
                            self.grad[i * inner + k] += grad * other.data[k * cols + j]
                        if other.requires_grad:
                            other.grad[k * cols + j] += self.data[i * inner + k] * grad

        out = Tensor._result(values, (rows, cols), (self, other), backward)
        return out

    def relu(self):
        values = [max(0.0, value) for value in self.data]

        def backward():
            if self.requires_grad:
                for i, value in enumerate(self.data):
                    if value > 0:
                        self.grad[i] += out.grad[i]

        out = Tensor._result(values, self.shape, (self,), backward)
        return out

    def transpose(self):
        """Rank-2 transpose with its own transpose as the adjoint."""
        if len(self.shape) != 2:
            raise ValueError(f"transpose supports 2-D tensors, got shape {self.shape}")
        rows, cols = self.shape
        values = [self.data[c * cols + r] for r in range(cols) for c in range(rows)]

        def backward():
            if self.requires_grad:
                for r in range(cols):
                    for c in range(rows):
                        self.grad[c * cols + r] += out.grad[r * rows + c]

        out = Tensor._result(values, (cols, rows), (self,), backward)
        return out

    def sum(self):
        """Reduce every element to a scalar tensor."""

        def backward():
            if self.requires_grad:
                for i in range(len(self.grad)):
                    self.grad[i] += out.grad[0]

        out = Tensor._result([sum(self.data)], (), (self,), backward)
        return out

    def argmax(self):
        """Index of the first maximum per row, returned as [groups, 1]
        (leading axes fold into batch rows, matching the native engine)."""
        if not self.shape:
            raise ValueError("argmax requires a non-scalar tensor")
        classes = self.shape[-1]
        groups = len(self.data) // classes
        picked = [0.0] * groups
        for group in range(groups):
            base = group * classes
            best = 0
            for col in range(1, classes):
                if self.data[base + col] > self.data[base + best]:
                    best = col
            picked[group] = float(best)
        return Tensor._result(picked, (groups, 1), ())

    def one_hot(self, classes: int):
        """Expand integer ids into unit rows along a new last axis (non-differentiable)."""
        if classes < 1:
            raise ValueError("one_hot requires a positive class count")
        for value in self.data:
            if value != float(int(value)) or value < 0 or value >= classes:
                raise ValueError("one_hot ids must be integer-valued and within [0, classes)")
        base_shape = self.shape
        rows = len(self.data)
        values = [0.0] * (rows * classes)
        for i, value in enumerate(self.data):
            values[i * classes + int(value)] = 1.0
        return Tensor._result(values, base_shape + (classes,), ())

    def clip_grad_norm(self, max_norm: float):
        """In-place global-norm gradient clipping; returns the pre-clip norm."""
        if max_norm < 0:
            raise ValueError("max_norm must be nonnegative")
        norm = (sum(g * g for g in self.grad)) ** 0.5
        if norm > max_norm and norm > 0.0:
            scale = max_norm / norm
            for i in range(len(self.grad)):
                self.grad[i] *= scale
        return norm

    def backward(self):
        """Accumulate gradients from this tensor (implicit sum for non-scalars)."""
        topo, visited = [], set()

        def visit(node):
            if node not in visited:
                visited.add(node)
                for parent in node._prev:
                    visit(parent)
                topo.append(node)

        visit(self)
        self.grad[:] = [1.0] * len(self.grad)
        for node in reversed(topo):
            node._backward()

    def __repr__(self):
        return f"Tensor(data={self.tolist()!r}, requires_grad={self.requires_grad})"


def _stable_softmax_rows(values, shape):
    """Row-wise softmax over the last axis of a 2-D tensor's flat values."""
    rows, cols = shape
    probs = [0.0] * (rows * cols)
    for row in range(rows):
        base = row * cols
        maximum = max(values[base:base + cols])
        exps = [pow(2.718281828459045, v - maximum) for v in values[base:base + cols]]
        total = sum(exps)
        for col, e in enumerate(exps):
            probs[base + col] = e / total
    return probs


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Mean cross-entropy over rows of logits against probability-row targets.

    ``targets`` must have the same shape as ``logits`` with each row a
    probability distribution (usually one-hot labels). Matches the native
    ``linker_tensor_cross_entropy`` semantics: the loss is averaged over
    the rows and the gradient w.r.t. each logit row is
    ``(softmax(row) - target(row)) / rows``.
    """
    from math import exp, log, isfinite

    if not isinstance(targets, Tensor):
        targets = Tensor(targets)
    if logits.shape != targets.shape or len(logits.shape) != 2:
        raise ValueError(f"cross entropy needs equal 2-D shapes: {logits.shape} and {targets.shape}")
    rows, cols = logits.shape
    for row in range(rows):
        base = row * cols
        total = sum(targets.data[base:base + cols])
        if abs(total - 1.0) > 1e-3:
            raise ValueError("cross entropy target rows must sum to one")
    probs = _stable_softmax_rows(logits.data, logits.shape)
    loss = 0.0
    for row in range(rows):
        base = row * cols
        maximum = max(logits.data[base:base + cols])
        sum_exp = sum(exp(v - maximum) for v in logits.data[base:base + cols])
        log_partition = maximum + log(sum_exp)
        for col in range(cols):
            loss += targets.data[base + col] * (log_partition - logits.data[base + col])
    loss /= rows
    if not isfinite(loss):
        raise ValueError("cross entropy produced a non-finite result")

    def backward():
        if logits.requires_grad:
            for i, (p, t) in enumerate(zip(probs, targets.data)):
                logits.grad[i] += (p - t) / rows * out.grad[0]

    out = Tensor._result([loss], (), (logits, targets), backward)
    return out


def mse(prediction: Tensor, target: Tensor) -> Tensor:
    """Mean-squared error, returned as a scalar Tensor."""
    if not isinstance(target, Tensor):
        target = Tensor(target)
    if prediction.shape != target.shape:
        raise ValueError(f"MSE shape mismatch: {prediction.shape} and {target.shape}")
    count = len(prediction.data)
    loss = sum((a - b) ** 2 for a, b in zip(prediction.data, target.data)) / count

    def backward():
        scale = 2.0 / count
        if prediction.requires_grad:
            for i, (a, b) in enumerate(zip(prediction.data, target.data)):
                prediction.grad[i] += scale * (a - b) * out.grad[0]
        if target.requires_grad:
            for i, (a, b) in enumerate(zip(prediction.data, target.data)):
                target.grad[i] -= scale * (a - b) * out.grad[0]

    out = Tensor._result([loss], (), (prediction, target), backward)
    return out
