"""Optimizers for Linker's small eager-autograd engine."""
from math import sqrt


class SGD:
    def __init__(self, parameters, lr: float = 0.01):
        if lr <= 0:
            raise ValueError("learning rate must be positive")
        self.parameters = list(parameters)
        self.lr = float(lr)

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()

    def step(self):
        for parameter in self.parameters:
            for index, gradient in enumerate(parameter.grad):
                parameter.data[index] -= self.lr * gradient


class _AdamBase:
    """Shared Adam/AdamW machinery (bias-corrected moments, decoupled decay)."""

    _decoupled_weight_decay = False

    def __init__(self, parameters, lr: float = 0.001,
                 betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0):
        if lr <= 0:
            raise ValueError("learning rate must be positive")
        if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError("beta parameters must be in [0, 1)")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if weight_decay < 0:
            raise ValueError("weight decay must be nonnegative")
        self.parameters = list(parameters)
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._m = [None] * len(self.parameters)
        self._v = [None] * len(self.parameters)
        self._steps = [0] * len(self.parameters)

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()

    def step(self):
        for index, parameter in enumerate(self.parameters):
            self._steps[index] += 1
            step = self._steps[index]
            bias1 = 1.0 - self.beta1 ** step
            bias2 = 1.0 - self.beta2 ** step
            if self._m[index] is None:
                self._m[index] = [0.0] * len(parameter.data)
                self._v[index] = [0.0] * len(parameter.data)
            moments = self._m[index]
            moments2 = self._v[index]
            for i, gradient in enumerate(parameter.grad):
                moments[i] = self.beta1 * moments[i] + (1.0 - self.beta1) * gradient
                moments2[i] = self.beta2 * moments2[i] + (1.0 - self.beta2) * gradient * gradient
                mhat = moments[i] / bias1
                vhat = moments2[i] / bias2
                value = parameter.data[i]
                if self._decoupled_weight_decay and self.weight_decay > 0.0:
                    value -= self.lr * self.weight_decay * value
                parameter.data[i] = value - self.lr * mhat / (sqrt(vhat) + self.eps)


class Adam(_AdamBase):
    _decoupled_weight_decay = False


class AdamW(_AdamBase):
    _decoupled_weight_decay = True
