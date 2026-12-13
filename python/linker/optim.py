"""Optimizers for Linker's small eager-autograd engine."""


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
