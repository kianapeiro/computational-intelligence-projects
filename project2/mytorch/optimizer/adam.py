from mytorch.optimizer import Optimizer
from mytorch.tensor import Tensor
import numpy as np

class Adam(Optimizer):
    def __init__(self, layers, learning_rate: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8):
        super().__init__(layers)
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = {}  # First moment
        self.v = {}  # Second moment
        self.t = 0  # Time step
        for layer in self.layers:
            if layer.weight is not None:
                self.m[id(layer.weight)] = np.zeros_like(layer.weight.data)
                self.v[id(layer.weight)] = np.zeros_like(layer.weight.data)
            if layer.bias is not None and layer.need_bias:
                self.m[id(layer.bias)] = np.zeros_like(layer.bias.data)
                self.v[id(layer.bias)] = np.zeros_like(layer.bias.data)

    def step(self):
        self.t += 1
        for layer in self.layers:
            if layer.weight is not None and layer.weight.grad is not None:
                m = self.m[id(layer.weight)]
                v = self.v[id(layer.weight)]
                grad = layer.weight.grad
                m = self.beta1 * m + (1 - self.beta1) * grad
                v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
                m_hat = m / (1 - self.beta1 ** self.t)
                v_hat = v / (1 - self.beta2 ** self.t)
                layer.weight.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
                self.m[id(layer.weight)] = m
                self.v[id(layer.weight)] = v

            if layer.bias is not None and layer.need_bias and layer.bias.grad is not None:
                m = self.m[id(layer.bias)]
                v = self.v[id(layer.bias)]
                grad = layer.bias.grad
                m = self.beta1 * m + (1 - self.beta1) * grad
                v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
                m_hat = m / (1 - self.beta1 ** self.t)
                v_hat = v / (1 - self.beta2 ** self.t)
                layer.bias.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
                self.m[id(layer.bias)] = m
                self.v[id(layer.bias)] = v