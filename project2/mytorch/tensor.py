import numpy as np
from typing import List, Optional, Callable, Tuple

class Tensor:
    def __init__(self, data: np.ndarray, requires_grad: bool = False, parents: List['Tensor'] = None, op: str = None):
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self.parents = parents if parents is not None else []
        self.op = op
        if requires_grad:
            self.zero_grad()

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def backward(self, grad: np.ndarray = None):
        if not self.requires_grad:
            return
        if grad is None:
            grad = np.ones_like(self.data)
        self.grad = grad if self.grad is None else self.grad + grad

        if self.op == 'add':
            for parent in self.parents:
                parent.backward(grad)
        elif self.op == 'mul':
            parent0, parent1 = self.parents
            parent0.backward(grad * parent1.data)
            parent1.backward(grad * parent0.data)
        elif self.op == 'matmul':
            parent0, parent1 = self.parents
            parent0.backward(np.matmul(grad, parent1.data.transpose()))
            parent1.backward(np.matmul(parent0.data.transpose(), grad))
        # Additional ops (e.g., conv, pool) handled by layer implementations

    def __add__(self, other: 'Tensor') -> 'Tensor':
        other = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad, parents=[self, other], op='add')

    def __mul__(self, other: 'Tensor') -> 'Tensor':
        other = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad, parents=[self, other], op='mul')

    def __matmul__(self, other: 'Tensor') -> 'Tensor':
        other = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(np.matmul(self.data, other.data), requires_grad=self.requires_grad or other.requires_grad, parents=[self, other], op='matmul')

    def transpose(self) -> 'Tensor':
        return Tensor(self.data.transpose(), requires_grad=self.requires_grad, parents=[self], op='transpose')

    def sum(self, axis=None, keepdims=False) -> 'Tensor':
        return Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad, parents=[self], op='sum')

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape