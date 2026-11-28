from mytorch.tensor import Tensor
import numpy as np

def softmax(x: Tensor, axis: int = -1) -> Tensor:
    exp_x = np.exp(x.data - np.max(x.data, axis=axis, keepdims=True))
    output = exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    return Tensor(output, requires_grad=x.requires_grad, parents=[x], op='softmax')