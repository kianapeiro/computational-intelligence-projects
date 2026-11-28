from mytorch.tensor import Tensor
import numpy as np

def relu(x: Tensor) -> Tensor:
    output = np.maximum(0, x.data)
    return Tensor(output, requires_grad=x.requires_grad, parents=[x], op='relu')