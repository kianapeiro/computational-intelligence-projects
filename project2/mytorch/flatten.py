from mytorch.tensor import Tensor
import numpy as np

def flatten(x: Tensor) -> Tensor:
    output = x.data.reshape(x.shape[0], -1)
    return Tensor(output, requires_grad=x.requires_grad, parents=[x], op='flatten')