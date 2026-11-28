from mytorch.tensor import Tensor

class Layer:
    def __init__(self):
        self.weight = None
        self.bias = None
        self.need_bias = True

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError("Subclasses must implement forward")

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def zero_grad(self):
        if self.weight is not None:
            self.weight.zero_grad()
        if self.bias is not None and self.need_bias:
            self.bias.zero_grad()

    def __str__(self) -> str:
        return "Layer"