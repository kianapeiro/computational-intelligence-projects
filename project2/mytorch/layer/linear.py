from mytorch.tensor import Tensor
from mytorch.layer import Layer
from mytorch.initializer import xavier_initializer, he_initializer
import numpy as np

class Linear(Layer):
    def __init__(self, in_features: int, out_features: int, init_mode: str = "xavier"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.init_mode = init_mode

        # Initialize weights and biases
        self.weight = Tensor(
            np.zeros((out_features, in_features)),
            requires_grad=True
        )
        self.bias = Tensor(
            np.zeros((out_features, 1)),
            requires_grad=True
        )

        # Apply initialization
        if init_mode == "xavier":
            self.weight.data = xavier_initializer((out_features, in_features))
        elif init_mode == "he":
            self.weight.data = he_initializer((out_features, in_features))
        self.bias.data = np.zeros((out_features, 1))

    def forward(self, x: Tensor) -> Tensor:
        # x shape: (batch_size, in_features)
        output = x @ self.weight.transpose() + self.bias.transpose()
        # output shape: (batch_size, out_features)
        return Tensor(output.data, requires_grad=True, parents=[x, self.weight, self.bias])

    def __str__(self) -> str:
        return f"Linear(in_features={self.in_features}, out_features={self.out_features})"