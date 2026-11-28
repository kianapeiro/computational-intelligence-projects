import numpy as np
from mytorch.tensor import Tensor
from mytorch.layer import Layer
from mytorch.initializer import initialize_tensor

class Conv2d(Layer):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), init_mode: str = "xavier"):
        super().__init__()
        # Debug: Verify inheritance
        print(f"Conv2d parent class: {self.__class__.__bases__}")
        print(f"Conv2d has __call__: {hasattr(self, '__call__')}")
        print(f"Conv2d __call__ source: {self.__call__.__qualname__ if hasattr(self, '__call__') else 'None'}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # Initialize weights and bias
        self.weight = initialize_tensor(
            shape=(out_channels, in_channels, kernel_size[0], kernel_size[1]),
            init_mode=init_mode,
            requires_grad=True
        )
        self.bias = initialize_tensor(
            shape=(out_channels, 1, 1, 1),
            init_mode="zeros",
            requires_grad=True
        )

    def forward(self, x: Tensor) -> Tensor:
        batch_size, in_channels, height, width = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        # Apply padding
        if ph > 0 or pw > 0:
            x_padded = np.pad(
                x.data,
                ((0, 0), (0, 0), (ph, ph), (pw, pw)),
                mode='constant',
                constant_values=0
            )
        else:
            x_padded = x.data

        # Compute output dimensions
        out_height = (height + 2 * ph - kh) // sh + 1
        out_width = (width + 2 * pw - kw) // sw + 1

        # Initialize output
        output = np.zeros((batch_size, self.out_channels, out_height, out_width), dtype=np.float64)

        # Convolution operation
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * sh
                h_end = h_start + kh
                w_start = j * sw
                w_end = w_start + kw
                x_slice = x_padded[:, :, h_start:h_end, w_start:w_end]
                for c_out in range(self.out_channels):
                    output[:, c_out, i, j] = np.sum(
                        x_slice * self.weight.data[c_out, :, :, :],
                        axis=(1, 2, 3)
                    ) + self.bias.data[c_out, 0, 0, 0]

        return Tensor(output, requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def __str__(self) -> str:
        return f"Conv2d(in_channels={self.in_channels}, out_channels={self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding})"