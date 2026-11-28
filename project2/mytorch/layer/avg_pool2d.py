import numpy as np
from typing import Tuple
from mytorch.tensor import Tensor
from mytorch.layer import Layer

class AvgPool2d(Layer):
    def __init__(self, kernel_size: Tuple[int, int], stride: Tuple[int, int] = None, padding: Tuple[int, int] = (0, 0)):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.input_shape = None
        self.output_shape = None
        self.input_data = None
        self.output_data = None
        self.need_bias = False

    def forward(self, x: Tensor) -> Tensor:
        self.input_data = x.data
        self.input_shape = x.shape
        batch_size, channels, height, width = self.input_shape
        kernel_height, kernel_width = self.kernel_size
        stride_height, stride_width = self.stride
        pad_height, pad_width = self.padding

        padded_height = height + 2 * pad_height
        padded_width = width + 2 * pad_width
        output_height = (padded_height - kernel_height) // stride_height + 1
        output_width = (padded_width - kernel_width) // stride_width + 1

        if pad_height > 0 or pad_width > 0:
            padded_input = np.pad(
                x.data,
                ((0, 0), (0, 0), (pad_height, pad_height), (pad_width, pad_width)),
                mode='constant',
                constant_values=0
            )
        else:
            padded_input = x.data

        output = np.zeros((batch_size, channels, output_height, output_width))

        for i in range(output_height):
            for j in range(output_width):
                h_start = i * stride_height
                h_end = h_start + kernel_height
                w_start = j * stride_width
                w_end = w_start + kernel_width
                output[:, :, i, j] = np.mean(
                    padded_input[:, :, h_start:h_end, w_start:w_end],
                    axis=(2, 3)
                )

        self.output_shape = output.shape
        self.output_data = output
        return Tensor(output, requires_grad=x.requires_grad, parents=[x])

    def __str__(self) -> str:
        return (f"AvgPool2d(kernel_size={self.kernel_size}, stride={self.stride}, "
                f"padding={self.padding})")