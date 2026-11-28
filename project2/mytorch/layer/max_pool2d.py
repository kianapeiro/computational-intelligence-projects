from mytorch.tensor import Tensor
from mytorch.layer import Layer
import numpy as np

class MaxPool2d(Layer):
    def __init__(self, kernel_size: tuple, stride: tuple = None, padding: tuple = (0, 0)):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.need_bias = False
        self.max_indices = None  # To store indices for backward pass

    def forward(self, x: Tensor) -> Tensor:
        batch_size, channels, in_h, in_w = x.shape
        k_h, k_w = self.kernel_size
        s_h, s_w = self.stride
        p_h, p_w = self.padding

        # Apply padding
        if p_h > 0 or p_w > 0:
            x_padded = np.pad(
                x.data,
                ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)),
                mode='constant'
            )
        else:
            x_padded = x.data

        # Compute output dimensions
        out_h = (in_h + 2 * p_h - k_h) // s_h + 1
        out_w = (in_w + 2 * p_w - k_w) // s_w + 1

        # Initialize output
        output = np.zeros((batch_size, channels, out_h, out_w))
        self.max_indices = np.zeros((batch_size, channels, out_h, out_w, 2), dtype=np.int32)

        # Max pooling
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * s_h
                h_end = h_start + k_h
                w_start = j * s_w
                w_end = w_start + k_w
                x_slice = x_padded[:, :, h_start:h_end, w_start:w_end]
                output[:, :, i, j] = np.max(x_slice, axis=(2, 3))
                # Store max indices (relative to slice)
                max_idx = np.argmax(x_slice.reshape(batch_size, channels, -1), axis=2)
                max_h = max_idx // k_w
                max_w = max_idx % k_w
                self.max_indices[:, :, i, j, 0] = max_h + h_start
                self.max_indices[:, :, i, j, 1] = max_w + w_start

        return Tensor(output, requires_grad=True, parents=[x])

    def __str__(self) -> str:
        return (f"MaxPool2d(kernel_size={self.kernel_size}, stride={self.stride}, "
                f"padding={self.padding})")