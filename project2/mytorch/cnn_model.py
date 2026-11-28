from mytorch.model import Model
from mytorch.tensor import Tensor
from mytorch.layer import Conv2d, MaxPool2d, AvgPool2d, Linear
from mytorch.activation import relu
from mytorch.flatten import flatten

class CNN(Model):
    def __init__(self, num_classes=7):
        super().__init__()
        # Conv1: 1 input channel (grayscale), 32 output channels, 3x3 kernel, padding 1
        self.conv1 = Conv2d(in_channels=1, out_channels=32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), init_mode="xavier")
        print(f"conv1 instance type: {type(self.conv1)}")
        print(f"conv1 has __call__: {hasattr(self.conv1, '__call__')}")
        print(f"conv1 has forward: {hasattr(self.conv1, 'forward')}")
        # MaxPool1: 2x2 kernel, stride 2
        self.pool1 = MaxPool2d(kernel_size=(2, 2), stride=(2, 2), padding=(0, 0))
        # Conv2: 32 input channels, 64 output channels, 3x3 kernel, padding 1
        self.conv2 = Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), init_mode="xavier")
        # MaxPool2: 2x2 kernel, stride 2
        self.pool2 = MaxPool2d(kernel_size=(2, 2), stride=(2, 2), padding=(0, 0))
        # Conv3: 64 input channels, 128 output channels, 3x3 kernel, padding 1
        self.conv3 = Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), init_mode="xavier")
        # AvgPool: Global average pooling (12x12 to 1x1)
        self.avg_pool = AvgPool2d(kernel_size=(12, 12), stride=(1, 1), padding=(0, 0))
        # Linear: 128 input features, num_classes output features
        self.fc = Linear(in_features=128, out_features=num_classes, init_mode="xavier")
        # Register layers for parameters
        self.layers = [self.conv1, self.pool1, self.conv2, self.pool2, self.conv3, self.avg_pool, self.fc]

    def forward(self, x: Tensor) -> Tensor:
        # Debug: Verify input shape
        print(f"Input shape to CNN.forward: {x.shape}")
        # Input shape: (batch_size, 1, 48, 48)
        x = relu(self.conv1(x))  # (batch_size, 32, 48, 48)
        x = self.pool1(x)        # (batch_size, 32, 24, 24)
        x = relu(self.conv2(x))  # (batch_size, 64, 24, 24)
        x = self.pool2(x)        # (batch_size, 64, 12, 12)
        x = relu(self.conv3(x))  # (batch_size, 128, 12, 12)
        x = self.avg_pool(x)     # (batch_size, 128, 1, 1)
        x = flatten(x)           # (batch_size, 128)
        x = self.fc(x)           # (batch_size, num_classes)
        return x