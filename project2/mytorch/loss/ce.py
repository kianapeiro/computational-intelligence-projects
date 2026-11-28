from mytorch.tensor import Tensor
import numpy as np

class CategoricalCrossEntropy:
    def __init__(self, predictions: Tensor, targets: Tensor):
        self.predictions = predictions
        self.targets = targets
        self.loss = None
        self.compute()

    def compute(self):
        preds = np.clip(self.predictions.data, 1e-15, 1 - 1e-15)
        self.loss = -np.sum(self.targets.data * np.log(preds)) / preds.shape[0]
        return Tensor(self.loss, requires_grad=True, parents=[self.predictions])

    def backward(self):
        grad = -(self.targets.data / (self.predictions.data + 1e-15)) / self.predictions.shape[0]
        self.predictions.backward(grad)