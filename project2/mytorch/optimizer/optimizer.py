class Optimizer:
    def __init__(self, layers):
        self.layers = layers

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()