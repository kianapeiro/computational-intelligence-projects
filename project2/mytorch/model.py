class Model:
    def __init__(self):
        self.layers = []
        self.train = True

    def forward(self, x):
        raise NotImplementedError

    def parameters(self):
        params = []
        for layer in self.layers:
            if layer.weight is not None:
                params.append(layer.weight)
            if layer.bias is not None and layer.need_bias:
                params.append(layer.bias)
        return params

    def __call__(self, x):
        return self.forward(x)