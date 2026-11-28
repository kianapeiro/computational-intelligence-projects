import numpy as np

def xavier_initializer(shape):
    fan_in = shape[1]
    fan_out = shape[0]
    limit = np.sqrt(6 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, shape)

def he_initializer(shape):
    fan_in = shape[1]
    return np.random.normal(0, np.sqrt(2 / fan_in), shape)