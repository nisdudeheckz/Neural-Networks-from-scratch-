import numpy as np

def bce(y, y_hat):
    eps = 1e-9
    return -np.mean(
        y * np.log(y_hat + eps) +
        (1 - y) * np.log(1 - y_hat + eps)
    )
