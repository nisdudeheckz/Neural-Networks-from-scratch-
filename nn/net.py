import numpy as np
from .activations import relu, relu_grad, sigmoid
from .loss import bce

class Net:
    def __init__(self, lr=0.1):
        self.lr = lr

        # init weights by feel, not theory
        self.w1 = np.random.randn(3, 2)
        self.b1 = np.zeros((3, 1))

        self.w2 = np.random.randn(1, 3)
        self.b2 = np.zeros((1, 1))

    def forward(self, x):
        self.z1 = self.w1 @ x + self.b1
        self.a1 = relu(self.z1)

        self.z2 = self.w2 @ self.a1 + self.b2
        self.out = sigmoid(self.z2)

        return self.out

    def backward(self, x, y):
        m = y.shape[1]

        dz2 = self.out - y
        dw2 = dz2 @ self.a1.T / m
        db2 = dz2.mean(axis=1, keepdims=True)

        dz1 = (self.w2.T @ dz2) * relu_grad(self.z1)
        dw1 = dz1 @ x.T / m
        db1 = dz1.mean(axis=1, keepdims=True)

        self.w1 -= self.lr * dw1
        self.b1 -= self.lr * db1
        self.w2 -= self.lr * dw2
        self.b2 -= self.lr * db2

    def step(self, x, y):
        preds = self.forward(x)
        loss = bce(y, preds)
        self.backward(x, y)
        return loss
