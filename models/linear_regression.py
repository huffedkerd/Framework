import numpy as np
from numpy import ndarray

from Framework.operations.weight_multiply import WeightMultiply
from Framework.operations.bias_add import BiasAdd
from Framework.losses.mean_squared_error import MeanSquaredError

class LinearRegression:

    def __init__(self, new_features: int):
        np.random.seed(42)
        
        W = np.random.randn(new_features, 1)
        B = np.random.randn(1, 1)

        self.weight_multiply = WeightMultiply(W)
        self.bias_add = BiasAdd(B)
        self.loss = MeanSquaredError()

    def forward_loss(self, X: ndarray, Y: ndarray) -> float:
        N = self.weight_multiply.forward(X)
        P = self.bias_add.forward(N)
        loss = self.loss.forward(P, Y)

        return loss

    def backward(self) -> None:
        dLdP = self.loss.backward()
        dLdN = self.bias_add.backward(dLdP)
        dLdX = self.weight_multiply.backward(dLdN)