"""
In this file we have the blueprint of loss function.
This blueprint breaking down into 2 parts forward and backward of loss function.
"""

import numpy as np
from numpy import ndarray

"""
By using the OOP structure we created a class Loss which is the blueprint of Linear regression Losses.
"""

class Loss:

    def __init__(self):
        pass
    """
    As we also describe that every function have two parts forward and backward.

    In this function I describe that how Loss function forward pass works.
    According to the formula of Loss we need two vectors:

    1. Prediction vector.
    2. Actual value(target) vector.

    Both vectors must have the same shape.
    then we store these vectors.
    next call the output function to generate output(loss value).
    and then return loss value.
    """
    def forward(self, prediction: ndarray, target: ndarray) -> float:

        assert prediction.shape == target.shape

        self.prediction = prediction
        self.target = target
        loss_value = self._output()

        return loss_value
    """
    The second part is the backward pass:
    
    in this function we calculate input gradient for optimization.
    and return input gradient.
    """
    def backward(self) -> ndarray:
        self.input_grad = self._input_grad()
        assert self.input_grad.shape == self.prediction.shape

        return self.input_grad
    """
    These methods are intentionally left empty.

    Every loss function has its own implementation,
    therefore subclasses must override them.
    """
    def _output(self) -> float:
        raise NotImplementedError()
    
    def _input_grad(self) -> ndarray:
        raise NotImplementedError()
