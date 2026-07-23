import numpy as np
from numpy import ndarray

class Loss:

    def __init__(self):
        pass

    def forward(self, prediction: ndarray, target: ndarray) -> float:

        assert prediction.shape == target.shape

        self.prediction = prediction
        self.target = target
        loss_value = self._ouput()

        return loss_value

    def backward(self) -> ndarray:
        self.input_grad = self._input_grad()
        assert self.input_grad.shape == self.prediction.shape

        return self.input_grad

    def _ouput(self) -> float:
        raise NotImplementedError()
    
    def _input_grad(self) -> ndarray:
        raise NotImplementedError()
