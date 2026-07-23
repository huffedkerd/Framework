import numpy as np
from numpy import ndarray

from Framework.base.loss import Loss

class MeanSquaredError(Loss):

    def __init__(self):
        super().__init__()

    def _ouput(self):
        return np.mean(np.power(self.prediction - self.target, 2))

    def _input_grad(self):
        n = self.prediction.shape[0]
        return (2/n) * (self.prediction - self.target)