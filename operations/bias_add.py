import numpy as np
from numpy import ndarray

from Framework.base.operation import ParamOperation

class BiasAdd(ParamOperation):

    def __init__(self, B: ndarray):
        super().__init__(B)

    def _output(self) -> ndarray:
        return self.input_ + self.param
    
    def _input_grad(self, output_grad: ndarray) -> ndarray:
        return output_grad * np.ones_like(self.input_)
    
    def _param_grad(self, output_grad: ndarray) -> ndarray:
        return output_grad.sum(axis=0, keepdims=True)