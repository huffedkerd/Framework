import numpy as np
from numpy import ndarray

from Framework.base.operation import ParamOperation

class WeightMultiply(ParamOperation):

    def __init__(self, W: ndarray):
        super().__init__(W)

    def _output(self) -> ndarray:
        return self.input_ @ self.param
    
    def _input_grad(self, output_grad: ndarray) -> ndarray:
        return output_grad @ self.param.T
    
    def _param_grad(self, output_grad: ndarray) -> ndarray:
        return self.input_.T @ output_grad