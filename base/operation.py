import numpy as np
from numpy import ndarray

class Operation:

    def __init__(self):
        pass

    def forward(self, input_:ndarray) -> ndarray:
        
        self.input_ = input_
        self.output = self._output()

        return self.output
    
    def backward(self, output_grad: ndarray) -> ndarray:

        assert self.output.shape == output_grad.shape
        input_grad = self._input_grad(output_grad)
        assert input_grad.shape == self.input_.shape

        return input_grad
    
    def _output(self) -> ndarray:
        raise NotImplementedError()
    
    def _input_grad(self, output_grad: ndarray) -> ndarray:
        raise NotImplementedError()

class ParamOperation(Operation):

    def __init__(self, param: ndarray):
        super().__init__()
        self.param == param

    def backward(self, output_grad: ndarray) -> ndarray:
        assert self.output.shape == output_grad.shape

        input_grad = self._input_grad(output_grad)
        param_grad = self._param_grad(output_grad)

        assert input_grad.shape == self.input_.shape
        assert param_grad.shape == self.param.shape

        return input_grad

    def _param_grad(self, output_grad: ndarray) -> ndarray:
        raise NotImplementedError()