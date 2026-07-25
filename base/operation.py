"""
This directory contains all the blueprints of our algorithm operations.

This file contain the Blueprint of basic operations(forward and backward operations) 
of forward pass and backward pass and also it
have the blueprint of Parameters Operations, Such as;
W and b.
"""


import numpy as np
from numpy import ndarray

"""
This Class contain the basic operation. blueprint which is almost used in every step of algorithm.
"""

class Operation:

    def __init__(self):
        pass
    """
    What actually the fuction do?
    1. Store Input.
    2. Call _output function to generate output on the bases of input.
    3. Return output.

    and this whole process is called Forward pass.
    """
    def forward(self, input_:ndarray) -> ndarray:
        
        self.input_ = input_
        self.output = self._output()

        return self.output
    """
    Below function is the backward process of forward pass function.
    This function do these things.
    1. Apply chain rule step by step.
        1. Take output gradient and check its shape to output(Prediction) shape.
        2. Generate input gradient on the basis of output gradient and check its shape to input.
        3. Return input gradient.
    """
    def backward(self, output_grad: ndarray) -> ndarray:

        assert self.output.shape == output_grad.shape
        input_grad = self._input_grad(output_grad)
        assert input_grad.shape == self.input_.shape

        return input_grad

    """
    These two functions are empty because these functions are custom for every steps.
    """
    
    def _output(self) -> ndarray:
        raise NotImplementedError()
    
    def _input_grad(self, output_grad: ndarray) -> ndarray:
        raise NotImplementedError()

"""
This class is the blueprint of Parameters operation.
"""

class ParamOperation(Operation):

    """
    Calling constructor from parent class -> Operation class to inheriate all the information.
    """

    def __init__(self, param: ndarray):
        super().__init__()
        self.param = param
    """
    Upgraded version of backward for parameters.
    It only have one step extra -> parameters gradient.
    Because when we make parameters we also need there derivatives according to chain rule.
    """
    def backward(self, output_grad: ndarray) -> ndarray:
        assert self.output.shape == output_grad.shape

        input_grad = self._input_grad(output_grad)
        param_grad = self._param_grad(output_grad)

        assert input_grad.shape == self.input_.shape
        assert param_grad.shape == self.param.shape

        return input_grad
    """
    This function is also empty because it we have 2 types of parameters weights and bias.
    And every parameter have different gradient.
    """
    def _param_grad(self, output_grad: ndarray) -> ndarray:
        raise NotImplementedError()