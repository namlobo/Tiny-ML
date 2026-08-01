"""
Activation functions for TinyML framework.
Includes ReLU, Softmax, and Sigmoid with forward and backward gradient passes.
"""

import numpy as np


class Layer:
    """Base class for all neural network layers."""
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        raise NotImplementedError
        
    def backward(self, output_gradient: np.ndarray) -> np.ndarray:
        raise NotImplementedError
        
    def get_params_and_grads(self):
        """Returns list of (param, grad) tuples for trainable parameters."""
        return []


class ReLU(Layer):
    """Rectified Linear Unit (ReLU) Activation Function."""
    def __init__(self):
        self.inputs = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs
        return np.maximum(0, inputs)

    def backward(self, output_gradient: np.ndarray) -> np.ndarray:
        # Derivative of ReLU: 1 where input > 0, else 0
        relu_grad = (self.inputs > 0).astype(np.float64)
        return output_gradient * relu_grad


class Sigmoid(Layer):
    """Sigmoid Activation Function."""
    def __init__(self):
        self.output = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        # Clip inputs to prevent overflow in exp
        clipped_inputs = np.clip(inputs, -500, 500)
        self.output = 1.0 / (1.0 + np.exp(-clipped_inputs))
        return self.output

    def backward(self, output_gradient: np.ndarray) -> np.ndarray:
        # Derivative of Sigmoid: s * (1 - s)
        sigmoid_grad = self.output * (1.0 - self.output)
        return output_gradient * sigmoid_grad


class Softmax(Layer):
    """
    Numerically Stable Softmax Activation Function.
    Calculates probability distribution over classes for each sample.
    """
    def __init__(self):
        self.output = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        # Subtract max per sample (row) for numerical stability
        shifted_inputs = inputs - np.max(inputs, axis=-1, keepdims=True)
        exps = np.exp(shifted_inputs)
        self.output = exps / np.sum(exps, axis=-1, keepdims=True)
        return self.output

    def backward(self, output_gradient: np.ndarray) -> np.ndarray:
        """
        General Softmax backward pass.
        dZ = Softmax * (dA - sum(dA * Softmax, axis=-1))
        """
        sum_grad_out = np.sum(output_gradient * self.output, axis=-1, keepdims=True)
        return self.output * (output_gradient - sum_grad_out)
