"""
Dense (Fully Connected) Layer implementation for TinyML framework.
Supports forward and backward propagation and multiple weight initializations (He, Xavier, Random).
"""

import numpy as np
from tinyml.activations import Layer


class Dense(Layer):
    """
    Fully-connected (Dense) neural network layer.
    
    Args:
        input_dim: Dimensionality of input features
        output_dim: Number of neurons / output units
        initializer: Weight initialization scheme ('he', 'xavier', 'random')
    """
    def __init__(self, input_dim: int, output_dim: int, initializer: str = 'he'):
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Initialize weights based on specified scheme
        if initializer.lower() == 'he':
            scale = np.sqrt(2.0 / input_dim)
        elif initializer.lower() == 'xavier':
            scale = np.sqrt(2.0 / (input_dim + output_dim))
        else:  # 'random'
            scale = 0.01

        self.weights = np.random.randn(input_dim, output_dim) * scale
        self.biases = np.zeros((1, output_dim), dtype=np.float64)

        # Gradients for optimization
        self.dweights = np.zeros_like(self.weights)
        self.dbiases = np.zeros_like(self.biases)

        # Cached input tensor for backprop
        self.inputs = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Computes forward pass: Z = X * W + b
        
        Args:
            inputs: Tensor of shape (N, input_dim)
            
        Returns:
            Output tensor of shape (N, output_dim)
        """
        self.inputs = inputs
        return np.dot(inputs, self.weights) + self.biases

    def backward(self, output_gradient: np.ndarray) -> np.ndarray:
        """
        Computes backward pass gradients.
        
        dW = X^T * dZ
        db = sum(dZ, axis=0)
        dX = dZ * W^T
        
        Args:
            output_gradient: Tensor of shape (N, output_dim)
            
        Returns:
            Input gradient dX of shape (N, input_dim)
        """
        self.dweights = np.dot(self.inputs.T, output_gradient)
        self.dbiases = np.sum(output_gradient, axis=0, keepdims=True)
        return np.dot(output_gradient, self.weights.T)

    def get_params_and_grads(self):
        """Returns list of (param, grad) tuples for optimization."""
        return [
            (self.weights, self.dweights),
            (self.biases, self.dbiases)
        ]
