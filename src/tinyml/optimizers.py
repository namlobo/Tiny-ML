"""
Optimizers for updating model weights in TinyML framework.
Includes Stochastic Gradient Descent (SGD) with Momentum support.
"""

from typing import List, Tuple
import numpy as np


class SGD:
    """
    Stochastic Gradient Descent (SGD) Optimizer with optional Momentum.
    
    Args:
        learning_rate: Learning rate scalar (eta)
        momentum: Momentum factor (gamma, default 0.0)
    """
    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocities = {}

    def step(self, params_and_grads: List[Tuple[np.ndarray, np.ndarray]]):
        """
        Updates parameters in place based on computed gradients.
        
        Args:
            params_and_grads: List of (parameter, gradient) tuples
        """
        for idx, (param, grad) in enumerate(params_and_grads):
            if idx not in self.velocities:
                self.velocities[idx] = np.zeros_like(param)
                
            if self.momentum > 0.0:
                self.velocities[idx] = self.momentum * self.velocities[idx] + self.learning_rate * grad
                param -= self.velocities[idx]
            else:
                param -= self.learning_rate * grad
