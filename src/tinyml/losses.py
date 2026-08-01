"""
Loss functions for TinyML framework.
Includes Categorical Cross-Entropy Loss and Mean Squared Error (MSE).
"""

import numpy as np


class Loss:
    """Base class for loss functions."""
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        raise NotImplementedError

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class CrossEntropyLoss(Loss):
    """
    Categorical Cross-Entropy Loss with numerical stabilization.
    Suitable for multi-class classification tasks.
    """
    def __init__(self, eps: float = 1e-15):
        self.eps = eps

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Computes mean cross-entropy loss over batch.
        
        Args:
            y_pred: Predicted probabilities of shape (N, C)
            y_true: One-hot encoded ground truth targets (N, C) or class indices (N,)
        """
        if y_true.ndim == 1:
            N = y_pred.shape[0]
            # Select target probabilities directly using indices
            clipped_preds = np.clip(y_pred[np.arange(N), y_true], self.eps, 1.0 - self.eps)
            return -float(np.mean(np.log(clipped_preds)))
        else:
            clipped_preds = np.clip(y_pred, self.eps, 1.0 - self.eps)
            return -float(np.mean(np.sum(y_true * np.log(clipped_preds), axis=-1)))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Computes gradient of Cross-Entropy Loss with respect to y_pred.
        dL/dy_pred = - y_true / (y_pred + eps) / N
        """
        N = y_pred.shape[0]
        if y_true.ndim == 1:
            num_classes = y_pred.shape[1]
            one_hot = np.zeros_like(y_pred)
            one_hot[np.arange(N), y_true] = 1.0
            y_true = one_hot

        clipped_preds = np.clip(y_pred, self.eps, 1.0 - self.eps)
        grad = - (y_true / clipped_preds) / N
        return grad


class MSELoss(Loss):
    """Mean Squared Error Loss."""
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        if y_true.ndim == 1 and y_pred.ndim == 2:
            num_classes = y_pred.shape[1]
            one_hot = np.zeros_like(y_pred)
            one_hot[np.arange(y_pred.shape[0]), y_true] = 1.0
            y_true = one_hot

        return float(np.mean((y_pred - y_true) ** 2))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        if y_true.ndim == 1 and y_pred.ndim == 2:
            num_classes = y_pred.shape[1]
            one_hot = np.zeros_like(y_pred)
            one_hot[np.arange(y_pred.shape[0]), y_true] = 1.0
            y_true = one_hot

        N = y_pred.size
        return 2.0 * (y_pred - y_true) / N
