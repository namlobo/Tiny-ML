"""
Utility functions for TinyML framework.
Includes dataset loading, batch generation, label encoding, and metrics.
"""

import numpy as np
from sklearn.datasets import fetch_openml


def one_hot_encode(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """
    Converts 1D array of class labels into 2D one-hot encoded matrix.
    
    Args:
        y: Target integer labels array of shape (N,)
        num_classes: Total number of classes (default: 10)
        
    Returns:
        One-hot encoded matrix of shape (N, num_classes)
    """
    y = np.array(y, dtype=int)
    N = y.shape[0]
    one_hot = np.zeros((N, num_classes), dtype=np.float64)
    one_hot[np.arange(N), y] = 1.0
    return one_hot


def load_mnist(normalize: bool = True):
    """
    Fetches and prepares the MNIST dataset using Scikit-Learn.
    Automatically caches the dataset locally.
    
    Args:
        normalize: If True, scales pixel values from [0, 255] to [0.0, 1.0].
        
    Returns:
        X_train (60000, 784), y_train (60000,), X_test (10000, 784), y_test (10000,)
    """
    print("Loading MNIST dataset (fetching via openml if not cached)...")
    mnist = fetch_openml('mnist_784', version=1, parser='auto', as_frame=False)
    
    X = mnist.data.astype(np.float64)
    y = mnist.target.astype(np.int64)
    
    if normalize:
        X = X / 255.0
        
    # Standard MNIST split: 60,000 train, 10,000 test
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    
    print(f"Dataset loaded: Train set={X_train.shape}, Test set={X_test.shape}")
    return X_train, y_train, X_test, y_test


def get_batches(X: np.ndarray, y: np.ndarray, batch_size: int = 64, shuffle: bool = True):
    """
    Generator yielding mini-batches of (X_batch, y_batch).
    
    Args:
        X: Input features array of shape (N, D)
        y: Labels or one-hot targets array of shape (N,) or (N, C)
        batch_size: Number of samples per mini-batch
        shuffle: Whether to shuffle data before batching
    """
    num_samples = X.shape[0]
    indices = np.arange(num_samples)
    
    if shuffle:
        np.random.shuffle(indices)
        
    for start_idx in range(0, num_samples, batch_size):
        batch_indices = indices[start_idx:start_idx + batch_size]
        yield X[batch_indices], y[batch_indices]


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes classification accuracy.
    
    Args:
        y_true: Ground truth labels (N,) or one-hot (N, C)
        y_pred: Predicted class indices (N,) or predicted probabilities (N, C)
    """
    if y_true.ndim > 1:
        y_true = np.argmax(y_true, axis=1)
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=1)
        
    return np.mean(y_true == y_pred)
