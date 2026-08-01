"""
TinyML — Neural Network Framework Built from Scratch using NumPy
"""

from tinyml.layers import Dense, Layer
from tinyml.activations import ReLU, Softmax, Sigmoid
from tinyml.losses import CrossEntropyLoss, MSELoss, Loss
from tinyml.optimizers import SGD
from tinyml.model import Sequential
from tinyml.utils import load_mnist, one_hot_encode, get_batches, accuracy_score

__version__ = "0.1.0"
__all__ = [
    "Dense",
    "Layer",
    "ReLU",
    "Softmax",
    "Sigmoid",
    "CrossEntropyLoss",
    "MSELoss",
    "Loss",
    "SGD",
    "Sequential",
    "load_mnist",
    "one_hot_encode",
    "get_batches",
    "accuracy_score",
]
