"""
Unit tests for TinyML framework core components.
"""

import sys
import os
import unittest
import numpy as np

# Add src to python path for testing
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from tinyml.layers import Dense
from tinyml.activations import ReLU, Softmax, Sigmoid
from tinyml.losses import CrossEntropyLoss, MSELoss
from tinyml.optimizers import SGD
from tinyml.model import Sequential
from tinyml.utils import one_hot_encode, accuracy_score


class TestTinyML(unittest.TestCase):
    
    def test_dense_shapes(self):
        batch_size, input_dim, output_dim = 16, 784, 128
        dense = Dense(input_dim, output_dim)
        X = np.random.randn(batch_size, input_dim)
        out = dense.forward(X)
        self.assertEqual(out.shape, (batch_size, output_dim))
        
        grad_out = np.random.randn(batch_size, output_dim)
        dX = dense.backward(grad_out)
        self.assertEqual(dX.shape, (batch_size, input_dim))
        self.assertEqual(dense.dweights.shape, (input_dim, output_dim))
        self.assertEqual(dense.dbiases.shape, (1, output_dim))

    def test_relu_forward_backward(self):
        relu = ReLU()
        X = np.array([[-1.0, 0.0, 2.0], [3.0, -4.0, 0.5]])
        out = relu.forward(X)
        expected_out = np.array([[0.0, 0.0, 2.0], [3.0, 0.0, 0.5]])
        np.testing.assert_array_almost_equal(out, expected_out)
        
        grad_out = np.ones_like(X)
        dX = relu.backward(grad_out)
        expected_dX = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
        np.testing.assert_array_almost_equal(dX, expected_dX)

    def test_softmax_probabilities(self):
        softmax = Softmax()
        X = np.random.randn(8, 10)
        probs = softmax.forward(X)
        row_sums = np.sum(probs, axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(8))
        self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))

    def test_cross_entropy_loss(self):
        loss_fn = CrossEntropyLoss()
        y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        y_true = np.array([0, 1])
        loss_val = loss_fn.forward(y_pred, y_true)
        self.assertGreater(loss_val, 0.0)
        
        grad = loss_fn.backward(y_pred, y_true)
        self.assertEqual(grad.shape, (2, 3))

    def test_overfitting_toy_dataset(self):
        """Verify Sequential model can overfit XOR dataset (proves backprop works)."""
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
        y = np.array([0, 1, 1, 0])
        
        np.random.seed(42)
        model = Sequential([
            Dense(2, 8, initializer='he'),
            ReLU(),
            Dense(8, 2, initializer='he'),
            Softmax()
        ])
        model.compile(loss=CrossEntropyLoss(), optimizer=SGD(learning_rate=0.5, momentum=0.9))
        history = model.fit(X, y, epochs=100, batch_size=4, verbose=False)
        
        preds = model.predict_classes(X)
        acc = accuracy_score(y, preds)
        self.assertEqual(acc, 1.0)


if __name__ == '__main__':
    unittest.main()
