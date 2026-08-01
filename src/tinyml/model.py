"""
Sequential Model Container for TinyML framework.
Manages layer stacking, forward execution, backpropagation, and model training.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
from tinyml.activations import Layer
from tinyml.losses import Loss
from tinyml.optimizers import SGD
from tinyml.utils import get_batches, accuracy_score, one_hot_encode


class Sequential:
    """
    Sequential Neural Network Model Container.
    
    Example usage:
        model = Sequential([
            Dense(784, 128),
            ReLU(),
            Dense(128, 10),
            Softmax()
        ])
        model.compile(loss=CrossEntropyLoss(), optimizer=SGD(learning_rate=0.01))
        model.fit(X_train, y_train, epochs=10, batch_size=64)
    """
    def __init__(self, layers: Optional[List[Layer]] = None):
        self.layers: List[Layer] = layers if layers is not None else []
        self.loss_fn: Optional[Loss] = None
        self.optimizer: Optional[SGD] = None

    def add(self, layer: Layer):
        """Appends a layer to the network architecture."""
        self.layers.append(layer)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Passes input sequentially through all layers.
        
        Args:
            X: Input feature batch (N, D)
            
        Returns:
            Network output predictions (N, C)
        """
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, loss_gradient: np.ndarray):
        """
        Propagates gradient backwards through all layers in reverse order.
        
        Args:
            loss_gradient: Gradient of loss with respect to output predictions
        """
        grad = loss_gradient
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def compile(self, loss: Loss, optimizer: SGD):
        """Configures the loss function and optimizer for training."""
        self.loss_fn = loss
        self.optimizer = optimizer

    def get_params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Collects parameter and gradient references from all layers."""
        params_and_grads = []
        for layer in self.layers:
            params_and_grads.extend(layer.get_params_and_grads())
        return params_and_grads

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """
        Evaluates model performance on dataset.
        
        Returns:
            (loss_val, accuracy_val)
        """
        y_pred = self.forward(X)
        loss_val = self.loss_fn.forward(y_pred, y)
        acc_val = accuracy_score(y, y_pred)
        return loss_val, acc_val

    def fit(self, 
            X: np.ndarray, 
            y: np.ndarray, 
            epochs: int = 10, 
            batch_size: int = 64,
            validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            verbose: bool = True) -> Dict[str, List[float]]:
        """
        Trains the network on training dataset.
        
        Args:
            X: Training features (N, D)
            y: Training targets (N,) or (N, C)
            epochs: Number of complete passes over dataset
            batch_size: Number of samples per gradient update
            validation_data: Optional tuple of (X_val, y_val)
            verbose: Print epoch progress if True
            
        Returns:
            History dictionary with metrics per epoch
        """
        if self.loss_fn is None or self.optimizer is None:
            raise RuntimeError("Model must be compiled with loss and optimizer before calling fit().")

        # Convert y to one-hot if y is 1D class indices
        if y.ndim == 1:
            num_classes = self.layers[-1].output_dim if hasattr(self.layers[-1], 'output_dim') else int(np.max(y) + 1)
            y_one_hot = one_hot_encode(y, num_classes=num_classes)
        else:
            y_one_hot = y

        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        for epoch in range(1, epochs + 1):
            batch_losses = []
            
            # Mini-batch gradient descent loop
            for X_batch, y_batch in get_batches(X, y_one_hot, batch_size=batch_size, shuffle=True):
                # 1. Forward pass
                y_pred = self.forward(X_batch)
                
                # 2. Compute loss
                loss = self.loss_fn.forward(y_pred, y_batch)
                batch_losses.append(loss)
                
                # 3. Compute loss gradient
                loss_grad = self.loss_fn.backward(y_pred, y_batch)
                
                # 4. Backward pass
                self.backward(loss_grad)
                
                # 5. Optimizer step
                self.optimizer.step(self.get_params_and_grads())

            # Epoch metrics evaluation
            epoch_train_loss, epoch_train_acc = self.evaluate(X, y_one_hot)
            history['train_loss'].append(epoch_train_loss)
            history['train_acc'].append(epoch_train_acc)

            val_str = ""
            if validation_data is not None:
                X_val, y_val = validation_data
                val_loss, val_acc = self.evaluate(X_val, y_val)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                val_str = f" | Val Loss: {val_loss:.4f} - Val Acc: {val_acc * 100:.2f}%"

            if verbose:
                print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {epoch_train_loss:.4f} - Train Acc: {epoch_train_acc * 100:.2f}%{val_str}")

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns predicted class probabilities or predictions."""
        return self.forward(X)

    def predict_classes(self, X: np.ndarray) -> np.ndarray:
        """Returns predicted class index (argmax) for input features."""
        preds = self.predict(X)
        return np.argmax(preds, axis=-1)
