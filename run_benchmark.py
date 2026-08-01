"""
Script to benchmark custom TinyML NumPy framework against an equivalent PyTorch model on MNIST.
Measures speed, accuracy, and training convergence, and plots side-by-side comparison.
"""

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Ensure src directory is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from tinyml import Sequential, Dense, ReLU, Softmax, CrossEntropyLoss, SGD, load_mnist, accuracy_score


# PyTorch Equivalent Neural Network
class PyTorchNet(nn.Module):
    def __init__(self):
        super(PyTorchNet, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)  # PyTorch CrossEntropyLoss expects raw logits
        return x


def run_benchmark():
    print("=" * 70)
    print("   TinyML (NumPy Scratch) vs PyTorch Benchmark on MNIST")
    print("=" * 70)

    # 1. Load Dataset
    X_train, y_train, X_test, y_test = load_mnist(normalize=True)

    epochs = 10
    batch_size = 64
    lr = 0.1
    momentum = 0.9

    # ---------------------------------------------------------
    # A. Train TinyML Model
    # ---------------------------------------------------------
    print("\n[1/2] Training TinyML (NumPy from Scratch)...")
    np.random.seed(42)
    tinyml_model = Sequential([
        Dense(784, 128, initializer='he'),
        ReLU(),
        Dense(128, 10, initializer='he'),
        Softmax()
    ])
    tinyml_model.compile(loss=CrossEntropyLoss(), optimizer=SGD(learning_rate=lr, momentum=momentum))

    tinyml_start = time.time()
    tinyml_history = tinyml_model.fit(
        X_train, y_train, 
        epochs=epochs, 
        batch_size=batch_size, 
        validation_data=(X_test, y_test),
        verbose=False
    )
    tinyml_time = time.time() - tinyml_start
    tinyml_final_acc = accuracy_score(y_test, tinyml_model.predict_classes(X_test)) * 100
    print(f"  TinyML Total Time: {tinyml_time:.2f}s | Avg Time/Epoch: {tinyml_time/epochs:.2f}s | Final Test Acc: {tinyml_final_acc:.2f}%")

    # ---------------------------------------------------------
    # B. Train PyTorch Model
    # ---------------------------------------------------------
    print("\n[2/2] Training PyTorch Equivalent Model...")
    torch.manual_seed(42)
    
    # Prepare PyTorch Tensors & DataLoaders
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    torch_model = PyTorchNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(torch_model.parameters(), lr=lr, momentum=momentum)

    torch_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    torch_start = time.time()
    for epoch in range(1, epochs + 1):
        torch_model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = torch_model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_x.size(0)
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
            
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        torch_history['train_loss'].append(epoch_loss)
        torch_history['train_acc'].append(epoch_acc)

        # Validation evaluation
        torch_model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                outputs = torch_model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()

        val_loss /= val_total
        val_acc = val_correct / val_total
        torch_history['val_loss'].append(val_loss)
        torch_history['val_acc'].append(val_acc)

    torch_time = time.time() - torch_start
    torch_final_acc = torch_history['val_acc'][-1] * 100
    print(f"  PyTorch Total Time: {torch_time:.2f}s | Avg Time/Epoch: {torch_time/epochs:.2f}s | Final Test Acc: {torch_final_acc:.2f}%")

    # ---------------------------------------------------------
    # C. Plot Benchmark Comparison Curves
    # ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, epochs + 1)

    # Loss comparison
    ax1.plot(epochs_range, tinyml_history['val_loss'], 'o-', label=f'TinyML (Scratch NumPy)', color='#e74c3c', linewidth=2)
    ax1.plot(epochs_range, torch_history['val_loss'], 's--', label=f'PyTorch C++ Backend', color='#2980b9', linewidth=2)
    ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Cross-Entropy Loss', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=11)

    # Accuracy comparison
    tinyml_val_acc_pct = [acc * 100 for acc in tinyml_history['val_acc']]
    torch_val_acc_pct = [acc * 100 for acc in torch_history['val_acc']]
    ax2.plot(epochs_range, tinyml_val_acc_pct, 'o-', label=f'TinyML Scratch (Acc: {tinyml_final_acc:.2f}%)', color='#27ae60', linewidth=2)
    ax2.plot(epochs_range, torch_val_acc_pct, 's--', label=f'PyTorch (Acc: {torch_final_acc:.2f}%)', color='#8e44ad', linewidth=2)
    ax2.set_title('Validation Accuracy (%) Comparison', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    bench_path = os.path.join(results_dir, 'tinyml_vs_pytorch_benchmark.png')
    plt.savefig(bench_path, dpi=300)
    plt.close()
    print(f"\nSaved benchmark comparison plot to {bench_path}")

    # Summary Table
    print("\n" + "=" * 70)
    print("                     BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"{'Framework':<20} | {'Total Time':<12} | {'Time/Epoch':<12} | {'Test Accuracy':<12}")
    print("-" * 70)
    print(f"{'TinyML (Scratch NumPy)':<20} | {tinyml_time:<10.2f}s | {tinyml_time/epochs:<10.2f}s | {tinyml_final_acc:<11.2f}%")
    print(f"{'PyTorch (C++ Engine)':<20} | {torch_time:<10.2f}s | {torch_time/epochs:<10.2f}s | {torch_final_acc:<11.2f}%")
    print("=" * 70)


if __name__ == '__main__':
    run_benchmark()
