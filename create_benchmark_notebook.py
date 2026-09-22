import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# TinyML vs PyTorch: Performance & Architectural Benchmark\n",
    "\n",
    "In this notebook, we perform a side-by-side benchmarking analysis comparing our custom **TinyML (NumPy from Scratch)** framework against **PyTorch**.\n",
    "\n",
    "### Benchmark Dimensions\n",
    "1. **Mathematical Equivalence**: Identical model architecture ($784 \\rightarrow 128 \\rightarrow 10$), loss metric (Cross-Entropy), optimizer (SGD + Momentum $0.9$, $lr=0.1$), and hyperparameter choices.\n",
    "2. **Accuracy & Convergence**: Training and validation loss/accuracy progression.\n",
    "3. **Execution Speed**: Per-epoch training runtime and CPU computational overhead.\n",
    "4. **Abstraction Level**: Lines of code, explicit autograd vs manual derivative implementations."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\n",
    "import os\n",
    "import time\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.optim as optim\n",
    "from torch.utils.data import DataLoader, TensorDataset\n",
    "\n",
    "# Ensure src is in Python path\n",
    "sys.path.insert(0, os.path.abspath('../src'))\n",
    "from tinyml import Sequential, Dense, ReLU, Softmax, CrossEntropyLoss, SGD, load_mnist, accuracy_score"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Load Dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, y_train, X_test, y_test = load_mnist(normalize=True)\n",
    "print(f\"Loaded MNIST dataset: Train={X_train.shape}, Test={X_test.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Train Custom TinyML (NumPy Scratch Implementation)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "epochs = 10\n",
    "batch_size = 64\n",
    "lr = 0.1\n",
    "momentum = 0.9\n",
    "\n",
    "np.random.seed(42)\n",
    "tinyml_model = Sequential([\n",
    "    Dense(784, 128, initializer='he'),\n",
    "    ReLU(),\n",
    "    Dense(128, 10, initializer='he'),\n",
    "    Softmax()\n",
    "])\n",
    "tinyml_model.compile(loss=CrossEntropyLoss(), optimizer=SGD(learning_rate=lr, momentum=momentum))\n",
    "\n",
    "tinyml_start = time.time()\n",
    "tinyml_history = tinyml_model.fit(\n",
    "    X_train, y_train, \n",
    "    epochs=epochs, \n",
    "    batch_size=batch_size, \n",
    "    validation_data=(X_test, y_test),\n",
    "    verbose=True\n",
    ")\n",
    "tinyml_time = time.time() - tinyml_start\n",
    "tinyml_acc = accuracy_score(y_test, tinyml_model.predict_classes(X_test)) * 100\n",
    "print(f\"\\nTinyML Finished in {tinyml_time:.2f}s | Final Test Accuracy: {tinyml_acc:.2f}%\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Train Equivalent PyTorch Model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "class PyTorchNet(nn.Module):\n",
    "    def __init__(self):\n",
    "        super(PyTorchNet, self).__init__()\n",
    "        self.fc1 = nn.Linear(784, 128)\n",
    "        self.relu = nn.ReLU()\n",
    "        self.fc2 = nn.Linear(128, 10)\n",
    "\n",
    "    def forward(self, x):\n",
    "        return self.fc2(self.relu(self.fc1(x)))\n",
    "\n",
    "torch.manual_seed(42)\n",
    "train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))\n",
    "test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))\n",
    "\n",
    "train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)\n",
    "test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)\n",
    "\n",
    "torch_model = PyTorchNet()\n",
    "criterion = nn.CrossEntropyLoss()\n",
    "optimizer = optim.SGD(torch_model.parameters(), lr=lr, momentum=momentum)\n",
    "\n",
    "torch_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}\n",
    "\n",
    "torch_start = time.time()\n",
    "for epoch in range(1, epochs + 1):\n",
    "    torch_model.train()\n",
    "    running_loss, correct, total = 0.0, 0, 0\n",
    "    for bx, by in train_loader:\n",
    "        optimizer.zero_grad()\n",
    "        out = torch_model(bx)\n",
    "        loss = criterion(out, by)\n",
    "        loss.backward()\n",
    "        optimizer.step()\n",
    "        running_loss += loss.item() * bx.size(0)\n",
    "        _, pred = torch.max(out, 1)\n",
    "        total += by.size(0)\n",
    "        correct += (pred == by).sum().item()\n",
    "        \n",
    "    torch_history['train_loss'].append(running_loss / total)\n",
    "    torch_history['train_acc'].append(correct / total)\n",
    "\n",
    "    # Validation pass\n",
    "    torch_model.eval()\n",
    "    val_loss, val_correct, val_total = 0.0, 0, 0\n",
    "    with torch.no_grad():\n",
    "        for bx, by in test_loader:\n",
    "            out = torch_model(bx)\n",
    "            loss = criterion(out, by)\n",
    "            val_loss += loss.item() * bx.size(0)\n",
    "            _, pred = torch.max(out, 1)\n",
    "            val_total += by.size(0)\n",
    "            val_correct += (pred == by).sum().item()\n",
    "            \n",
    "    torch_history['val_loss'].append(val_loss / val_total)\n",
    "    torch_history['val_acc'].append(val_correct / val_total)\n",
    "    print(f\"Epoch {epoch:02d}/{epochs:02d} | PyTorch Val Loss: {val_loss/val_total:.4f} | Val Acc: {val_correct/val_total*100:.2f}%\")\n",
    "\n",
    "torch_time = time.time() - torch_start\n",
    "torch_acc = torch_history['val_acc'][-1] * 100\n",
    "print(f\"\\nPyTorch Finished in {torch_time:.2f}s | Final Test Accuracy: {torch_acc:.2f}%\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Benchmark Visualizations & Comparison"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
    "epochs_range = range(1, epochs + 1)\n",
    "\n",
    "ax1.plot(epochs_range, tinyml_history['val_loss'], 'o-', label='TinyML (Scratch NumPy)', color='#e74c3c', linewidth=2)\n",
    "ax1.plot(epochs_range, torch_history['val_loss'], 's--', label='PyTorch C++ Backend', color='#2980b9', linewidth=2)\n",
    "ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')\n",
    "ax1.set_xlabel('Epoch', fontsize=12)\n",
    "ax1.set_ylabel('Loss', fontsize=12)\n",
    "ax1.grid(True, linestyle='--', alpha=0.6)\n",
    "ax1.legend(fontsize=11)\n",
    "\n",
    "ax2.plot(epochs_range, [a * 100 for a in tinyml_history['val_acc']], 'o-', label=f'TinyML ({tinyml_acc:.2f}%)', color='#27ae60', linewidth=2)\n",
    "ax2.plot(epochs_range, [a * 100 for a in torch_history['val_acc']], 's--', label=f'PyTorch ({torch_acc:.2f}%)', color='#8e44ad', linewidth=2)\n",
    "ax2.set_title('Validation Accuracy (%) Comparison', fontsize=14, fontweight='bold')\n",
    "ax2.set_xlabel('Epoch', fontsize=12)\n",
    "ax2.set_ylabel('Accuracy (%)', fontsize=12)\n",
    "ax2.grid(True, linestyle='--', alpha=0.6)\n",
    "ax2.legend(fontsize=11)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

os.makedirs('d:/projects/ML/Tiny-ML/notebooks', exist_ok=True)
with open('d:/projects/ML/Tiny-ML/notebooks/02_pytorch_benchmark.ipynb', 'w') as f:
    json.dump(notebook_content, f, indent=1)

print("Created notebooks/02_pytorch_benchmark.ipynb successfully!")
