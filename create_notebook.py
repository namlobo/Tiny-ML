import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# TinyML: Neural Network from Scratch on MNIST Dataset\n",
    "\n",
    "Welcome to the interactive demonstration notebook for **TinyML** — a fully-connected neural network framework built from scratch using **Python and NumPy**.\n",
    "\n",
    "### Objectives\n",
    "1. Load and preprocess the MNIST handwritten digit dataset (70,000 images).\n",
    "2. Construct a 2-layer neural network (784 -> 128 -> 10) with ReLU and Softmax activations.\n",
    "3. Train the model using Stochastic Gradient Descent with Momentum and Categorical Cross-Entropy Loss.\n",
    "4. Visualize learning curves (loss and accuracy over epochs).\n",
    "5. Evaluate classification performance via sample predictions and a confusion matrix."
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
    "from sklearn.metrics import confusion_matrix, classification_report\n",
    "\n",
    "# Add src to Python path\n",
    "sys.path.insert(0, os.path.abspath('../src'))\n",
    "\n",
    "from tinyml import Sequential, Dense, ReLU, Softmax, CrossEntropyLoss, SGD, load_mnist, accuracy_score\n",
    "\n",
    "# Set random seed for reproducibility\n",
    "np.random.seed(42)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Load and Preprocess Dataset\n",
    "We load the MNIST dataset automatically via `scikit-learn`'s `fetch_openml`. Pixel values in $[0, 255]$ are normalized to $[0.0, 1.0]$ for stable gradient propagation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, y_train, X_test, y_test = load_mnist(normalize=True)\n",
    "print(f\"Training set shape:   X={X_train.shape}, y={y_train.shape}\")\n",
    "print(f\"Test set shape:       X={X_test.shape}, y={y_test.shape}\")\n",
    "print(f\"Pixel intensity range: [{X_train.min():.2f}, {X_train.max():.2f}]\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Visualize Raw Data Samples"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, axes = plt.subplots(2, 5, figsize=(12, 5))\n",
    "for i, ax in enumerate(axes.flat):\n",
    "    img = X_train[i].reshape(28, 28)\n",
    "    ax.imshow(img, cmap='gray')\n",
    "    ax.set_title(f\"Label: {y_train[i]}\", fontsize=11, fontweight='bold')\n",
    "    ax.axis('off')\n",
    "plt.suptitle('Sample MNIST Handwritten Digits', fontsize=14, fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Define and Compile Neural Network Architecture"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "model = Sequential([\n",
    "    Dense(input_dim=784, output_dim=128, initializer='he'),\n",
    "    ReLU(),\n",
    "    Dense(input_dim=128, output_dim=10, initializer='he'),\n",
    "    Softmax()\n",
    "])\n",
    "\n",
    "optimizer = SGD(learning_rate=0.1, momentum=0.9)\n",
    "loss_fn = CrossEntropyLoss()\n",
    "model.compile(loss=loss_fn, optimizer=optimizer)\n",
    "print(\"Model successfully compiled!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Train the Model"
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
    "\n",
    "start_time = time.time()\n",
    "history = model.fit(\n",
    "    X_train, y_train, \n",
    "    epochs=epochs, \n",
    "    batch_size=batch_size, \n",
    "    validation_data=(X_test, y_test),\n",
    "    verbose=True\n",
    ")\n",
    "print(f\"\\nTraining finished in {time.time() - start_time:.2f} seconds.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Learning Curves Visualization"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
    "\n",
    "epochs_range = range(1, epochs + 1)\n",
    "ax1.plot(epochs_range, history['train_loss'], 'o-', label='Train Loss', color='#2b5c8f', linewidth=2)\n",
    "ax1.plot(epochs_range, history['val_loss'], 's--', label='Validation Loss', color='#e74c3c', linewidth=2)\n",
    "ax1.set_title('Cross-Entropy Loss vs Epochs', fontsize=14, fontweight='bold')\n",
    "ax1.set_xlabel('Epoch', fontsize=12)\n",
    "ax1.set_ylabel('Loss', fontsize=12)\n",
    "ax1.grid(True, linestyle='--', alpha=0.6)\n",
    "ax1.legend(fontsize=11)\n",
    "\n",
    "train_acc_pct = [acc * 100 for acc in history['train_acc']]\n",
    "val_acc_pct = [acc * 100 for acc in history['val_acc']]\n",
    "ax2.plot(epochs_range, train_acc_pct, 'o-', label='Train Accuracy', color='#27ae60', linewidth=2)\n",
    "ax2.plot(epochs_range, val_acc_pct, 's--', label='Validation Accuracy', color='#8e44ad', linewidth=2)\n",
    "ax2.set_title('Accuracy (%) vs Epochs', fontsize=14, fontweight='bold')\n",
    "ax2.set_xlabel('Epoch', fontsize=12)\n",
    "ax2.set_ylabel('Accuracy (%)', fontsize=12)\n",
    "ax2.grid(True, linestyle='--', alpha=0.6)\n",
    "ax2.legend(fontsize=11)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Model Predictions & Confusion Matrix"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "test_preds = model.predict_classes(X_test)\n",
    "test_acc = accuracy_score(y_test, test_preds)\n",
    "print(f\"Final Test Accuracy: {test_acc * 100:.2f}%\")\n",
    "\n",
    "# Classification report\n",
    "print(\"\\nClassification Report:\")\n",
    "print(classification_report(y_test, test_preds))\n",
    "\n",
    "# Confusion Matrix Plot\n",
    "cm = confusion_matrix(y_test, test_preds)\n",
    "fig, ax = plt.subplots(figsize=(8, 7))\n",
    "im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)\n",
    "ax.figure.colorbar(im, ax=ax)\n",
    "ax.set(xticks=np.arange(10), yticks=np.arange(10),\n",
    "       xticklabels=range(10), yticklabels=range(10),\n",
    "       title='MNIST Confusion Matrix (TinyML)',\n",
    "       ylabel='True Label', xlabel='Predicted Label')\n",
    "\n",
    "thresh = cm.max() / 2.\n",
    "for i in range(10):\n",
    "    for j in range(10):\n",
    "        ax.text(j, i, format(cm[i, j], 'd'), ha=\"center\", va=\"center\",\n",
    "                color=\"white\" if cm[i, j] > thresh else \"black\", fontsize=9)\n",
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
with open('d:/projects/ML/Tiny-ML/notebooks/01_mnist_scratch.ipynb', 'w') as f:
    json.dump(notebook_content, f, indent=1)

print("Created notebooks/01_mnist_scratch.ipynb successfully!")
