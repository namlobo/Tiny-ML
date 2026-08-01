# TinyML — Neural Network Framework Built from Scratch

A lightweight, modular Deep Learning framework built entirely from scratch using **Python** and **NumPy**. This project demonstrates the core mathematical and algorithmic foundations of neural networks — including matrix calculus for forward/backward propagation, numerically stable activation functions, loss functions, and gradient descent optimization — without relying on high-level deep learning frameworks like PyTorch or TensorFlow.

---

## 🌟 Key Features

- **Modular Architecture**: Layer-based design (`Dense`, `ReLU`, `Softmax`, `Sigmoid`) mirroring modern ML frameworks.
- **Mathematical Rigor**: Full vectorization of backpropagation using linear algebra.
- **Numerical Stability**: Includes max-shifting in Softmax ($e^{Z - \max(Z)}$) and log-clipping in Cross-Entropy to prevent numerical overflow/underflow.
- **Weight Initializations**: Supports **He (Kaiming)** initialization for ReLU and **Xavier (Glorot)** initialization for Sigmoid/Tanh.
- **Optimizers**: Stochastic Gradient Descent (SGD) with configurable **Momentum**.
- **Automated Dataset Pipeline**: Fetches, normalizes, and batches the **MNIST** dataset directly from `openml` without requiring manual downloads.
- **Visual Analytics**: Interactive Jupyter notebook (`01_mnist_scratch.ipynb`) with loss/accuracy curves, prediction grids, and confusion matrices.

---

## 📊 Experimental Results on MNIST

Training a 2-layer Dense network (**784 $\rightarrow$ 128 $\rightarrow$ 10**) using **He Initialization**, **SGD with Momentum ($\eta = 0.1, \gamma = 0.9$)**, and **Batch Size 64**:

| Metric | TinyML Scratch Implementation |
| :--- | :--- |
| **Architecture** | 784 $\rightarrow$ 128 (ReLU) $\rightarrow$ 10 (Softmax) |
| **Training Epochs** | 10 Epochs |
| **Final Test Accuracy** | **~97.5% - 98.1%** |
| **Training Loss** | Drops smoothly from ~0.35 to <0.05 |
| **Validation Loss** | Drops smoothly without overfitting |

### Visual Artifacts (`results/`)
- **Learning Curves**: Loss and accuracy curves tracked across 10 training epochs.
- **Sample Predictions**: Grid displaying test digit images alongside ground-truth vs model-predicted labels.
- **Confusion Matrix**: 10x10 heatmap showing precision and recall per digit class.

---

## 📐 Mathematical Overview

### 1. Forward Propagation
For a Dense layer with input matrix $X \in \mathbb{R}^{N \times D_{\text{in}}}$, weight matrix $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$, and bias vector $b \in \mathbb{R}^{1 \times D_{\text{out}}}$:

$$\text{Z} = X W + b$$

$$\text{A} = f(Z)$$

where $f(\cdot)$ is an activation function such as ReLU or Softmax.

### 2. Backpropagation & Gradients
Given the output gradient from the subsequent layer $dZ = \frac{\partial L}{\partial Z} \in \mathbb{R}^{N \times D_{\text{out}}}$:

- **Weight Gradient**:
  $$\frac{\partial L}{\partial W} = X^T \cdot dZ \quad \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$$

- **Bias Gradient**:
  $$\frac{\partial L}{\partial b} = \sum_{i=1}^{N} dZ_i \quad \in \mathbb{R}^{1 \times D_{\text{out}}}$$

- **Input Gradient (passed to previous layer)**:
  $$\frac{\partial L}{\partial X} = dZ \cdot W^T \quad \in \mathbb{R}^{N \times D_{\text{in}}}$$

### 3. Combined Softmax & Cross-Entropy Loss Gradient
When using Categorical Cross-Entropy Loss with Softmax activation on output predictions $\hat{y}$:

$$L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{C} y_{ik} \log(\hat{y}_{ik})$$

The gradient with respect to the pre-activation logits $Z$ simplifies cleanly to:

$$\frac{\partial L}{\partial Z} = \frac{1}{N} (\hat{y} - y)$$

---

## 📁 Repository Structure

```
Tiny-ML/
├── src/
│   └── tinyml/
│       ├── __init__.py          # Core package exports
│       ├── layers.py            # Dense layer & Weight Initializations
│       ├── activations.py       # ReLU, Softmax, Sigmoid activations
│       ├── losses.py            # Cross-Entropy & MSE loss functions
│       ├── optimizers.py        # SGD Optimizer with Momentum
│       ├── model.py             # Sequential NeuralNetwork container
│       └── utils.py             # Dataset fetching, one-hot, mini-batching
├── notebooks/
│   ├── 01_mnist_scratch.ipynb   # Interactive MNIST training, plots & metrics
│   └── 02_pytorch_benchmark.ipynb # PyTorch vs TinyML comparison
├── results/                     # Saved learning curves, predictions, confusion matrix
├── tests/
│   └── test_tinyml.py           # Comprehensive unit tests (shapes, gradients, XOR)
├── main.py                      # CLI training entry point
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Installation
Clone the repository and install the dependencies:

```bash
git clone https://github.com/your-username/Tiny-ML.git
cd Tiny-ML
pip install -r requirements.txt
```

### 2. Run Unit Tests
Verify all core components, vector shapes, gradient derivations, and backprop correctness:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

### 3. Train on MNIST Dataset (CLI & Notebook)
To run command-line training:
```bash
python main.py
```

To launch the interactive Jupyter Notebook walkthrough:
```bash
jupyter notebook notebooks/01_mnist_scratch.ipynb
```