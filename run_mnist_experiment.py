"""
Script to train TinyML on MNIST, compute metrics, and save visualization plots into results/ directory.
"""

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# Ensure src directory is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from tinyml import Sequential, Dense, ReLU, Softmax, CrossEntropyLoss, SGD, load_mnist, accuracy_score


def run_experiment():
    # Ensure results directory exists
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    print("=" * 60)
    print("   TinyML — MNIST Neural Network Training & Evaluation")
    print("=" * 60)

    # 1. Load Dataset
    X_train, y_train, X_test, y_test = load_mnist(normalize=True)
    
    # 2. Build Model
    model = Sequential([
        Dense(input_dim=784, output_dim=128, initializer='he'),
        ReLU(),
        Dense(input_dim=128, output_dim=10, initializer='he'),
        Softmax()
    ])

    optimizer = SGD(learning_rate=0.1, momentum=0.9)
    loss_fn = CrossEntropyLoss()
    model.compile(loss=loss_fn, optimizer=optimizer)

    # 3. Train Model
    epochs = 10
    batch_size = 64
    print(f"\nTraining for {epochs} epochs...")
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train, 
        epochs=epochs, 
        batch_size=batch_size, 
        validation_data=(X_test, y_test),
        verbose=True
    )
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds.")

    # 4. Plot Learning Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs_range = range(1, epochs + 1)
    ax1.plot(epochs_range, history['train_loss'], 'o-', label='Train Loss', color='#2b5c8f', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], 's--', label='Validation Loss', color='#e74c3c', linewidth=2)
    ax1.set_title('Cross-Entropy Loss vs Epochs', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=11)

    train_acc_pct = [acc * 100 for acc in history['train_acc']]
    val_acc_pct = [acc * 100 for acc in history['val_acc']]
    ax2.plot(epochs_range, train_acc_pct, 'o-', label='Train Accuracy', color='#27ae60', linewidth=2)
    ax2.plot(epochs_range, val_acc_pct, 's--', label='Validation Accuracy', color='#8e44ad', linewidth=2)
    ax2.set_title('Classification Accuracy (%) vs Epochs', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    curves_path = os.path.join(results_dir, 'mnist_learning_curves.png')
    plt.savefig(curves_path, dpi=300)
    plt.close()
    print(f"Saved learning curves to {curves_path}")

    # 5. Predict Test Set
    test_preds = model.predict_classes(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")

    # 6. Plot Sample Predictions
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    fig.suptitle('TinyML MNIST Model Predictions', fontsize=16, fontweight='bold')
    
    # Pick 15 test samples
    sample_indices = np.random.choice(len(X_test), 15, replace=False)
    for idx, ax in zip(sample_indices, axes.flat):
        img = X_test[idx].reshape(28, 28)
        true_lbl = y_test[idx]
        pred_lbl = test_preds[idx]
        
        ax.imshow(img, cmap='gray')
        color = 'green' if true_lbl == pred_lbl else 'red'
        ax.set_title(f"True: {true_lbl} | Pred: {pred_lbl}", color=color, fontweight='bold', fontsize=11)
        ax.axis('off')

    plt.tight_layout()
    preds_path = os.path.join(results_dir, 'mnist_sample_predictions.png')
    plt.savefig(preds_path, dpi=300)
    plt.close()
    print(f"Saved sample predictions plot to {preds_path}")

    # 7. Plot Confusion Matrix
    cm = confusion_matrix(y_test, test_preds)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(10),
           yticks=np.arange(10),
           xticklabels=range(10),
           yticklabels=range(10),
           title='MNIST Confusion Matrix (TinyML)',
           ylabel='True Label',
           xlabel='Predicted Label')
    
    # Annotate numbers in confusion matrix grid
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=9)
                    
    plt.tight_layout()
    cm_path = os.path.join(results_dir, 'mnist_confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")

    return test_acc, history


if __name__ == '__main__':
    run_experiment()
