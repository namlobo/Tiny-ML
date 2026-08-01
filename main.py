"""
Main entry point script for training TinyML Neural Network on MNIST.
"""

import sys
import os
import time
import numpy as np

# Ensure src directory is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from tinyml import Sequential, Dense, ReLU, Softmax, CrossEntropyLoss, SGD, load_mnist, accuracy_score


def main():
    print("=" * 60)
    print("   TinyML — Fully-Connected Neural Network from Scratch")
    print("=" * 60)
    
    # 1. Load Dataset
    X_train, y_train, X_test, y_test = load_mnist(normalize=True)
    
    # 2. Build Neural Network Architecture
    # Architecture: 784 -> 128 (ReLU) -> 10 (Softmax)
    print("\nConstructing Neural Network Architecture:")
    model = Sequential([
        Dense(input_dim=784, output_dim=128, initializer='he'),
        ReLU(),
        Dense(input_dim=128, output_dim=10, initializer='he'),
        Softmax()
    ])
    print("  [Layer 1] Dense (784 -> 128)")
    print("  [Layer 2] ReLU Activation")
    print("  [Layer 3] Dense (128 -> 10)")
    print("  [Layer 4] Softmax Activation")

    # 3. Compile Model
    optimizer = SGD(learning_rate=0.1, momentum=0.9)
    loss_fn = CrossEntropyLoss()
    model.compile(loss=loss_fn, optimizer=optimizer)

    # 4. Train Model
    epochs = 5
    batch_size = 64
    print(f"\nTraining model for {epochs} epochs (batch_size={batch_size}, lr=0.1, momentum=0.9)...")
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train, 
        epochs=epochs, 
        batch_size=batch_size, 
        validation_data=(X_test, y_test),
        verbose=True
    )
    
    elapsed_time = time.time() - start_time
    print(f"\nTraining finished in {elapsed_time:.2f} seconds.")

    # 5. Evaluate Final Accuracy on Test Set
    test_preds = model.predict_classes(X_test)
    final_acc = accuracy_score(y_test, test_preds)
    print("=" * 60)
    print(f"Final Test Accuracy: {final_acc * 100:.2f}%")
    print("=" * 60)


if __name__ == '__main__':
    main()
