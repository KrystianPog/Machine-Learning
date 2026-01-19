# MNIST Classification with PyTorch

## Overview

Build and train a neural network to classify handwritten digits (0-9) from the MNIST dataset.

**Goal:** Achieve ≥ 95% accuracy on the test set.

---

## Setup

```bash
pip install torch torchvision matplotlib
```

---

## Provided Code

### `src/data.py`

```python
"""Data loading utilities."""
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def load_mnist(batch_size=64):
    """Load MNIST dataset. Returns (train_loader, test_loader)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test = datasets.MNIST('./data', train=False, download=True, transform=transform)
    
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=batch_size, shuffle=False))
```

---

## Exercise 1: Neural Network

Create a neural network for digit classification.

Your model should accept MNIST images and output class predictions. Design choices (number of layers, layer sizes, activation functions) are up to you.

---

## Exercise 2: Training

Implement training and evaluation code.

You need to:
- Train the model on the training set
- Evaluate accuracy on the test set
- Track training progress (loss, accuracy over epochs)

---

## Exercise 3: Experiments

Explore how different choices affect performance.

Investigate at least:
- Network architecture (size, depth)
- Learning rate
- Training duration

Present your findings with tables or plots.

---

## Grading

| Component | Criteria |
|-----------|----------|
| Exercise 1 | Model works correctly |
| Exercise 2 | Training achieves ≥95% accuracy |
| Exercise 3 | Meaningful experiments with observations |

---

## Optional Tasks

### Optional 1: Flexible Architecture

Create a model that can be configured with different architectures (e.g., variable number of layers, different sizes).

Compare multiple configurations and report findings.

---

### Optional 2: Hardest Digits

Find images in the test set where your model struggles most.

For each problematic image:
1. Display the image with prediction details
2. **Write 2-3 sentences explaining WHY this specific image is hard** — examine the actual handwriting and describe what makes it ambiguous

This requires visual analysis, not just code.

---

## Ideas for Exploration

- Regularization (dropout, etc.)
- Different optimizers
- Learning rate scheduling
- Early stopping
- Model checkpointing

---

## Tips

- Check tensor shapes when debugging: `print(x.shape)`
- Remember `model.train()` vs `model.eval()` modes
- Don't forget to zero gradients each step
