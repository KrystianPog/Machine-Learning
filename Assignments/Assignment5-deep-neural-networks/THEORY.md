# PyTorch Fundamentals for Neural Networks

## Overview

This document covers the PyTorch concepts you need to build and train neural networks. It's designed as a practical introduction - read it before starting the exercises.

**Reading time:** ~25 minutes

**Contents:**
1. [What is PyTorch?](#1-what-is-pytorch)
2. [Tensors](#2-tensors)
3. [Automatic Differentiation](#3-automatic-differentiation)
4. [Building Neural Networks](#4-building-neural-networks)
5. [Training Loop](#5-the-training-loop)
6. [Data Loading](#6-data-loading)
7. [The MNIST Dataset](#7-the-mnist-dataset)
8. [Tips and Best Practices](#8-tips-and-best-practices)

---

## 1. What is PyTorch?

PyTorch is an open-source deep learning library developed by Meta (Facebook). It's the most popular framework for deep learning research and increasingly used in industry.

### Why PyTorch?

| Feature | Benefit |
|---------|---------|
| **Dynamic graphs** | Build networks on-the-fly, easier debugging |
| **Pythonic** | Feels natural, uses standard Python constructs |
| **NumPy-like** | Familiar API if you know NumPy |
| **Automatic differentiation** | Computes gradients automatically |
| **GPU support** | Same code runs on CPU or GPU |

### Core Components

```
PyTorch
├── torch          # Tensor library (like NumPy with GPU support)
├── torch.autograd # Automatic differentiation
├── torch.nn       # Neural network layers and losses
├── torch.optim    # Optimizers (SGD, Adam, etc.)
└── torch.utils    # Data loading utilities
```

### Installation

```bash
# CPU version (recommended for this lab)
pip install torch torchvision

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__}')"
```

---

## 2. Tensors

Tensors are the fundamental data structure in PyTorch - multi-dimensional arrays that can run on GPUs.

### 2.1 What is a Tensor?

Think of tensors as generalizations of familiar structures:

| Dimensions | Name | Example | Shape |
|------------|------|---------|-------|
| 0D | Scalar | `5` | `()` |
| 1D | Vector | `[1, 2, 3]` | `(3,)` |
| 2D | Matrix | `[[1,2], [3,4]]` | `(2, 2)` |
| 3D | 3D Tensor | Batch of matrices | `(batch, rows, cols)` |
| 4D | 4D Tensor | Batch of images | `(batch, channels, height, width)` |

### 2.2 Creating Tensors

```python
import torch

# From Python data
x = torch.tensor([1.0, 2.0, 3.0])           # 1D tensor (vector)
y = torch.tensor([[1, 2], [3, 4]])          # 2D tensor (matrix)

# Initialized tensors
zeros = torch.zeros(3, 4)                    # 3×4 of zeros
ones = torch.ones(2, 3)                      # 2×3 of ones
rand = torch.rand(2, 3)                      # Uniform random [0, 1)
randn = torch.randn(2, 3)                    # Normal distribution (μ=0, σ=1)

# Sequences
arange = torch.arange(0, 10, 2)              # [0, 2, 4, 6, 8]
linspace = torch.linspace(0, 1, 5)           # [0.0, 0.25, 0.5, 0.75, 1.0]

# Like another tensor (same shape, dtype, device)
x_zeros = torch.zeros_like(x)                # Same shape as x, filled with zeros
```

### 2.3 Tensor Properties

```python
x = torch.randn(3, 4, 5)

print(x.shape)      # torch.Size([3, 4, 5]) - dimensions
print(x.ndim)       # 3 - number of dimensions
print(x.dtype)      # torch.float32 - data type
print(x.device)     # cpu or cuda:0
print(x.numel())    # 60 - total number of elements (3×4×5)
```

### 2.4 Basic Operations

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

# Arithmetic (element-wise)
a + b              # tensor([5., 7., 9.])
a - b              # tensor([-3., -3., -3.])
a * b              # tensor([4., 10., 18.])
a / b              # tensor([0.25, 0.4, 0.5])
a ** 2             # tensor([1., 4., 9.])

# Useful functions
torch.sum(a)       # tensor(6.) - sum all elements
torch.mean(a)      # tensor(2.) - average
torch.max(a)       # tensor(3.) - maximum
torch.min(a)       # tensor(1.) - minimum
torch.sqrt(a)      # tensor([1.0, 1.414, 1.732])

# Matrix multiplication
A = torch.randn(3, 4)
B = torch.randn(4, 5)
C = A @ B          # Result shape: (3, 5)
# Equivalent: C = torch.matmul(A, B)
```

### 2.5 Reshaping Tensors

```python
x = torch.arange(12)  # tensor([0, 1, 2, ..., 11])

# Reshape
x.view(3, 4)          # 3 rows, 4 columns
x.view(4, 3)          # 4 rows, 3 columns
x.view(2, 2, 3)       # 3D tensor

# Use -1 to infer one dimension
x.view(3, -1)         # Shape (3, 4) - PyTorch figures out 4
x.view(-1, 6)         # Shape (2, 6)
x.view(-1)            # Flatten to 1D

# Flatten (useful for images → fully connected layer)
img = torch.randn(32, 1, 28, 28)   # Batch of 32 images
flat = img.view(32, -1)             # Shape (32, 784)
# Or use: flat = img.flatten(start_dim=1)
```

### 2.6 Indexing and Slicing

```python
x = torch.arange(12).view(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])

x[0]            # First row: tensor([0, 1, 2, 3])
x[0, 2]         # Element at row 0, col 2: tensor(2)
x[:, 1]         # Second column: tensor([1, 5, 9])
x[1:, 2:]       # Rows 1+, columns 2+: tensor([[6, 7], [10, 11]])
x[x > 5]        # All elements > 5: tensor([6, 7, 8, 9, 10, 11])
```

---

## 3. Automatic Differentiation

PyTorch can automatically compute gradients - essential for training neural networks.

### 3.1 The Problem

Training a neural network requires computing gradients of the loss with respect to all parameters. For millions of parameters, doing this manually is impossible.

**PyTorch's solution:** Track operations and compute gradients automatically.

### 3.2 How It Works

```python
# Create tensor with gradient tracking
x = torch.tensor([2.0], requires_grad=True)

# Perform operations (PyTorch builds a computation graph)
y = x ** 2 + 3 * x + 1    # y = x² + 3x + 1 = 4 + 6 + 1 = 11

# Compute gradient: dy/dx = 2x + 3 = 2(2) + 3 = 7
y.backward()

print(x.grad)  # tensor([7.])
```

### 3.3 Key Points

```python
# Gradients accumulate by default!
x = torch.tensor([1.0], requires_grad=True)

y = x * 2
y.backward()
print(x.grad)  # tensor([2.])

y = x * 3
y.backward()
print(x.grad)  # tensor([5.]) - gradients added! (2 + 3)

# Always zero gradients before new computation
x.grad.zero_()
y = x * 4
y.backward()
print(x.grad)  # tensor([4.]) - correct now
```

### 3.4 Disabling Gradient Tracking

During evaluation/inference, disable gradients to save memory:

```python
# Method 1: Context manager (recommended)
with torch.no_grad():
    output = model(input)

# Method 2: Decorator
@torch.no_grad()
def predict(model, x):
    return model(x)

# Method 3: Detach from graph
x_no_grad = x.detach()
```

---

## 4. Building Neural Networks

PyTorch's `torch.nn` module provides building blocks for neural networks.

### 4.1 Common Layers

```python
import torch.nn as nn

# Linear (fully connected) layer
# y = xW^T + b
nn.Linear(in_features=784, out_features=256)

# Activation functions
nn.ReLU()        # max(0, x) - most common for hidden layers
nn.Sigmoid()     # 1/(1+e^(-x)) - output in (0, 1)
nn.Tanh()        # tanh(x) - output in (-1, 1)
nn.Softmax(dim=1)  # Converts to probabilities (sums to 1)

# Regularization
nn.Dropout(p=0.5)      # Randomly zeros 50% of inputs during training
nn.BatchNorm1d(256)    # Normalizes activations

# Utility
nn.Flatten()     # Flattens input: (batch, C, H, W) → (batch, C*H*W)
```

### 4.2 Building with Sequential

For simple networks where layers are applied in sequence:

```python
model = nn.Sequential(
    nn.Flatten(),              # (batch, 1, 28, 28) → (batch, 784)
    nn.Linear(784, 256),       # First hidden layer
    nn.ReLU(),
    nn.Linear(256, 128),       # Second hidden layer
    nn.ReLU(),
    nn.Linear(128, 10)         # Output layer (10 classes)
)

# Use it
x = torch.randn(32, 1, 28, 28)
output = model(x)  # Shape: (32, 10)
```

### 4.3 Custom Network Class

For more control, subclass `nn.Module`:

```python
class MyNetwork(nn.Module):
    def __init__(self, hidden_size=256):
        super().__init__()  # Always call parent's __init__
        
        # Define layers
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 10)
    
    def forward(self, x):
        # Define how data flows through the network
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Create and use
model = MyNetwork(hidden_size=128)
output = model(torch.randn(32, 1, 28, 28))
```

### 4.4 Loss Functions

```python
# For multi-class classification (10 classes like MNIST)
criterion = nn.CrossEntropyLoss()
# Input: logits (batch, num_classes), NOT probabilities!
# Target: class indices (batch,) as integers

loss = criterion(outputs, labels)  # outputs: (32, 10), labels: (32,)

# For binary classification
criterion = nn.BCEWithLogitsLoss()  # Numerically stable

# For regression
criterion = nn.MSELoss()   # Mean Squared Error
criterion = nn.L1Loss()    # Mean Absolute Error
```

**Important:** `CrossEntropyLoss` applies softmax internally. Don't apply softmax yourself!

```python
# WRONG - softmax applied twice!
output = torch.softmax(model(x), dim=1)
loss = nn.CrossEntropyLoss()(output, y)

# CORRECT - let CrossEntropyLoss handle it
output = model(x)
loss = nn.CrossEntropyLoss()(output, y)  # output is raw logits
```

### 4.5 Inspecting Models

```python
model = MyNetwork(hidden_size=128)

# Print architecture
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# Access specific layer weights
print(model.fc1.weight.shape)  # torch.Size([128, 784])
print(model.fc1.bias.shape)    # torch.Size([128])
```

---

## 5. The Training Loop

Training a neural network follows a standard pattern.

### 5.1 Optimizers

Optimizers update model parameters based on gradients:

```python
import torch.optim as optim

# Stochastic Gradient Descent
optimizer = optim.SGD(model.parameters(), lr=0.01)

# SGD with momentum (helps escape local minima)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam (adaptive learning rates) - good default choice
optimizer = optim.Adam(model.parameters(), lr=0.001)

# RMSprop
optimizer = optim.RMSprop(model.parameters(), lr=0.001)
```

**Learning rate guidelines:**
- Adam: start with `lr=0.001`
- SGD: start with `lr=0.01`
- If loss explodes: decrease learning rate
- If learning is too slow: increase learning rate

### 5.2 Training One Epoch

```python
def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()  # Enable training mode (affects dropout, batchnorm)
    
    for images, labels in train_loader:
        # 1. Zero gradients from previous step
        optimizer.zero_grad()
        
        # 2. Forward pass: compute predictions
        outputs = model(images)
        
        # 3. Compute loss
        loss = criterion(outputs, labels)
        
        # 4. Backward pass: compute gradients
        loss.backward()
        
        # 5. Update weights
        optimizer.step()
```

**Why this order?**
1. `zero_grad()` - Clear accumulated gradients
2. Forward - Get predictions
3. Loss - Measure error
4. `backward()` - Compute ∂loss/∂weight for all weights
5. `step()` - Update: weight = weight - lr × gradient

### 5.3 Evaluation

```python
def evaluate(model, test_loader):
    model.eval()  # Disable dropout, use running stats for batchnorm
    correct = 0
    total = 0
    
    with torch.no_grad():  # Don't track gradients (saves memory)
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    accuracy = 100 * correct / total
    return accuracy
```

### 5.4 Full Training Loop

```python
def train(model, train_loader, test_loader, num_epochs=10, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        total_loss = 0
        
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        
        # Evaluation
        accuracy = evaluate(model, test_loader)
        
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f} - Accuracy: {accuracy:.2f}%")
```

---

## 6. Data Loading

PyTorch provides utilities for efficient data loading.

### 6.1 Dataset and DataLoader

```python
from torch.utils.data import Dataset, DataLoader

# Dataset: defines how to get one sample
# DataLoader: handles batching, shuffling, parallel loading
```

### 6.2 Using Built-in Datasets

```python
from torchvision import datasets, transforms

# Define preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),                     # PIL Image → Tensor, scales to [0, 1]
    transforms.Normalize((0.1307,), (0.3081,)) # Normalize with dataset statistics
])

# Load MNIST
train_dataset = datasets.MNIST(
    root='./data',       # Where to store data
    train=True,          # Training set
    download=True,       # Download if not present
    transform=transform  # Apply preprocessing
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,       # Samples per batch
    shuffle=True,        # Randomize order each epoch
    num_workers=0        # Parallel loading (0 = main process only)
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False        # No need to shuffle test data
)
```

### 6.3 Iterating Over Data

```python
# Get one batch
images, labels = next(iter(train_loader))
print(images.shape)  # torch.Size([64, 1, 28, 28])
print(labels.shape)  # torch.Size([64])

# Loop over all batches
for images, labels in train_loader:
    # Process batch...
    pass
```

---

## 7. The MNIST Dataset

MNIST is a classic benchmark dataset of handwritten digits.

### 7.1 Dataset Facts

| Property | Value |
|----------|-------|
| Task | Classify digits 0-9 |
| Training images | 60,000 |
| Test images | 10,000 |
| Image size | 28 × 28 pixels |
| Channels | 1 (grayscale) |
| Pixel values | 0-255 (normalized to ~[-0.42, 2.82]) |

### 7.2 Data Shapes

```python
# Single image from dataset
image, label = train_dataset[0]
print(image.shape)  # torch.Size([1, 28, 28]) - (channels, height, width)
print(label)        # 5 (integer label)

# Batch from DataLoader
images, labels = next(iter(train_loader))
print(images.shape)  # torch.Size([64, 1, 28, 28]) - (batch, channels, H, W)
print(labels.shape)  # torch.Size([64])

# For fully connected layer: flatten to 784
flat = images.view(64, -1)  # torch.Size([64, 784])
```

### 7.3 Visualizing Samples

```python
import matplotlib.pyplot as plt

# Get a batch
images, labels = next(iter(train_loader))

# Plot first 16 images
fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    # Denormalize for display
    img = images[i].squeeze() * 0.3081 + 0.1307
    ax.imshow(img, cmap='gray')
    ax.set_title(f'Label: {labels[i].item()}')
    ax.axis('off')
plt.tight_layout()
plt.show()
```

---

## 8. Tips and Best Practices

### 8.1 Debugging Checklist

When something doesn't work:

- [ ] **Check tensor shapes:** `print(x.shape)` everywhere
- [ ] **Check data range:** `print(x.min(), x.max())`
- [ ] **Check for NaN:** `print(torch.isnan(x).any())`
- [ ] **Verify labels:** Are they integers 0-9 for MNIST?
- [ ] **Check device:** Are model and data on the same device?

### 8.2 Common Mistakes

```python
# MISTAKE 1: Forgetting to zero gradients
# BAD - gradients accumulate!
for batch in loader:
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()

# GOOD
for batch in loader:
    optimizer.zero_grad()  # Add this!
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()

# MISTAKE 2: Wrong mode for evaluation
# BAD - dropout still active!
def evaluate(model, loader):
    for x, y in loader:
        output = model(x)

# GOOD
def evaluate(model, loader):
    model.eval()  # Disable dropout!
    with torch.no_grad():  # Save memory
        for x, y in loader:
            output = model(x)

# MISTAKE 3: Applying softmax with CrossEntropyLoss
# BAD - softmax applied twice!
output = torch.softmax(model(x), dim=1)
loss = nn.CrossEntropyLoss()(output, y)

# GOOD - CrossEntropyLoss expects raw logits
output = model(x)
loss = nn.CrossEntropyLoss()(output, y)

# MISTAKE 4: Forgetting to flatten images
# BAD - shape mismatch!
self.fc1 = nn.Linear(784, 128)
def forward(self, x):  # x is (batch, 1, 28, 28)
    return self.fc1(x)  # Error!

# GOOD
def forward(self, x):
    x = x.view(x.size(0), -1)  # Flatten to (batch, 784)
    return self.fc1(x)
```

### 8.3 Performance Tips (CPU)

Since we're running on CPU:

1. **Use reasonable batch sizes:** 32-128 works well
2. **Keep models small:** A few hundred neurons per layer is fine
3. **Set `num_workers=0`:** Multiprocessing overhead isn't worth it for small data
4. **Use `torch.no_grad()` for evaluation:** Saves significant memory

### 8.4 Saving and Loading Models

```python
# Save model weights
torch.save(model.state_dict(), 'model.pth')

# Load model weights
model = MyNetwork()  # Create model with same architecture
model.load_state_dict(torch.load('model.pth'))
model.eval()  # Set to evaluation mode
```

---

## Quick Reference

### Tensor Creation
```python
torch.tensor([1, 2, 3])       # From list
torch.zeros(3, 4)             # Zeros
torch.ones(3, 4)              # Ones
torch.randn(3, 4)             # Random normal
torch.arange(0, 10)           # Range
```

### Tensor Operations
```python
x.shape                       # Dimensions
x.view(3, -1)                 # Reshape
x.flatten()                   # To 1D
x.squeeze()                   # Remove size-1 dims
x.unsqueeze(0)                # Add dimension
outputs.argmax(dim=1)         # Index of max per row
```

### Neural Network
```python
nn.Linear(in, out)            # Fully connected
nn.ReLU()                     # Activation
nn.Flatten()                  # Flatten input
nn.Sequential(...)            # Chain layers
nn.CrossEntropyLoss()         # Classification loss
```

### Training Pattern
```python
model.train()
optimizer.zero_grad()
loss = criterion(model(x), y)
loss.backward()
optimizer.step()
```

### Evaluation Pattern
```python
model.eval()
with torch.no_grad():
    output = model(x)
    preds = output.argmax(dim=1)
```

---

## Useful Resources

- [PyTorch Official Tutorials](https://pytorch.org/tutorials/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [PyTorch in One Hour - Sebastian Raschka](https://sebastianraschka.com/teaching/pytorch-1h/)
- [Deep Learning with PyTorch: A 60 Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
