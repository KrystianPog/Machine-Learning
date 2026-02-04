"""Data loading utilities."""

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_mnist(batch_size: int = 64) -> tuple[DataLoader, DataLoader]:
    """Load MNIST dataset. Returns (train_loader, test_loader)."""
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    train = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test = datasets.MNIST("./data", train=False, download=True, transform=transform)

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )
