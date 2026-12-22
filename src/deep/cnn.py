"""CNN trained from scratch."""

import torch.nn as nn
import torch.optim as optim

from src.deep.training import make_loaders, seed_everything, train_one_epoch
from src import config


class AnimalCNN(nn.Module):
    """3 blocks convolution + ReLU + max pooling, then 2 fully connected layers (12 logits)."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, config.NUMBER_OF_CLASSES)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def reset_experiment(train_dataset, val_dataset=None, seed=config.SEED):
    """Sets the seeds, then creates the loaders, a new AnimalCNN, its criterion and its optimizer."""
    
    seed_everything(seed)

    train_loader, val_loader = make_loaders(train_dataset, val_dataset, seed)

    model = AnimalCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    return model, criterion, optimizer, train_loader, val_loader


def train_one_epoch_cnn(model, loader, criterion, optimizer):
    """Puts the whole model in train mode, then trains it for one epoch."""
    
    model.train()

    return train_one_epoch(model, loader, criterion, optimizer)