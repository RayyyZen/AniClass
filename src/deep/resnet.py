"""Pretrained ResNets (ImageNet) adapted to our 12 classes, with more or fewer layers fine tuned."""

import torch
import torch.nn as nn
from torchvision import models

from src import config
from src.deep.training import make_loaders, seed_everything, train_one_epoch

# Pretrained weights
WEIGHTS = {
    "resnet18": models.ResNet18_Weights.DEFAULT,
    "resnet50": models.ResNet50_Weights.DEFAULT
}

# Constructor of each architecture
ARCHITECTURES = {
    "resnet18": models.resnet18,
    "resnet50": models.resnet50
}

# Number of epochs of the trainings with a OneCycle schedule (cosine learning rate)
EPOCHS_COS = 10


def make_resnet(architecture, trainable_layers):
    """Pretrained ResNet whose layers are all frozen except `trainable_layers` (e.g. ["layer4"]),
    with a new fc layer of 12 outputs, always trained, in place of the 1000 ImageNet classes."""
    
    model = ARCHITECTURES[architecture](weights=WEIGHTS[architecture])

    # Freeze all the layers
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the layers to fine tune
    for layer in trainable_layers:
        for param in getattr(model, layer).parameters():
            param.requires_grad = True

    # Replace the classifier (a new layer is trainable by default)
    model.fc = nn.Linear(model.fc.in_features, config.NUMBER_OF_CLASSES)

    return model


def reset_resnet(train_dataset, val_dataset, seed, architecture, learning_rates):
    """Sets the seeds, then creates the loaders, the ResNet, its criterion and its Adam optimizer.
    `learning_rates` gives the learning rate of each trained layer, e.g. {"layer4": 0.0001, "fc": 0.001}:
    the layers other than fc in it are the fine tuned ones."""
    
    seed_everything(seed)

    train_loader, val_loader = make_loaders(train_dataset, val_dataset, seed)

    model = make_resnet(architecture, [layer for layer in learning_rates if layer != "fc"])

    criterion = nn.CrossEntropyLoss()

    # One group of parameters per trained layer, each with its own learning rate
    optimizer = torch.optim.Adam([
        {"params": getattr(model, layer).parameters(), "lr": lr}
        for layer, lr in learning_rates.items()
    ])

    return model, criterion, optimizer, train_loader, val_loader


def reset_experiment_resnet18(train_dataset, val_dataset=None, seed=config.SEED):
    """ResNet18: only the new fc layer is trained (frozen backbone)."""
    
    return reset_resnet(train_dataset, val_dataset, seed, "resnet18", {"fc": 0.001})


def reset_experiment_resnet18_fn(train_dataset, val_dataset=None, seed=config.SEED):
    """ResNet18: layer4 is fine tuned with a lower learning rate than the new fc layer."""
    
    return reset_resnet(train_dataset, val_dataset, seed, "resnet18", {"layer4": 0.0001, "fc": 0.001})


def reset_experiment_resnet18_fnn(train_dataset, val_dataset=None, seed=config.SEED):
    """ResNet18: layer3 and layer4 are fine tuned, the earlier the layer the lower its learning rate."""
    
    return reset_resnet(train_dataset, val_dataset, seed, "resnet18", {"layer3": 0.00005, "layer4": 0.0001, "fc": 0.001})


def reset_experiment_resnet50(train_dataset, val_dataset=None, seed=config.SEED):
    """ResNet50: only the new fc layer is trained (frozen backbone)."""
    
    return reset_resnet(train_dataset, val_dataset, seed, "resnet50", {"fc": 0.001})


def reset_experiment_resnet50_fn(train_dataset, val_dataset=None, seed=config.SEED):
    """ResNet50: layer4 is fine tuned with a lower learning rate than the new fc layer."""
    
    return reset_resnet(train_dataset, val_dataset, seed, "resnet50", {"layer4": 0.0001, "fc": 0.001})


def reset_experiment_resnet50_fnn(train_dataset, val_dataset=None, seed=config.SEED):
    """ResNet50: layer3 and layer4 are fine tuned, the earlier the layer the lower its learning rate."""
    
    return reset_resnet(train_dataset, val_dataset, seed, "resnet50", {"layer3": 0.00005, "layer4": 0.0001, "fc": 0.001})


def reset_experiment_resnet50_fn_cos(train_dataset, val_dataset=None, seed=config.SEED):
    """ResNet50 fn with a OneCycle schedule over EPOCHS_COS epochs: the learning rate rises during
    the first 10% of the steps up to the learning rates of fn, then decreases to almost 0 (cosine)."""
    
    model, criterion, optimizer, train_loader, val_loader = reset_experiment_resnet50_fn(train_dataset, val_dataset, seed)

    # The scheduler is attached to the optimizer, train_one_epoch makes it step after each batch
    optimizer.scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        # Same learning rates as fn: layer4, fc
        max_lr=[0.0001, 0.001],
        total_steps=EPOCHS_COS * len(train_loader),
        pct_start=0.1,
    )

    return model, criterion, optimizer, train_loader, val_loader


def train_one_epoch_resnet(model, loader, criterion, optimizer):
    """Trains a ResNet for one epoch. The frozen layers stay in eval mode, so that their BatchNorm layers
    keep the statistics learned on ImageNet. Only the layers with trainable weights are put in train mode."""
    
    model.eval()

    for layer in model.children():
        if any(param.requires_grad for param in layer.parameters()):
            layer.train()

    return train_one_epoch(model, loader, criterion, optimizer)