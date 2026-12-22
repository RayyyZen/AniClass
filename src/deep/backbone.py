"""Stronger pretrained backbone (DINOv2) used as a frozen feature extractor."""

import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src import config

# Evaluation transform of DINOv2: resize, center crop of 224 x 224 pixels, ImageNet normalization
DINOV2_TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
])


def load_dinov2():
    """DINOv2 ViT-L/14, downloaded with torch.hub the first time (code from GitHub, weights of about 1.2 GB).
    It has no classification head: it returns one vector of 1024 features per image.
    Returned frozen and in eval mode."""
    
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", trust_repo=True)

    # Freeze all the layers: the backbone is only used to extract features
    for param in model.parameters():
        param.requires_grad = False

    return model.eval()