"""PyTorch datasets of the animal images."""

from PIL import Image
from torch.utils.data import Dataset


class AnimalDataset(Dataset):
    """Labelled images: returns the transformed image, its label and its path."""

    def __init__(self, X, y, transform=None):
        self.X = X
        self.y = y
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        path = self.X[idx]
        img = Image.open(path).convert("RGB")
        label = self.y[idx]

        if self.transform:
            img = self.transform(img)

        return img, label, path


class AnimalTestDataset(Dataset):
    """Unlabelled images (submission set): returns only the transformed image."""

    def __init__(self, X, transform=None):
        self.X = X
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        image = Image.open(self.X[idx]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image