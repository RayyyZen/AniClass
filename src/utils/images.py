"""Returning a transformed image from a path."""

import cv2

from src.starter_kit.features import extractShiTomasiCorners


def read_image_rgb(path):
    """Reads an image with OpenCV and converts it from BGR (OpenCV) to RGB (Matplotlib)."""

    image = cv2.imread(str(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def image_with_corners(path):
    """Reads an image and draws the Shi-Tomasi corners detected on it (in RGB for Matplotlib)."""
    
    image = cv2.imread(str(path))
    corner_image = extractShiTomasiCorners(image, num_features=500, min_distance=20, visualize=True)[0]
    return cv2.cvtColor(corner_image, cv2.COLOR_BGR2RGB)