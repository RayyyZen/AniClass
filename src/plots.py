import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

import numpy as np

from src.images import read_image_rgb

def plot_class_grid(train_paths, class_names, number_of_images=5, figsize=(12, 18), image_fn=read_image_rgb):
    """One row per class, `number_of_images` images per row, class name above the middle image.
    `image_fn` turns a path into the RGB image to display."""
    
    fig, axes = plt.subplots(len(class_names), number_of_images, constrained_layout=True, figsize=figsize)

    for idx, label in enumerate(class_names):
        for idy in range(number_of_images):
            axes[idx, idy].imshow(image_fn(train_paths[label][idy]))
            axes[idx, idy].axis("off")
            if idy == number_of_images // 2:
                axes[idx, idy].set_title(label)

    plt.show()

def class_colors(number_of_classes):
    """Returns one color per class (hex strings), evenly spread over a Matplotlib colormap:
    the qualitative tab20 up to 20 classes, the continuous turbo beyond."""
    
    cmap = plt.get_cmap("tab20" if number_of_classes <= 20 else "turbo")
    return [to_hex(color) for color in cmap(np.linspace(0, 1, number_of_classes))]