"""Loading of the image paths and class names of the dataset."""

import os
import glob

import numpy as np

from src import config
from src.starter_kit import helpers


def load_image_paths():
    """Returns the class names, the image paths of each class in the training set, 
    and the image paths of the test set (unlabelled)."""
    
    # Get the different folders in the training set
    folder_paths = glob.glob(os.path.join(config.TRAIN_DATA_PATH, '*'))

    # Extract the class names from the folder names and sort them alphabetically
    class_names = np.sort(np.array([os.path.basename(path) for path in folder_paths]))

    # Map each class to the paths of its images
    train_paths = dict((class_name, helpers.getImgPaths(os.path.join(config.TRAIN_DATA_PATH, class_name))) for class_name in class_names)

    # The test dataset has no labels, so we simply store all image paths in an array
    test_paths = helpers.getImgPaths(config.TEST_DATA_PATH)

    return class_names, train_paths, test_paths


def get_X_y(train_paths, class_names):
    """Flattens the train paths dictionary into a list of paths X and the list of their labels y."""
    
    X = [path for label in class_names for path in train_paths[label]]
    y = [label for label in class_names for path in train_paths[label]]

    return X, y