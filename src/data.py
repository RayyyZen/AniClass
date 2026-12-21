"""Loading of the image paths and class names of the dataset."""

import os
import glob

import numpy as np

from src import helpers
from src.config import TRAIN_DATA_PATH, TEST_DATA_PATH

def load_image_paths(train_data_path=TRAIN_DATA_PATH, test_data_path=TEST_DATA_PATH):
    """Returns the class names, the image paths of each class in the training set, 
    and the image paths of the test set (unlabelled)."""
    
    # Get the different folders in the training set
    folder_paths = glob.glob(os.path.join(train_data_path, '*'))

    # Extract the class names from the folder names and sort them alphabetically
    class_names = np.sort(np.array([os.path.basename(path) for path in folder_paths]))

    # Map each class to the paths of its images
    train_paths = dict((class_name, helpers.getImgPaths(os.path.join(train_data_path, class_name))) for class_name in class_names)

    # The test dataset has no labels, so we simply store all image paths in an array
    test_paths = helpers.getImgPaths(test_data_path)

    return class_names, train_paths, test_paths

def get_X_y(train_paths, class_names):
    """Flattens the train paths dictionary into a list of paths X and the list of their labels y."""
    
    X = [path for label in class_names for path in train_paths[label]]
    y = [label for label in class_names for path in train_paths[label]]

    return X, y