"""Paths and constants shared by all the notebooks.
The paths are relative to the notebooks/ folder, from which the notebooks are run."""

import os


# Full data path
DATA_PATH = os.path.join("..", "data")

# Raw images
RAW_DATA_PATH = os.path.join(DATA_PATH, "raw")
TRAIN_DATA_PATH = os.path.join(RAW_DATA_PATH, "train")
TEST_DATA_PATH = os.path.join(RAW_DATA_PATH, "test")

# Local descriptors
FEATURES_PATH = os.path.join(DATA_PATH, "features")
TRAIN_FEATURES_PATTERN = os.path.join(FEATURES_PATH, "train", "train_features_{}.pkl")
TEST_FEATURES_PATTERN = os.path.join(FEATURES_PATH, "test", "test_features_{}.pkl")

# Outputs
RESULTS_PATH = os.path.join("..", "results")
SUBMISSIONS_PATH = os.path.join("..", "submissions")

# Reproducibility and training
SEED = 42
BATCH_SIZE = 32

# Normalization of the ImageNet pretrained models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Number of classes
NUMBER_OF_CLASSES = 12