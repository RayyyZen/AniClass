"""Loading of the local descriptors extracted with the starter kit."""

import sys
import os
import pickle

from src import config
from src.starter_kit import features


# The .pkl files were saved when this module was called `features`: pickle looks for
# features.ImageFeatures, so we register src.features under its old name
sys.modules.setdefault("features", features)


DESCRIPTORS = {
    "daisy": features.extractDAISYCallback,
    "orb": features.extractORBCallback,
    "freak": features.extractFREAKCallback,
    "lucid": features.extractLUCIDCallback,
    "vgg": features.extractVGGCallback,
    "boost_desc": features.extractBoostDescCallback,
}


def extract_missing_descriptors(train_paths, class_names, test_paths):
    """Extracts and saves (.pkl) only the descriptors whose files do not exist yet.
    Training images are processed class by class so that each ImageFeatures keeps its label."""
    
    os.makedirs(os.path.dirname(config.TRAIN_FEATURES_PATTERN), exist_ok=True)
    os.makedirs(os.path.dirname(config.TEST_FEATURES_PATTERN), exist_ok=True)

    missing_train = {name: function for name, function in DESCRIPTORS.items() 
                    if not os.path.isfile(config.TRAIN_FEATURES_PATTERN.format(name))}
    missing_test = {name: function for name, function in DESCRIPTORS.items()
                    if not os.path.isfile(config.TEST_FEATURES_PATTERN.format(name))}

    if not missing_train and not missing_test:
        print("All the descriptor files already exist: nothing to extract.")
        return

    if missing_train:
        # Store the extracted features for each descriptor type
        train_features = {name: [] for name in missing_train}

        for label in class_names:
            print(f"Extracting train features for class {label}:")
            extracted_features = features.extractFeatures(train_paths[label], missing_train, label)
            # Append the descriptors of the corresponding class
            for name in missing_train:
                train_features[name] += extracted_features[name]

        # Save the extracted features in pickle files
        for name, image_features in train_features.items():
            with open(config.TRAIN_FEATURES_PATTERN.format(name), "wb") as file:
                pickle.dump(image_features, file, protocol=pickle.HIGHEST_PROTOCOL)

    if missing_test:
        print("Extracting test features:")
        test_features = features.extractFeatures(test_paths, missing_test, None)

        for name, image_features in test_features.items():
            with open(config.TEST_FEATURES_PATTERN.format(name), "wb") as file:
                pickle.dump(image_features, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_descriptors():
    """Returns two dictionaries (train, test) mapping each descriptor name
    to the list of ImageFeatures loaded from its .pkl file."""

    train_features, test_features = {}, {}

    for name in DESCRIPTORS:
        with open(config.TRAIN_FEATURES_PATTERN.format(name), "rb") as file:
            train_features[name] = pickle.load(file)
        with open(config.TEST_FEATURES_PATTERN.format(name), "rb") as file:
            test_features[name] = pickle.load(file)

    return train_features, test_features