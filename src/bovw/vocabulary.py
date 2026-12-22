"""Visual Bag of Words: visual vocabulary built with K-Means and encoding of the images as histograms."""

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src import config
from src.starter_kit import helpers


def stack_descriptors(images_features):
    """Concatenates the local descriptors of all the images into a single matrix:
    one row per local descriptor, one column per numerical component of the descriptor."""
    
    return np.concatenate([image_features.data for image_features in images_features], axis=0)


def build_vocabulary(descriptors, codebook_size):
    """Fits a K-Means with `codebook_size` clusters on a matrix of local descriptors.
    Each cluster is a visual word, and the fitted K-Means is the visual vocabulary."""
    
    km = MiniBatchKMeans(n_clusters=codebook_size, batch_size=codebook_size * 10, random_state=config.SEED)
    km.fit(descriptors)
    return km


def encode_matrices(descriptor_matrices, km):
    """Encodes each image, given as its matrix of local descriptors, as the L2-normalized histogram
    of its visual words. Returns a matrix with one row per image and one column per visual word."""
    
    return np.array([helpers.encodeImage(matrix, km) for matrix in descriptor_matrices])


def encode_images(images_features, km):
    """Same as encode_matrices, for a list of ImageFeatures loaded from the .pkl files."""
    
    return encode_matrices([image_features.data for image_features in images_features], km)


def fit_and_encode(train_matrices, other_matrices, codebook_size, transform=None):
    """Builds the visual vocabulary on the training images only, then encodes the training images
    and the other images (validation, test or submission) with it.
    If given, `transform` (e.g. hellinger) is applied to both encoded sets."""
    
    km = build_vocabulary(np.concatenate(train_matrices, axis=0), codebook_size)

    encoded_train = encode_matrices(train_matrices, km)
    encoded_other = encode_matrices(other_matrices, km)

    if transform is not None:
        encoded_train = transform(encoded_train)
        encoded_other = transform(encoded_other)

    return encoded_train, encoded_other


def hellinger(X_encoded):
    """Hellinger normalization: square root of each value, then L2 normalization of each row."""
    
    X_encoded = np.sqrt(np.asarray(X_encoded, dtype=float))
    norms = np.linalg.norm(X_encoded, axis=1, keepdims=True)
    # Avoid dividing by zero
    norms[norms == 0] = 1.0
    return X_encoded / norms