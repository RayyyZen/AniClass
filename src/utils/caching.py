"""Caching of long computations in the results folder."""

import os

import joblib

from src import config


def cached(file_name, compute):
    """Loads the result saved in results/file_name (file_name may contain subfolders) if it exists.
    Otherwise calls compute(), saves its result in results/file_name and returns it."""

    path = os.path.join(config.RESULTS_PATH, file_name)

    if os.path.exists(path):
        return joblib.load(path)

    result = compute()

    # Create the subfolder of the file (e.g. results/bovw/svm/) if it does not exist yet
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(result, path)

    return result