"""Writing of the submission files."""

import os

from src import config
from src.starter_kit import helpers


def submission_exists(file_name):
    """Whether the submission file submissions/file_name already exists."""
    
    return os.path.exists(os.path.join(config.SUBMISSIONS_PATH, file_name))


def write_submission(file_name, probabilities, class_names):
    """Writes the predicted probabilities (one row per submission image, one column per class)
    in submissions/file_name (file_name may contain subfolders), in the format expected by the competition."""

    path = os.path.join(config.SUBMISSIONS_PATH, file_name)

    # Create the subfolder of the file (e.g. submissions/bovw/) if it does not exist yet
    os.makedirs(os.path.dirname(path), exist_ok=True)

    helpers.writePredictionsToCsv(probabilities, path, class_names)