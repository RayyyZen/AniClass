"""Writing of the submission files."""

import os

from src import config, helpers


def write_submission(file_name, probabilities, class_names):
    """Writes the predicted probabilities (one row per submission image, one column per class)
    in submissions/file_name (file_name may contain subfolders), in the format expected by the competition."""

    path = os.path.join(config.SUBMISSIONS_PATH, file_name)

    # Create the subfolder of the file (e.g. submissions/bovw/) if it does not exist yet
    os.makedirs(os.path.dirname(path), exist_ok=True)

    helpers.writePredictionsToCsv(probabilities, path, class_names)