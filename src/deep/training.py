"""Training, evaluation, caching and submission of the PyTorch models."""

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src import config
from src.utils.caching import cached
from src.deep.datasets import AnimalDataset
from src.utils.submission import submission_exists, write_submission


def seed_everything(seed=config.SEED):
    """Sets the seeds of random, NumPy and PyTorch (config.SEED by default)
    and forces PyTorch to use deterministic algorithms."""

    # We set a seed for the random and np libraries because they are used by torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.use_deterministic_algorithms(True)


def make_loaders(train_dataset, val_dataset=None, seed=config.SEED):
    """Returns the train loader, shuffled with its own seeded generator (deterministic order of the batches),
    and the validation loader (None without validation set)."""

    generator = torch.Generator()
    generator.manual_seed(seed)

    # The use of generator is to get a deterministic shuffle
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, generator=generator)

    val_loader = None

    if val_dataset is not None:
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer):
    """Trains the model for one epoch (one pass over all the images of the loader).
    Returns the average log loss and the accuracy over the epoch."""
    
    total_loss = 0
    correct = 0
    total = 0

    for images, labels, _ in loader:

        # Initializes the gradient to zero
        optimizer.zero_grad()

        # Outputs the results of propagation of the batch of images
        outputs = model(images)

        # Computes the log loss of the batch, then the gradient of each weight by backpropagation
        loss = criterion(outputs, labels)
        loss.backward()

        # Updates the weigths using the pre calculated gradients
        optimizer.step()

        # OneCycle: only for the experiments that attach a scheduler to the optimizer
        if getattr(optimizer, "scheduler", None) is not None:
            optimizer.scheduler.step()

        # loss.item() returns the mean of the log loss of the images of the batch so we multiply with the number of images to get the total loss
        total_loss += loss.item() * images.size(0)

        # The prediction of each image is the the label with the highest logit
        predictions = outputs.argmax(dim=1)

        # .item() converts the tensor to its value
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def predict_logits(model, images, tta=False, T=1):
    """Logits of a batch of images, optionally averaged with those of the horizontally flipped images (TTA)
    and divided by the temperature T."""
    
    outputs = model(images)

    if tta:
        outputs = (outputs + model(torch.flip(images, dims=[3]))) / 2

    return outputs / T


def evaluate(model, loader, criterion, tta=False, T=1):
    """Evaluates the model on a labelled loader, optionally with test-time augmentation (average with the
    horizontally flipped images) and temperature scaling (logits divided by T).
    Returns the average log loss, the accuracy, the true labels, the predicted classes and probabilities,
    and the list of the misclassified images."""
    
    model.eval()

    running_loss = 0.0
    correct = 0

    all_predictions = []
    all_probabilities = []
    all_labels = []

    wrong_predictions = []

    # To avoid torch calculating the gradients as we are evaluating the model and not training it
    with torch.no_grad():
        for images, labels, paths in loader:

            outputs = predict_logits(model, images, tta=tta, T=T)

            loss = criterion(outputs, labels)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            running_loss += loss.item() * images.size(0)
            correct += (predictions == labels).sum().item()

            for i in range(len(predictions)):
                if(predictions[i] != labels[i]):
                    wrong_predictions.append({
                        "path": str(paths[i]),
                        "label": labels[i].item(),
                        "prediction": predictions[i].item(),
                        "probabilities": probabilities[i].cpu().tolist()
                    })

            # The .cpu() is in case the model was trained on a gpu because torch would have loaded the tensor in the gpu but tolist() converts the tensor to a list but need to find it on cpu
            all_predictions.extend(predictions.cpu().tolist())
            all_probabilities.extend(probabilities.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = running_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)

    return (
        avg_loss,
        accuracy,
        all_labels,
        all_predictions,
        all_probabilities,
        wrong_predictions
    )


def train_epochs(train_dataset, epochs, reset, train_epoch, val_dataset=None, seed=config.SEED):
    """Trains a new model (created by `reset`) for a number of epochs with `train_epoch`.
    With a validation set, returns the train and validation log loss and accuracy of each epoch.
    Without validation set, returns the trained model."""
    
    model, criterion, optimizer, train_loader, val_loader = reset(train_dataset, val_dataset, seed=seed)

    scores = []

    for epoch in range(epochs):

        print(epoch)

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)

        if val_loader is not None:

            val_loss, val_acc, _, _, _, _ = evaluate(model, val_loader, criterion)

            scores.append({
                "epoch": epoch+1,
                "train_log_loss": train_loss,
                "train_accuracy": train_acc,
                "val_log_loss": val_loss,
                "val_accuracy": val_acc
            })

    if val_loader is not None:
        return scores

    return model


def cached_epochs_scores(path, train_dataset, val_dataset, epochs, reset, train_epoch, seed=config.SEED):
    """train_epochs with a validation set, computed once then loaded from results/path."""
    
    return cached(path, lambda: train_epochs(train_dataset, epochs, reset, train_epoch, val_dataset=val_dataset, seed=seed))


def get_or_train_model(model_path, train_dataset, epochs, reset, train_epoch, seed=config.SEED):
    """Loads the weights saved in results/model_path if they exist.
    Otherwise trains the model, saves its weights in results/model_path and returns it."""
    
    full_path = os.path.join(config.RESULTS_PATH, model_path)

    if os.path.exists(full_path):
        model, _, _, _, _ = reset(train_dataset, seed=seed)
        model.load_state_dict(torch.load(full_path, map_location="cpu", weights_only=True))

    else:
        model = train_epochs(train_dataset, epochs, reset, train_epoch, seed=seed)

        # Create the subfolder of the file (e.g. results/cnn/base/) if it does not exist yet
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        torch.save(model.state_dict(), full_path)

    return model


def get_submit_final_classifier(final_model, loader, tta=False, T=1):
    """Returns the predicted probabilities of the images of an unlabelled loader,
    optionally with test-time augmentation and temperature scaling."""
    
    final_model.eval()

    y_proba = []

    with torch.no_grad():
        for images in loader:
            outputs = predict_logits(final_model, images, tta=tta, T=T)

            probabilities = torch.softmax(outputs, dim=1)

            y_proba.extend(probabilities.cpu().numpy())

    return y_proba


def submit_final_classifier_score(path, labels, final_model, loader, tta=False, T=1):
    """Writes the predicted probabilities of the submission images in submissions/path, 
    unless this file already exists."""

    if submission_exists(path):
        print(f"{path} already exists: nothing to predict.")
        return
    
    y_proba = get_submit_final_classifier(final_model, loader, tta=tta, T=T)

    write_submission(path, y_proba, labels)


def submit_final_ensemble_score(path, labels, final_models, loader, tta=False):
    """Writes in submissions/path the average of the predicted probabilities of several models, 
    unless this file already exists."""

    if submission_exists(path):
        print(f"{path} already exists: nothing to predict.")
        return
    
    y_probas = [np.array(get_submit_final_classifier(final_model, loader, tta=tta)) for final_model in final_models]
    ensemble_proba = list(np.mean(y_probas, axis=0))

    write_submission(path, ensemble_proba, labels)


def seeds_ensemble_scores(models, seeds, loader, tta=False):
    """Test log loss and number of errors of each model (one per seed), and of the ensemble
    that averages their probabilities. Returns a DataFrame (one row per seed) and the scores of the ensemble."""
    
    criterion = nn.CrossEntropyLoss()
    seed_rows, seed_probas = [], []

    for seed, model in zip(seeds, models):
        loss, _, y_true, _, proba, wrong = evaluate(model, loader, criterion, tta=tta)
        seed_rows.append({"seed": seed, "test_log_loss": loss, "errors": len(wrong)})
        seed_probas.append(np.array(proba))

    # Ensemble: average of the probabilities of the models
    y_true = np.array(y_true)
    ensemble_proba = np.mean(seed_probas, axis=0)

    ensemble = {
        "test_log_loss": log_loss(y_true, ensemble_proba, labels=list(range(ensemble_proba.shape[1]))),
        "errors": int((ensemble_proba.argmax(axis=1) != y_true).sum())
    }

    return pd.DataFrame(seed_rows), ensemble


def fit_temperature(probs, y_true, lr=0.01, steps=500):
    """Finds the temperature T that minimizes the log loss of the predicted probabilities,
    with Adam on log(T) (so that T stays positive). Returns T."""
    
    # log(probabilities) are the logits up to a constant per image, which the softmax ignores
    logits = torch.log(torch.tensor(np.array(probs), dtype=torch.float64).clamp_min(1e-15))
    targets = torch.tensor(np.array(y_true))

    # T = exp(0) = 1 at the start
    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([log_T], lr=lr)

    for step in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_T.exp(), targets)
        loss.backward()
        optimizer.step()

        if step % 100 == 0 or step == steps - 1:
            print(f"step {step:3d} | T = {log_T.exp().item():.4f} | val log loss = {loss.item():.5f}")

    return log_T.exp().item()


def extract_features(model, loader):
    """Forward pass of all the images of a loader through a model without its head:
    returns the matrix of their features (one row per image)."""
    
    model.eval()
    all_features = []

    with torch.no_grad():

        for batch in loader:

            images = batch[0] if isinstance(batch, (list, tuple)) else batch

            outputs = model(images)

            all_features.append(outputs.cpu().numpy())

    return np.concatenate(all_features, axis=0)


def learning_curve_scores(fractions, X_full_train, y_full_train, transform, best_epoch, test_loader, reset, train):
    """For each fraction of the full train set, trains a new model for best_epoch epochs
    and returns its log loss on the test set."""
    
    scores = []

    for frac in fractions:

        print(frac)

        if frac == 1.0:
            X_fact_train = X_full_train
            y_fact_train = y_full_train

        else:
            X_fact_train, _, y_fact_train, _ = train_test_split(
                X_full_train,
                y_full_train,
                train_size=frac,
                random_state=config.SEED,
                stratify=y_full_train
            )

        n_train = len(X_fact_train)

        factor_train_dataset = AnimalDataset(X_fact_train, y_fact_train, transform=transform)

        factor_model = train_epochs(factor_train_dataset, best_epoch, reset, train)

        criterion = nn.CrossEntropyLoss()
        avg_loss, _, _, _, _, _ = evaluate(factor_model, test_loader, criterion)

        scores.append({
            "n_train": n_train,
            "frac": frac,
            "log_loss": avg_loss
        })

    return scores


def cached_learning_curve_scores(path, fractions, X_full_train, y_full_train, transform, best_epoch, test_loader, reset, train):
    """learning_curve_scores, computed once then loaded from results/path."""
    
    return cached(path, lambda: learning_curve_scores(fractions, X_full_train, y_full_train, transform, best_epoch, test_loader, reset, train))