"""Cross-validation, training, evaluation and submission of the classifiers trained on BoVW histograms."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, log_loss, recall_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split

from src import config
from src.bovw.vocabulary import fit_and_encode, hellinger
from src.utils.caching import cached
from src.utils.submission import submission_exists, write_submission


def hyperparameters_scores(X_train, y_train, labels, descriptors, codebook_range, classifiers, transform=None, fractions=[1.0], pca_components=[None]):
    """5-fold cross-validation of every combination of descriptor, codebook size, classifier and hyperparameters.
    In each fold, the visual vocabulary is built on the training folds only.
    Optionally: normalization (transform), PCA (pca_components) and a fraction of the training folds (fractions).
    Returns one row per combination with the mean and std of the train and validation log losses."""

    number_of_folds = 5

    scores = []

    for frac in fractions:

        for n_components in pca_components:

            for descriptor in descriptors:

                for codebook_size in codebook_range:

                    cv = StratifiedKFold(
                        n_splits=number_of_folds,
                        shuffle=True,
                        random_state=config.SEED
                    )

                    fold_scores = {}

                    explained_variances = []

                    for cv_train_indices, cv_val_indices in cv.split(X_train[descriptor], y_train):

                        if frac < 1.0:
                            cv_train_indices, _ = train_test_split(cv_train_indices, train_size=frac, stratify=[y_train[index] for index in cv_train_indices], random_state=config.SEED)

                        n_train = len(cv_train_indices)

                        X_cv_train = [X_train[descriptor][index] for index in cv_train_indices]
                        y_cv_train = [y_train[index] for index in cv_train_indices]

                        X_cv_val = [X_train[descriptor][index] for index in cv_val_indices]
                        y_cv_val = [y_train[index] for index in cv_val_indices]

                        # Vocabulary built on the training folds only, encoding, then normalization if specified
                        X_encoded_cv_train, X_encoded_cv_val = fit_and_encode(X_cv_train, X_cv_val, codebook_size, transform)

                        if n_components is not None:
                            pca = PCA(n_components=n_components, random_state=config.SEED)
                            X_encoded_cv_train = pca.fit_transform(X_encoded_cv_train)
                            X_encoded_cv_val = pca.transform(X_encoded_cv_val)

                            explained_variance = pca.explained_variance_ratio_.sum()
                            explained_variances.append(explained_variance)

                        for classifier_name, classifier_info in classifiers.items():

                            param_grid = classifier_info["params"]

                            for params in ParameterGrid(param_grid):

                                model = clone(classifier_info["model"]).set_params(**params)

                                # Classifier

                                model.fit(X_encoded_cv_train, y_cv_train)

                                y_cv_train_proba = model.predict_proba(X_encoded_cv_train)
                                y_cv_val_proba = model.predict_proba(X_encoded_cv_val)

                                key = (classifier_name, tuple(sorted(params.items())))

                                train_loss = log_loss(y_cv_train, y_cv_train_proba, labels=np.arange(len(labels)))
                                val_loss = log_loss(y_cv_val, y_cv_val_proba, labels=np.arange(len(labels)))

                                if key not in fold_scores:
                                    fold_scores[key] = {
                                        "train": [],
                                        "validation": []
                                    }

                                fold_scores[key]["train"].append(train_loss)
                                fold_scores[key]["validation"].append(val_loss)

                    for (classifier_name, params), values in fold_scores.items():

                        scores.append({
                            "n_train": n_train,
                            "fraction": frac,
                            "descriptor": descriptor,
                            "codebook_size": codebook_size,
                            "classifier": classifier_name,
                            "params": dict(params),
                            "train_log_loss": np.mean(values["train"]),
                            "train_log_loss_std": np.std(values["train"]),
                            "log_loss": np.mean(values["validation"]),
                            "log_loss_std": np.std(values["validation"]),
                            "n_components": n_components,
                            "explained_variance": np.mean(explained_variances) if n_components is not None else None
                        })

    return scores


def cached_scores(path, X_train, y_train, labels, descriptors, codebook_range, classifiers, transform=None, pca_components=[None]):
    """hyperparameters_scores, computed once then loaded from results/path."""
    
    return cached(path, lambda: hyperparameters_scores(X_train, y_train, labels, descriptors, codebook_range, classifiers, transform=transform, pca_components=pca_components))


def learning_curve_scores(X_train, y_train, labels, descriptor, codebook_size, final_models, fractions, transform=None):
    """Cross-validation of the final models trained on increasing fractions of the training folds.
    Same procedure as hyperparameters_scores, each final model being a grid with a single point."""
    
    classifiers = {name: {"model": model, "params": [{}]} for name, model in final_models.items()}
    return hyperparameters_scores(X_train, y_train, labels, [descriptor], [codebook_size], classifiers, transform=transform, fractions=fractions)


def cached_learning_curve_scores(path, X_train, y_train, labels, descriptor, codebook_size, final_models, fractions, transform=None):
    """learning_curve_scores, computed once then loaded from results/path."""
    
    return cached(path, lambda: learning_curve_scores(X_train, y_train, labels, descriptor, codebook_size, final_models, fractions, transform=transform))


def df_scores(classifier_scores):
    """Scores as a DataFrame, with one column per hyperparameter instead of the params dictionary."""
    
    classifier_df = pd.DataFrame(classifier_scores)

    # Because params is a dictionnary so we explose it into columns
    params = pd.json_normalize(classifier_df.params)

    # We concatenate the dataframe after droping the dictionary params column with the params columns and axis=1 means a horizontal concatenation
    classifier_df = pd.concat([classifier_df.drop(columns="params"), params], axis=1)

    return classifier_df


def display_top_10_scores(classifier_df):
    """Prints the 10 best combinations (lowest validation log loss) with the gap between validation and train."""
    
    classifier_df["gap"] = classifier_df["log_loss"] - classifier_df["train_log_loss"]
    classifier_df = classifier_df.sort_values("log_loss").reset_index(drop=True)

    scores = ["train_log_loss", "train_log_loss_std", "log_loss", "log_loss_std", "gap"]
    meta = ["descriptor", "codebook_size", "classifier"]
    param_cols = [c for c in classifier_df.columns if c not in scores + meta]

    # The order of columns to display
    cols = ["train_log_loss", "log_loss", "log_loss_std", "gap"] + param_cols

    print(classifier_df.head(10)[cols].to_string())


def display_final_classifier_validation_score(df_final_classifier):
    """Prints the cross-validation scores of the final classifier."""
    
    cols = ["train_log_loss", "train_log_loss_std", "log_loss", "log_loss_std"]
    print(df_final_classifier[cols].to_string())


def get_trained_final_classifier(X_train, y_train, X_test, best_descriptor, best_codebook_size, model):
    """Builds the vocabulary on X_train, encodes X_train and X_test (Hellinger normalization),
    trains the model on X_train. Returns the trained model and the encoded X_test."""
    
    X_encoded_train, X_encoded_test = fit_and_encode(X_train[best_descriptor], X_test[best_descriptor], best_codebook_size, hellinger)

    model.fit(X_encoded_train, y_train)

    return (model, X_encoded_test)


def display_final_classifier_test_score(X_train, y_train, X_test, y_test, labels, best_descriptor, best_codebook_size, model):
    """Trains the final classifier on X_train and prints its accuracy, recall and log loss on X_test.
    Returns the predicted classes and probabilities of X_test."""
    
    model, X_encoded_test = get_trained_final_classifier(X_train, y_train, X_test, best_descriptor, best_codebook_size, model)

    y_pred = model.predict(X_encoded_test)
    print("test accuracy score :", accuracy_score(y_test, y_pred))
    print("test recall score   :", recall_score(y_test, y_pred, average="macro"))

    y_proba = model.predict_proba(X_encoded_test)
    print("test log loss       :", log_loss(y_test, y_proba, labels=np.arange(len(labels))))

    return (y_pred, y_proba)


def submit_final_classifier_score(path, X_full, y_full, X_submit, labels, best_descriptor, best_codebook_size, model):
    """Trains the final classifier on all the labelled images and writes its predictions
    on the submission images in submissions/path."""

    if submission_exists(path):
        print(f"{path} already exists: nothing to predict.")
        return
    
    model, X_encoded_submit = get_trained_final_classifier(X_full, y_full, X_submit, best_descriptor, best_codebook_size, model)

    y_proba = model.predict_proba(X_encoded_submit)

    write_submission(path, y_proba, labels)