"""Plots shared by the notebooks."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.patches import Patch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, top_k_accuracy_score

from src.utils.images import read_image_rgb


def plot_class_grid(train_paths, class_names, number_of_images=5, figsize=(12, 18), image_fn=read_image_rgb):
    """One row per class, `number_of_images` images per row, class name above the middle image.
    `image_fn` turns a path into the RGB image to display (e.g. the image with its keypoints)."""
    
    fig, axes = plt.subplots(len(class_names), number_of_images, constrained_layout=True, figsize=figsize)

    for idx, label in enumerate(class_names):
        for idy in range(number_of_images):
            axes[idx, idy].imshow(image_fn(train_paths[label][idy]))
            axes[idx, idy].axis("off")
            if idy == number_of_images // 2:
                axes[idx, idy].set_title(label)

    plt.show()


def class_colors(number_of_classes):
    """Returns one color per class (hex strings), evenly spread over a Matplotlib colormap:
    the qualitative tab20 up to 20 classes, the continuous turbo beyond."""
    
    cmap = plt.get_cmap("tab20" if number_of_classes <= 20 else "turbo")
    return [to_hex(color) for color in cmap(np.linspace(0, 1, number_of_classes))]


def plot_codebook_scores(scores):
    """One subplot per classifier: validation log loss (mean and std over the folds)
    according to the codebook size, one curve per descriptor."""
    
    scores_df = pd.DataFrame(scores)

    keys = ["descriptor", "classifier", "codebook_size"]
    codebook_scores = scores_df.sort_values(keys)

    descriptors = codebook_scores["descriptor"].unique()
    classifiers = codebook_scores["classifier"].unique()
    sizes = sorted(codebook_scores["codebook_size"].unique())

    # np.linspace(0, 1, n) creates an array of n elements from 0 to 1 with equal differences
    colors = plt.cm.viridis(np.linspace(0, 1, len(descriptors)))

    # sharey=True here is to make the subplots share the same vertical scale
    fig, axes = plt.subplots(1, len(classifiers), figsize=(18, 10), sharey=True)

    for ax, classifier in zip(axes, classifiers):
        classifier_data = codebook_scores[codebook_scores["classifier"] == classifier]

        for descriptor, color in zip(descriptors, colors):
            data = classifier_data[classifier_data["descriptor"] == descriptor]

            ax.errorbar(
                data["codebook_size"],
                data["log_loss"],
                yerr=data["log_loss_std"],
                # Round points instead of a dash '-'
                fmt="o-",
                # Size of each point
                markersize=4,
                # Size of the little dashes at the extremums of each line
                capsize=4,
                # Tickness of the same lines
                elinewidth=1.5,
                color=color,
                label=descriptor
            )

        ax.set_title(classifier)
        ax.set_xlabel("Codebook size")
        ax.set_xticks(sizes)
        ax.grid(True, alpha=0.5)

    axes[0].set_ylabel("Mean Log Loss")

    # Get the symbol of each curve to put them in the legend with their labels (descriptor type)
    handles, descriptors_label = axes[0].get_legend_handles_labels()
    fig.legend(handles, descriptors_label, title="Descriptor", loc="lower center", ncol=len(descriptors))

    fig.suptitle("Influence of Codebook Size for Each Classifier", fontsize=20)
    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    plt.show()


def plot_curve(sub, xcol, logx=True):
    """Train and validation log loss according to one hyperparameter (xcol)."""
    
    sub = sub.sort_values(xcol)
    plt.figure(figsize=(16, 9))
    plt.plot(sub[xcol], sub["train_log_loss"], "o--", label="Train")
    plt.errorbar(sub[xcol], sub["log_loss"], yerr=sub["log_loss_std"], fmt="o-", capsize=4, label="Validation")
    if logx:
        plt.xscale("log")
    plt.xlabel(xcol)
    plt.ylabel("Log Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_scores_final_classifiers(df, column, column_name):
    """One subplot per classifier: train and validation log loss according to `column`."""
    
    names = sorted(df["classifier"].unique())

    ncols = 2
    nrows = int(np.ceil(len(names) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.5 * nrows), sharex=True, sharey=True, squeeze=False)
    axes = axes.ravel()

    for ax, name in zip(axes, names):
        grp = df[df.classifier == name].sort_values(column)
        ax.errorbar(grp[column], grp["train_log_loss"], yerr=grp["train_log_loss_std"], fmt="o--", capsize=4, label="Train")
        ax.errorbar(grp[column], grp["log_loss"], yerr=grp["log_loss_std"], fmt="o-", capsize=4, label="Validation")
        ax.set_title(name)
        ax.grid(alpha=0.3)

    for ax in axes[len(names):]:
        ax.axis("off")

    for ax in axes[-ncols:]:
        ax.set_xlabel(column_name)
    for ax in axes[::ncols]:
        ax.set_ylabel("Log Loss")

    axes[0].legend()
    plt.tight_layout()
    plt.show()


def plot_voting_weights(df):
    """Validation log loss of each soft voting configuration (combination of classifiers and weights),
    the best configurations at the bottom. `df` is the result of df_scores on the voting scores."""
    
    df = df.copy()

    df["weights_label"] = df["weights"].apply(str)
    df["configuration"] = (df["classifier"] + " " + df["weights_label"])

    df = df.sort_values("log_loss", ascending=True)

    plt.figure(figsize=(12, 9))

    combinations = df["classifier"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(combinations)))
    color_map = dict(zip(combinations, colors))

    plt.barh(df["configuration"], df["log_loss"], xerr=df["log_loss_std"], color=[color_map[c] for c in df["classifier"]], capsize=3)

    legend_handles = [Patch(color=color_map[c], label=c) for c in combinations]

    plt.xlabel("Validation Log Loss")
    plt.ylabel("Classifier Combination and Weights")
    plt.title("Soft Voting: Influence of Classifier Combinations and Weights")
    # Legend outside the axes, so that it does not hide the bars
    plt.legend(handles=legend_handles, title="Classifier Combination", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_epochs_scores(scores):
    """Train and validation log loss according to the number of epochs."""
    
    scores_df = pd.DataFrame(scores).sort_values(["epoch"])

    plt.figure(figsize=(16, 9))
    plt.plot(scores_df["epoch"], scores_df["train_log_loss"], "o--", label="Train")
    plt.plot(scores_df["epoch"], scores_df["val_log_loss"], "o-", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Log Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def display_confusion_matrix(y_test, class_names, y_pred):
    """Confusion matrix normalized by true class (each row sums to 1)."""
    
    fig, ax = plt.subplots(figsize=(9, 9))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=class_names, xticks_rotation=90, ax=ax,
        normalize="true", values_format=".2f"
    )


def display_top_3_accuracy_score(y_test, y_proba):
    """Prints the proportion of images whose true class is among the 3 most probable ones."""
    
    print(top_k_accuracy_score(y_test, y_proba, k=3))


def display_wrong_predictions(wrong_predictions, class_names):
    """Displays the misclassified images, with their true class, the predicted class and its probability."""
    
    n = math.ceil(math.sqrt(len(wrong_predictions)))

    fig, axes = plt.subplots(n, n, figsize=(18, 9))

    # np.array(axes).flatten() the np.array() is to avoid a bug when we have only one subplot because matplotlib returns then only one axe rather than an array of one axe
    for ax in np.array(axes).flatten():
        ax.axis("off")

    for ax, wrong_prediction in zip(np.array(axes).flatten(), wrong_predictions):

        true_label = class_names[wrong_prediction["label"]]
        prediction = class_names[wrong_prediction["prediction"]]
        probability = wrong_prediction["probabilities"][wrong_prediction["prediction"]]

        ax.set_title(f"True : {true_label} | Pred : {prediction} | Prob : {probability:.2f}")

        img = Image.open(wrong_prediction["path"]).convert("RGB")
        ax.imshow(img)

    # To avoid overlap between titles and images
    plt.tight_layout()
    plt.show()