<h1 align="center">🐾 AniClass 🐾</h1>

![AniClass](AniClass.png)

## Introduction

**AniClass** is a machine learning project whose goal is to build a model able to classify images of 12 animal classes. It was done with 4042 labelled images and 4035 unlabelled images, and the log loss as metric.

The project is split into 8 notebooks that follow the full machine learning pipeline: data exploration, preprocessing, model selection and tuning, results and analysis. We go through different families of models, each time looking for the limits of a family before moving on to the next one:

1. **Bag of Visual Words (BoVW):** local descriptors are extracted around interesting points of each image, a K-Means over the training descriptors builds a vocabulary of visual words, and each image is encoded as a histogram counting how many of its descriptors fall in each visual word. Classic classifiers (SVM, Naive Bayes, Random Forest, Logistic Regression) are trained on these histograms.
2. **Our own CNN:** a small convolutional network trained from scratch, which learns its own representation with feature extraction layers and a classification layer.
3. **Pretrained CNNs:** ResNet18 and ResNet50 pretrained on ImageNet, fine tuned on our images (transfer learning).
4. **Stronger backbone:** a frozen DINOv2 ViT-L/14 vision transformer used as a feature extractor, with a logistic regression on top of its features.

All the computations were done on a CPU, without any GPU.

## Prerequisites

- Git
- One of the following:
  - uv (recommended): it installs the right Python version and the exact versions of the dependencies (`uv.lock`) automatically;
  - or Python with pip, in the version required in `pyproject.toml` (`requires-python`).

## Installation

1. **Clone the repository:**
```sh
git clone https://github.com/RayyyZen/AniClass.git
cd AniClass
```

2. **Install the dependencies**, with uv **or** with pip.

**With uv**

Install uv if you do not have it yet:
```sh
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# or with pip
pip install uv
```

Then create the virtual environment (`.venv`) and install the dependencies:
```sh
uv sync
```

**With pip**

```sh
python -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

## Data

The data is not included in this repository, you will need to download it then extract it into `data/raw/`:
```
data/raw
├── train
│   ├── chicken
│   ├── elephant
│   ├── ...
│   └── tiger
└── test
```

The extracted local descriptors (`data/features/`) are not included either, as they are too large: they are computed by the notebooks.

## Running the notebooks

The notebooks must be run from the environment created above, in order (01 to 08), as some notebooks use the results of the previous ones. Several ways are possible:

**JupyterLab with uv**
```sh
uv run jupyter lab
```

**JupyterLab with pip** (with the virtual environment activated)
```sh
jupyter lab
```

JupyterLab starts a local server and prints its address in the terminal, usually `http://localhost:8888/lab?token=...`. It normally opens in your browser automatically; otherwise copy this address into your browser. To use the classic Jupyter Notebook interface instead, run `uv run --with notebook jupyter notebook` (with pip: `pip install notebook` then `jupyter notebook`).

**In an IDE** (VS Code, PyCharm, ...)

Open the `AniClass` folder, open a notebook and select the Python interpreter of the `.venv` folder as kernel. In VS Code, this needs the *Python* and *Jupyter* extensions.

The `results/` and `submissions/` folders are not included in this repository: they are created when the notebooks are run. The costly computations (scores of the grid searches, trained networks, DINOv2 features) are stored in `results/` the first time they are run, and loaded from there the next times, and the predictions submitted to Kaggle are written in `submissions/`. Running all the notebooks for the first time takes several hours on a CPU (for example about 2 hours only to extract the DINOv2 features), but the notebooks are saved with their outputs, so all the results can be read without running them.

## Structure

```
.
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── requirements.txt
├── AniClass.png
├── data
│   ├── raw              # competition images (not included)
│   │   ├── train
│   │   └── test
│   └── features         # local descriptors extracted from the images (not included)
│       ├── train
│       └── test
├── images               # illustrations used in the notebooks
├── notebooks            # the 8 notebooks, with their outputs
├── results              # cached results, to avoid recomputing them (generated, not included)
│   ├── bovw
│   ├── cnn
│   ├── resnet
│   └── backbone
├── src                  # source code of the functions used in the notebooks
│   ├── config.py        # paths and global parameters (seed, ...)
│   ├── starter_kit      # helpers and descriptor extraction of the starter kit
│   ├── utils            # data loading, images, caching, submissions
│   ├── display          # plots and code display in the notebooks
│   ├── bovw             # descriptors, visual vocabulary, classifiers
│   └── deep             # datasets, training loops, CNN, ResNet, backbone
└── submissions          # predictions submitted to Kaggle (generated, not included)
    ├── bovw
    ├── cnn
    ├── resnet
    └── backbone
```

## Notebooks

### 01_data_exploration.ipynb

We explore the training and test sets to get familiar with the raw images: we check that all the images can be loaded, and we analyse the image formats, the number of images per class (the classes are imbalanced), the image dimensions and some examples of images, to decide how to load and represent them.

### 02_preprocessing.ipynb

We introduce the BoVW representation and its first step, feature extraction: why we extract features, how interesting points are detected and described by local descriptors, the format of the extracted descriptors, the differences between the six descriptor types, and the distributions of the number of descriptors per image and of their dimension.

### 03_bovw.ipynb

We use the extracted descriptors to build the visual vocabulary with K-Means and encode each image as a BoVW histogram. We then study the shape of this representation, the visual words that contribute the most, and check that the encoding is valid and ready to be used.

### 04_bovw_classifiers.ipynb

We split the labelled data into a train set and a test set, then select the descriptor and the vocabulary size, and fine tune the hyperparameters of four classifiers (SVM, Naive Bayes, Random Forest and Logistic Regression) with a 5-fold cross-validation, the vocabulary being rebuilt in each fold. We interpret each result and evaluate the final models on the test set.

### 05_bovw_analysis.ipynb

We analyse the limits of the BoVW representation: soft voting ensembles of our classifiers, a PCA to see how many components are needed, and learning curves to see whether more data would help. They show that the limit comes from the representation, which loses information such as the position of the patterns in the image.

### 06_cnn.ipynb

We move to deep learning with convolutional neural networks: how convolutions, feature maps, feature extraction and classification layers work, and how they differ from fully connected neural networks. We implement our own CNN with PyTorch, train it with and without data augmentation, compare it to the BoVW models, and use its learning curve to see that it would need much more data.

### 07_pretrained_resnet.ipynb

As the amount of data limits our CNN, we use transfer learning: ResNet18 and ResNet50, pretrained on more than a million ImageNet images, have their last layer replaced and are fine tuned on our images with different depths. We then try to improve ResNet50 with data augmentation, test-time augmentation, temperature scaling, a OneCycle learning rate schedule, several seeds and ensembles.

### 08_stronger_backbone.ipynb

As ResNet50 reaches its limit, we use a stronger backbone: DINOv2 ViT-L/14, a vision transformer trained in a self-supervised way (without labels) on 142 million images. Its weights are kept frozen, it is used only as a feature extractor, and a logistic regression is trained on its features. Without any fine tuning, it outperforms all our previous models.

## License

This project is licensed under the BSD 2-Clause License. See the [LICENSE](LICENSE) file for details.