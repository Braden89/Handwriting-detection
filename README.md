# Handwriting Detection Project

This project trains a handwritten-letter classifier using the local EMNIST Letters dataset stored in the `gzip/` folder. The model is a small PyTorch convolutional neural network that classifies isolated handwritten letters from A to Z.

The EMNIST files are already included in MNIST-style gzip IDX format, so the training script reads them directly without downloading anything.

## Files

- `train_handwriting_model.py`: trains and evaluates the CNN
- `plot_results.py`: creates a results graph from `results.json`
- `gzip/`: local EMNIST dataset files
- `results.json`: saved training and evaluation metrics
- `results_graph.png`: generated accuracy and confusion matrix graph

## Requirements

Install Python 3.10 or newer, then install the Python packages used by the project:

```powershell
python -m pip install numpy torch scikit-learn matplotlib
```

If PyTorch needs a different install command for your machine, use the command from the official PyTorch installer page, then install the remaining packages with:

```powershell
python -m pip install numpy scikit-learn matplotlib
```

## Run the model

From this project folder, run:

```powershell
python train_handwriting_model.py
```

The script will:

- load the local EMNIST Letters train and test gzip files
- create a stratified validation split from the training data
- preprocess the `28 x 28` grayscale images into tensors
- train the CNN on CPU
- save metrics and the confusion matrix to `results.json`

## Make a graph

After training has created `results.json`, run:

```powershell
python plot_results.py
```

This saves `results_graph.png` with:

- validation and test accuracy
- a confusion matrix heatmap

## Run Everything

```powershell
python train_handwriting_model.py
python plot_results.py
```

## Current result

The latest CNN run reached:

- validation accuracy: `0.9154`
- test accuracy: `0.9153`

The dataset sizes for that run were:

- training samples: `112,320`
- validation samples: `12,480`
- test samples: `20,800`

## Why this helps

This project demonstrates:

- loading and validating a real handwritten-letter dataset
- building a practical train/validation/test workflow
- training and evaluating a CNN on image data
- reasoning about system-level fit between the dataset and the project goal
