# Handwriting Detection Starter Project

This project trains a handwritten-letter classifier from the Kaggle handwriting recognition dataset.

The source data contains handwritten names rather than isolated letters. To better match a letter-detection goal, the training script uses the first character of each name as the label and crops the left side of each image to focus on that initial letter.

## Run the model

```powershell
python train_handwriting_model.py
```

The script will:

- download the Kaggle dataset with `kagglehub` if it is not already cached
- load the train, validation, and test CSV label files
- derive a 26-class letter target from the first character of each name
- preprocess handwritten-name images into fixed-size grayscale inputs
- train a small PyTorch CNN
- save metrics to `results.json`

## Make a graph

```powershell
python plot_results.py
```

This saves a graph image to `results_graph.png` with:

- a validation vs. test accuracy bar chart
- a confusion matrix heatmap

## Current result

The latest CNN run reached:

- validation accuracy: `0.4167`
- test accuracy: `0.4126`

That is still a large improvement over the earlier logistic-regression baseline, which was around `0.14` test accuracy on the same derived first-letter task.

## Why this still helps

This project lets you practice:

- data preprocessing
- model training and evaluation
- label engineering for an imperfect dataset
- reasoning about whether a dataset is a good fit for the real project goal

That last point is especially important for the capstone writeup, since the assignment emphasizes honest engineering judgment rather than just reporting a high score.
