# Weekly Part B Capstone Submission

## Project Context

My capstone project goal is to detect handwritten letters that a person has written. For this week's scoped implementation, I switched to the Kaggle handwriting recognition dataset, which contains images of handwritten names and matching text labels.

This dataset is closer to my project than the earlier built-in digit dataset because it contains real handwriting images with alphabetic labels. However, it still is not a perfect match for isolated letter recognition because each image shows a full handwritten name rather than a single standalone character.

## This Week's Technique or Evaluation Concept

This week focused on engineering and system-level considerations in deep learning rather than architectural novelty. In my project context, that means thinking about issues such as:

- whether the available dataset matches the real task
- how to split data into training, validation, and test sets
- how to standardize inputs
- how to prevent overtraining with early stopping
- whether the model choice is practical for the size and constraints of the project

## How the Technique Applies to My Project

The technique applies well, but still only partially.

It applies because handwriting recognition is a supervised classification problem, and I can use image-based classification methods to learn patterns from handwritten text. The engineering choices around preprocessing, validation, label construction, and model practicality are directly relevant to a future handwritten-letter detector.

It is only a partial fit because the dataset labels entire names, not isolated letters. To make the data usable for my capstone objective, I derived the first letter of each handwritten name as the target label and cropped the left side of each image so the model would focus on the initial character.

## Scoped Implementation

I implemented a small training pipeline in Python using `kagglehub`, `Pillow`, and `scikit-learn`.

The workflow was:

1. Download or load the Kaggle handwriting recognition dataset.
2. Read the provided train, validation, and test label files.
3. Convert each full-name label into a first-letter label from `A` to `Z`.
4. Crop the left side of each handwritten-name image to emphasize the first character.
5. Resize the cropped image into a fixed-size grayscale input.
6. Train a small convolutional neural network in PyTorch.
7. Evaluate validation and test accuracy and save the results.

This implementation let me use a handwriting dataset that is much closer to the real project context while still keeping the workflow simple enough to run on a local CPU.

## Observations and Outcomes

The model trained successfully on the handwritten-name dataset and produced moderate accuracy on the derived letter-classification task. In the final run, the convolutional model reached `0.4167` validation accuracy and `0.4126` test accuracy. This suggests that the overall pipeline is workable from an engineering standpoint and that model choice matters substantially on this dataset.

However, the result should still be interpreted carefully. Each image contains a full name, so the model is not learning from perfectly isolated letters. It is learning from a cropped region that is intended to emphasize the first character. That means the result is closer to my real project than the digit dataset was, but it still includes a mismatch between the training input and the ideal task framing.

The comparison to the earlier baseline was also important. A simpler logistic-regression model only reached about `0.14` test accuracy on the same derived task, while the CNN improved that to about `0.41`. That does not mean the problem is solved, but it does show that a more suitable vision model captures useful handwriting structure that the simpler baseline missed.

The most important outcome from this week was not just the score itself. The main takeaway was that engineering choices such as label construction, image preprocessing, validation strategy, and model class strongly affect whether a real-world handwriting dataset can be adapted to my project goal.

## Evidence and Reasoning

I judge this week's technique to be a good fit at the workflow level and a better, but still partial, fit at the project level.

It is a good fit at the workflow level because my project needs:

- an image classification pipeline
- a train/validation/test evaluation structure
- practical decisions about model capacity and training control

It is only a partial fit at the project level because:

- the dataset images contain full names rather than isolated letters
- the first-letter labels are derived rather than given directly as standalone character annotations
- cropping the left side of the image is a reasonable engineering approximation, but not a perfect segmentation method

Because of these mismatches, this week's work supports feasibility analysis and pipeline design more than final task validity.

## Limitations, Failures, or Blockers

The main blocker is task mismatch inside the dataset itself. Even though the data contains handwritten names and labels, it does not provide isolated letter images with direct per-character annotations.

A second limitation is that I used a simple cropping strategy to focus on the first character. This may still include parts of later letters or miss part of the first one depending on handwriting style and spacing, which likely contributed to the low accuracy.

A third limitation is that even though the CNN improved accuracy, it still treats the problem as fixed-size image classification instead of full OCR or explicit character segmentation. That means it is a useful step forward, but not yet a complete solution to handwritten-letter recognition in a broader real-world setting.

## What This Reveals About My Project

This week's work shows that the general training pipeline is feasible, but the exact labeling structure of the dataset strongly affects whether the system meaningfully reflects the real project task.

It also reveals that my project framing should clearly separate:

- proof of workflow feasibility using a real handwriting dataset that can be adapted into letter labels
- true project validation using handwritten-letter data that matches the final objective more directly

That distinction matters because otherwise I could report a working model that appears successful while still not solving the real capstone problem.

## Next Steps

My next steps are:

1. Look for a handwritten-letter dataset that better matches the final project objective.
2. Reuse the same preprocessing and evaluation structure on the better-matched dataset.
3. Test whether an even stronger computer-vision or OCR-style model improves results when the data remains word-level rather than character-level.
4. If needed, add explicit character segmentation instead of relying on a simple crop.

## Sections Not Applicable This Week

Not applicable for this project at this stage.
