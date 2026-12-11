# Lesson 4 - Evaluating a model

## Train and test split
A model must be evaluated on data it did not see during training. The usual first step is to split the data into a training set (often 70 to 80 percent) and a test set. The test set is used only once, at the end, to estimate performance on new data.

## Data leakage
Leakage happens when information from the test set reaches training. A classic example is scaling or imputing the whole dataset before splitting: the training set then knows the mean of the test set. Another example is having the same patient in both sets. Leakage makes results look better than they will be in practice.

## Metrics for classification
Accuracy is the fraction of correct predictions, but it is misleading when classes are imbalanced: if 95 percent of exams are normal, a model that always says normal has 95 percent accuracy. Precision is the fraction of predicted positives that are truly positive. Recall (sensitivity) is the fraction of real positives that the model finds. The F1 score is the harmonic mean of precision and recall.

## Metrics for regression
The mean absolute error (MAE) is the average absolute difference between prediction and truth, in the unit of the target. The root mean squared error (RMSE) penalizes large errors more. R squared tells how much of the variance the model explains compared with always predicting the mean.

## Confusion matrix
The confusion matrix counts true positives, false positives, true negatives and false negatives. It shows which kind of mistake the model makes, which matters when a false negative is much more costly than a false positive, as in screening tests.
