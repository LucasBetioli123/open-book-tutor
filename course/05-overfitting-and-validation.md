# Lesson 5 - Overfitting and cross-validation

## Overfitting
A model overfits when it learns the noise of the training data instead of the general pattern. The sign is a large gap between training and validation performance: very low training error and much higher validation error. Underfitting is the opposite: the model is too simple and performs badly on both.

## How to reduce overfitting
Common remedies are collecting more data, using a simpler model, regularization (L1 or L2 penalties on the weights), early stopping, and for neural networks dropout and data augmentation.

## K-fold cross-validation
In k-fold cross-validation the data is split into k parts. The model is trained k times, each time leaving one part out for validation, and the k scores are averaged. With k = 5 every observation is used four times for training and once for validation. The spread of the k scores also shows how stable the model is.

## Grouped and temporal validation
When observations are not independent, the split must respect the structure. If a patient has several exams, use grouped cross-validation so the same patient is never in training and validation at the same time. For time series, always validate on a period that comes after the training period; random splits leak information from the future.

## Choosing hyperparameters
Hyperparameters, such as tree depth or learning rate, are chosen with cross-validation on the training data only. If the test set is used to pick hyperparameters it stops being an honest estimate of performance.
