# Evaluating Machine Learning Models Honestly

Every machine learning project should start with a baseline: the simplest
method that could plausibly work, such as predicting the most common class or
using a single threshold rule. A fancy model only earns its complexity by
beating that baseline on data it has not seen. The train test split creates
that unseen data. The model learns from the training set, hyperparameter
choices are checked on a validation set, and the test set is touched once at
the end to estimate real-world performance. Peeking at the test set repeatedly
while tuning quietly turns it into training data and inflates the score.

Data leakage is the most common way evaluations lie. Leakage happens when
information from the test set influences training: scaling features using
statistics computed over the whole dataset, removing duplicate rows after
splitting instead of before, or letting records from the same person appear on
both sides of the split. The model then appears to generalise while actually
recognising things it has already seen. Fitting every preprocessing step
inside the training fold, and grouping records by person or time where that
matters, prevents most leakage.

Choosing metrics means deciding which mistakes hurt. Precision asks, of the
cases the model flagged, how many were correct. Recall asks, of the real
cases, how many the model found. The F1 score balances the two into one
number, and a confusion matrix shows the raw counts behind all three. With
imbalanced data, where one class is rare, accuracy can be near perfect for a
model that never predicts the rare class at all, so accuracy should never be
reported alone. Cross-validation, rotating which fold is held out, gives a
more stable estimate than a single split when data is limited.

Honest reporting is a habit, not a formatting choice. Report the dataset size,
the split strategy, the baseline result, and the metrics that matter for the
problem, including the unflattering ones. A model card or results table that
states limitations plainly, such as performance dropping on unseen people or
noisy sensors, is more useful to an employer or a clinician than a single
rounded accuracy figure with no context. Reproducibility completes the
picture: fixed random seeds, pinned library versions, and a script that
regenerates the results table from raw data.
