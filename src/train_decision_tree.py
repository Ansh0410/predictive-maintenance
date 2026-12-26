from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.tree import (
    DecisionTreeClassifier,
    export_text
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "splits"

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

TARGET = "Engine Condition"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_val = val.drop(columns=[TARGET])
y_val = val[TARGET]
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_leaf=30,
    random_state=42
)

model.fit(X_train, y_train)

print("Tree Depth:", model.get_depth())
print("Number of Leaves:", model.get_n_leaves())
print("\nDecision Tree Rules:")

print(export_text(
    model,
    feature_names=X_train.columns.tolist(),
    max_depth=3
))
train_probabilities = model.predict_proba(X_train)[:, 1]

probabilities = model.predict_proba(X_val)[:, 1]

predictions = model.predict(X_val)

print("\nTraining ROC-AUC:")
print(roc_auc_score(y_train, train_probabilities))

print("\nValidation ROC-AUC:")
print(roc_auc_score(y_val, probabilities))

print("\nValidation Accuracy:")
print(accuracy_score(y_val, predictions))

print("\nBalanced Accuracy:")
print(balanced_accuracy_score(y_val, predictions))

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))
target_recall = 0.90

fpr, tpr, thresholds = roc_curve(
    y_val,
    probabilities,
    drop_intermediate=False
)

eligible = np.where(tpr >= target_recall)[0]

best_index = eligible[
    np.argmin(fpr[eligible])
]

selected_threshold = thresholds[best_index]

matched_predictions = (
    probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val,
    matched_predictions,
    labels=[0, 1]
).ravel()

print("\nPerformance at Minimum 90% Fault Recall:")

print("Selected Threshold:", selected_threshold)
print("Fault Recall:", tp / (tp + fn))
print("Healthy Recall:", tn / (tn + fp))
print("False Negatives:", fn)
print("False Positives:", fp)

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)
param_grid = {

    "max_depth": [
        2, 3, 4, 5, 6, 8, 10, None
    ],

    "min_samples_leaf": [
        10, 30, 50, 100, 200
    ]
}
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
grid = GridSearchCV(

    estimator=DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),

    param_grid=param_grid,

    scoring="roc_auc",

    cv=cv,

    return_train_score=True,

    n_jobs=-1,

    verbose=1
)
grid.fit(X_train, y_train)

print("\nBest Hyperparameters:")
print(grid.best_params_)

print("\nBest Cross-Validation ROC-AUC:")
print(grid.best_score_)
tuning_results = pd.DataFrame(grid.cv_results_)

tuning_summary = tuning_results[[
    "param_max_depth",
    "param_min_samples_leaf",
    "mean_train_score",
    "mean_test_score",
    "std_test_score"
]].copy()

tuning_summary["Generalization Gap"] = (
    tuning_summary["mean_train_score"]
    - tuning_summary["mean_test_score"]
)

tuning_summary = tuning_summary.sort_values(
    "mean_test_score",
    ascending=False
)

print("\nTop 10 Decision Tree Configurations:")

print(
    tuning_summary.head(10)
    .round(4)
    .to_string(index=False)
)
best_model = grid.best_estimator_

best_probabilities = best_model.predict_proba(
    X_val
)[:, 1]

best_predictions = best_model.predict(X_val)

print("\nOptimized Validation ROC-AUC:")

print(
    roc_auc_score(y_val, best_probabilities)
)

print("\nOptimized Validation Accuracy:")

print(
    accuracy_score(y_val, best_predictions)
)

print("\nOptimized Tree Depth:")
print(best_model.get_depth())

print("\nOptimized Number of Leaves:")
print(best_model.get_n_leaves())
fpr, tpr, thresholds = roc_curve(
    y_val,
    best_probabilities,
    drop_intermediate=False
)

eligible = np.where(tpr >= 0.90)[0]

best_index = eligible[
    np.argmin(fpr[eligible])
]

selected_threshold = thresholds[best_index]

optimized_predictions = (
    best_probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val,
    optimized_predictions,
    labels=[0, 1]
).ravel()

print("\nOptimized Tree - Minimum 90% Fault Recall:")

print("Threshold:", selected_threshold)
print("Fault Recall:", tp / (tp + fn))
print("Healthy Recall:", tn / (tn + fp))
print("False Negatives:", fn)
print("False Positives:", fp)