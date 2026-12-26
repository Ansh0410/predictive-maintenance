from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "splits"
REPORT_DIR = ROOT_DIR / "reports"

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

TARGET = "Engine Condition"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_val = val.drop(columns=[TARGET])
y_val = val[TARGET]
models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_leaf=30,
        random_state=42
    ),

    "Optimized Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=6,
        min_samples_leaf=200,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=30,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
}
def evaluate_model(name, model):

    train_probabilities = model.predict_proba(
        X_train
    )[:, 1]

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    predictions = model.predict(X_val)

    train_auc = roc_auc_score(
        y_train, train_probabilities
    )

    val_auc = roc_auc_score(
        y_val, probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": name,

        "Training AUC": train_auc,

        "Validation AUC": val_auc,

        "Generalization Gap": train_auc - val_auc,

        "Accuracy": accuracy_score(
            y_val, predictions
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_val, predictions
        ),

        "Fault Recall": recall_score(
            y_val, predictions
        ),

        "Healthy Recall": recall_score(
            y_val, predictions, pos_label=0
        ),

        "Fault Precision": precision_score(
            y_val, predictions, zero_division=0
        ),

        "Fault F1": f1_score(
            y_val, predictions, zero_division=0
        ),

        "False Negatives": fn,

        "False Positives": fp
    }
def evaluate_matched_recall(
    name, model, target_recall=0.90
):

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_val,
        probabilities,
        drop_intermediate=False
    )

    eligible = np.where(
        tpr >= target_recall
    )[0]

    best_index = eligible[
        np.argmin(fpr[eligible])
    ]

    selected_threshold = thresholds[best_index]

    predictions = (
        probabilities >= selected_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": name,

        "Threshold": selected_threshold,

        "Fault Recall": tp / (tp + fn),

        "Healthy Recall": tn / (tn + fp),

        "False Negatives": fn,

        "False Positives": fp
    }
results = []
matched_results = []

for name, model in models.items():

    print(f"\nTraining: {name}")

    # Train the model
    model.fit(X_train, y_train)

    # Evaluate default classification performance
    results.append(
        evaluate_model(name, model)
    )

    # Evaluate at minimum 90% fault recall
    matched_results.append(
        evaluate_matched_recall(name, model)
    )

    print(f"Completed: {name}")
assert len(results) == len(models)
assert len(matched_results) == len(models)

comparison = pd.DataFrame(results)

matched_comparison = pd.DataFrame(
    matched_results
)

print("\nModel Performance Comparison:")

print(
    comparison.round(4)
    .to_string(index=False)
)

print("\nModel Comparison at Minimum 90% Fault Recall:")

print(
    matched_comparison.round(4)
    .to_string(index=False)
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

param_grid = {
    "max_depth": [4, 6, 8],

    "min_samples_leaf": [30, 100, 200]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)
grid = GridSearchCV(

    estimator=RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        n_jobs=1
    ),

    param_grid=param_grid,

    scoring="roc_auc",

    cv=cv,

    return_train_score=True,

    n_jobs=-1,

    verbose=1
)
print("\nTuning Random Forest...")

grid.fit(X_train, y_train)

print("\nBest Hyperparameters:")
print(grid.best_params_)

print("\nBest CV ROC-AUC:")
print(grid.best_score_)
tuning_results = pd.DataFrame(
    grid.cv_results_
)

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

print("\nRandom Forest Tuning Results:")

print(
    tuning_summary.round(4)
    .to_string(index=False)
)  
best_rf = grid.best_estimator_

optimized_result = evaluate_model(
    "Optimized Random Forest",
    best_rf
)

optimized_matched = evaluate_matched_recall(
    "Optimized Random Forest",
    best_rf
)

print("\nOptimized Random Forest Performance:")

print(
    pd.DataFrame([optimized_result])
    .round(4)
    .to_string(index=False)
)

print("\nOptimized Random Forest - Matched Recall:")

print(
    pd.DataFrame([optimized_matched])
    .round(4)
    .to_string(index=False)
)