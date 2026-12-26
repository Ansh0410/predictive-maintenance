from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

# 1. Define project paths

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "splits"
REPORT_DIR = ROOT_DIR / "reports"

# 2. Load datasets

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

TARGET = "Engine Condition"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_val = val.drop(columns=[TARGET])
y_val = val[TARGET]

print("Available Features:")
print(X_train.columns.tolist())

# 3. Define experiments

experiments = {
    "RPM Only": ["Engine rpm"],

    "RPM + Fuel Pressure": [
        "Engine rpm",
        "Fuel pressure"
    ],

    "All Six Sensors": X_train.columns.tolist()
}

# 4. Define model pipeline

def build_model():

    return Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=1000
        ))
    ])

# 5. Initialize result containers

results = []
matched_recall_results = []

target_recall = 0.90

# 6. Run experiments

for name, features in experiments.items():

    print(f"\nRunning Experiment: {name}")

    # Select features

    X_train_selected = X_train[features]
    X_val_selected = X_val[features]

    # Build and train model

    model = build_model()

    model.fit(X_train_selected, y_train)

    # Generate predictions and probabilities

    predictions = model.predict(X_val_selected)

    probabilities = model.predict_proba(
        X_val_selected
    )[:, 1]

    # ----------------------------------------
    # Analysis A: Default threshold performance
    # ----------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "Experiment": name,
        "Features": len(features),

        "ROC-AUC": roc_auc_score(
            y_val, probabilities
        ),

        "Accuracy": accuracy_score(
            y_val, predictions
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_val, predictions
        ),

        "Fault Recall": recall_score(
            y_val, predictions, pos_label=1
        ),

        "Healthy Recall": recall_score(
            y_val, predictions, pos_label=0
        ),

        "Fault Precision": precision_score(
            y_val, predictions,
            pos_label=1, zero_division=0
        ),

        "Fault F1": f1_score(
            y_val, predictions, pos_label=1
        ),

        "False Negatives": fn,
        "False Positives": fp
    })

    # ----------------------------------------
    # Analysis B: Minimum 90% fault recall
    # ----------------------------------------

    fpr, tpr, thresholds = roc_curve(
        y_val,
        probabilities,
        drop_intermediate=False
    )

    # Find eligible thresholds

    eligible = np.where(
        tpr >= target_recall
    )[0]

    # Select threshold with minimum false positive rate

    best_index = eligible[
        np.argmin(fpr[eligible])
    ]

    selected_threshold = thresholds[best_index]

    # Generate predictions at selected threshold

    matched_predictions = (
        probabilities >= selected_threshold
    ).astype(int)

    tn_m, fp_m, fn_m, tp_m = confusion_matrix(
        y_val,
        matched_predictions,
        labels=[0, 1]
    ).ravel()

    matched_recall_results.append({
        "Experiment": name,

        "Threshold": selected_threshold,

        "Fault Recall": tp_m / (tp_m + fn_m),

        "Healthy Recall": tn_m / (tn_m + fp_m),

        "False Negatives": fn_m,

        "False Positives": fp_m
    })

    print(f"Completed both analyses for: {name}")


# 7. Validate experiment completeness

assert len(results) == len(experiments)

assert len(matched_recall_results) == len(experiments)

# 8. Display feature contribution analysis

comparison = pd.DataFrame(results)

comparison["Incremental AUC"] = (
    comparison["ROC-AUC"].diff()
)

print("\nFeature Contribution Analysis:")

print(
    comparison.round(4).to_string(index=False)
)

# 9. Display matched recall analysis

matched_comparison = pd.DataFrame(
    matched_recall_results
)

print("\nModel Comparison at Minimum 90% Fault Recall:")

print(
    matched_comparison.round(4).to_string(index=False)
)

# 10. Save reports

REPORT_DIR.mkdir(exist_ok=True)

comparison.to_csv(
    REPORT_DIR / "feature_contribution_analysis.csv",
    index=False
)

matched_comparison.to_csv(
    REPORT_DIR / "matched_recall_analysis.csv",
    index=False
)

print("\nReports saved successfully.")