from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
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
dummy = DummyClassifier(strategy="most_frequent")

dummy.fit(X_train, y_train)

dummy_predictions = dummy.predict(X_val)

print("Dummy Model Accuracy:")
print(accuracy_score(y_val, dummy_predictions))
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])
model.fit(X_train, y_train)
predictions = model.predict(X_val)

probabilities = model.predict_proba(X_val)[:, 1]

print("\nLogistic Regression Accuracy:")
print(accuracy_score(y_val, predictions))

print("\nBalanced Accuracy:")
print(balanced_accuracy_score(y_val, predictions))

print("\nROC-AUC:")
print(roc_auc_score(y_val, probabilities))

print("\nClassification Report:")
print(classification_report(y_val, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

from sklearn.metrics import recall_score

results = []

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:

    threshold_predictions = (
        probabilities > threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_val, threshold_predictions
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_val, threshold_predictions
        ),
        "Recall Class 0": recall_score(
            y_val, threshold_predictions, pos_label=0
        ),
        "Recall Class 1": recall_score(
            y_val, threshold_predictions, pos_label=1
        )
    })

threshold_results = pd.DataFrame(results)

print("\nThreshold Analysis:")
print(threshold_results.round(4).to_string(index=False))