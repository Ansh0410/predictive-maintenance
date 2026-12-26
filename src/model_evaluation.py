import numpy as np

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


def evaluate_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val
):

    train_probabilities = model.predict_proba(
        X_train
    )[:, 1]

    val_probabilities = model.predict_proba(
        X_val
    )[:, 1]

    predictions = model.predict(X_val)

    train_auc = roc_auc_score(
        y_train, train_probabilities
    )

    val_auc = roc_auc_score(
        y_val, val_probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "training_auc": train_auc,

        "validation_auc": val_auc,

        "generalization_gap": (
            train_auc - val_auc
        ),

        "accuracy": accuracy_score(
            y_val, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),

        "fault_recall": recall_score(
            y_val, predictions
        ),

        "healthy_recall": recall_score(
            y_val, predictions, pos_label=0
        ),

        "fault_precision": precision_score(
            y_val, predictions, zero_division=0
        ),

        "fault_f1": f1_score(
            y_val, predictions, zero_division=0
        ),

        "false_negatives": int(fn),

        "false_positives": int(fp)
    }


def evaluate_matched_recall(
    model,
    X_val,
    y_val,
    target_recall=0.90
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

    threshold = thresholds[best_index]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "threshold": float(threshold),

        "fault_recall": tp / (tp + fn),

        "healthy_recall": tn / (tn + fp),

        "false_negatives": int(fn),

        "false_positives": int(fp)
    }