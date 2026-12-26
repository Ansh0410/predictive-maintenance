from pathlib import Path
import hashlib
import json

import pandas as pd
import numpy as np
import yaml

import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from preprocessing_analysis import build_pipeline

from model_evaluation import (
    evaluate_model,
    evaluate_matched_recall
)

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "splits"

REPORT_DIR = ROOT_DIR / "reports" / "runs"

CONFIG_FILE = ROOT_DIR / "params.yaml"

with open(CONFIG_FILE, "r") as file:
    config = yaml.safe_load(file)

TARGET = config["target"]
FEATURES = config["features"]

TARGET_RECALL = config["target_recall"]
def load_dataset(filename):

    df = pd.read_csv(DATA_DIR / filename)

    required_columns = FEATURES + [TARGET]

    if set(df.columns) != set(required_columns):
        raise ValueError(
            f"Schema mismatch in {filename}"
        )

    X = df[FEATURES].apply(
        pd.to_numeric,
        errors="raise"
    ).astype(float)

    y = df[TARGET]

    if y.isna().any():
        raise ValueError("Missing target labels")

    if set(y.unique()) != {0, 1}:
        raise ValueError("Invalid target classes")

    if np.isinf(X.to_numpy()).any():
        raise ValueError(
            f"Infinite sensor values in {filename}"
        )

    print(f"\nMissing values in {filename}:")
    print(X.isna().sum())

    return X, y


X_train, y_train = load_dataset("train.csv")

X_val, y_val = load_dataset("validation.csv")

if X_train.isna().all().any():
    raise ValueError(
        "At least one training feature is entirely missing"
    )
database_path = ROOT_DIR / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{database_path.as_posix()}"
)

mlflow.set_experiment(
    "Predictive Maintenance"
)
def file_hash(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1048576), b""
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


dataset_versions = {

    "raw_data_sha256": file_hash(
        ROOT_DIR / "data" / "engine_data.csv"
    ),

    "train_data_sha256": file_hash(
        DATA_DIR / "train.csv"
    ),

    "validation_data_sha256": file_hash(
        DATA_DIR / "validation.csv"
    )
}
model_classes = {

    "logistic_regression": LogisticRegression,

    "decision_tree": DecisionTreeClassifier,

    "random_forest": RandomForestClassifier,

    "xgboost": XGBClassifier
}


def create_model(spec):

    algorithm = spec["algorithm"]

    parameters = spec["parameters"]

    estimator = model_classes[algorithm](
        **parameters
    )

    return build_pipeline(
        estimator,
        scaling=spec["scaling"]
    )
results = []
matched_results = []

with mlflow.start_run(
    run_name="Model Comparison"
) as parent_run:

    batch_id = parent_run.info.run_id

    output_dir = REPORT_DIR / batch_id
    output_dir.mkdir(parents=True, exist_ok=True)

    mlflow.log_artifact(str(CONFIG_FILE))

    mlflow.log_dict(
        dataset_versions,
        "dataset_versions.json"
    )

    # Preserve DVC metadata with the experiment
    for path in [
        ROOT_DIR / "data" / "engine_data.csv.dvc",
        ROOT_DIR / "data" / "splits.dvc"
    ]:

        if path.exists():
            mlflow.log_artifact(
                str(path),
                artifact_path="dvc_metadata"
            )

    for name, spec in config["models"].items():

        print(f"\nTraining: {name}")

        with mlflow.start_run(
            run_name=name,
            nested=True
        ) as child_run:

            model = create_model(spec)

            # Fits preprocessing and classifier
            model.fit(X_train, y_train)

            metrics = evaluate_model(
                model,
                X_train,
                y_train,
                X_val,
                y_val
            )

            matched = evaluate_matched_recall(
                model,
                X_val,
                y_val,
                TARGET_RECALL
            )

            # Log configuration
            mlflow.log_params({
                "algorithm": spec["algorithm"],
                "scaling": spec["scaling"],
                "imputation": "median",
                "target_recall": TARGET_RECALL,
                **spec["parameters"]
            })

            # Log default threshold metrics
            mlflow.log_metrics({
                k: float(v)
                for k, v in metrics.items()
            })

            # Log matched recall metrics
            mlflow.log_metrics({
                f"matched_{k}": float(v)
                for k, v in matched.items()
            })

            mlflow.set_tags(dataset_versions)

            # Save fitted preprocessing + model
            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=X_train.head(3),
                serialization_format="cloudpickle"
            )

            # Save operational decision rule
            mlflow.log_dict({

                "features": FEATURES,
                "positive_class": 1,
                "threshold": matched["threshold"],
                "comparison_operator": ">=",
                "model_uri": model_info.model_uri

            }, "decision_config.json")

            results.append({
                "Model": name,
                "Run ID": child_run.info.run_id,
                **metrics
            })

            matched_results.append({
                "Model": name,
                **matched
            })

            print(f"Completed: {name}")

    # Data quality gate for experiment completeness
    assert len(results) == len(config["models"])

    assert len(matched_results) == len(
        config["models"]
    )

    comparison = pd.DataFrame(results)

    matched_comparison = pd.DataFrame(
        matched_results
    )

    comparison.to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    matched_comparison.to_csv(
        output_dir / "matched_recall_comparison.csv",
        index=False
    )

    mlflow.log_artifacts(
        str(output_dir),
        artifact_path="reports"
    )

    print("\nModel Comparison:")

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nMatched Recall Comparison:")

    print(
        matched_comparison.round(4)
        .to_string(index=False)
    )

    print("\nReports saved to:", output_dir)