from pathlib import Path

import mlflow
from mlflow import MlflowClient


ROOT_DIR = Path(__file__).resolve().parents[1]

DATABASE_PATH = ROOT_DIR / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{DATABASE_PATH.as_posix()}"
)

client = MlflowClient()
MODEL_NAME = "EngineConditionClassifier"

MODEL_ALIAS = "candidate"

model_version = client.get_model_version_by_alias(
    MODEL_NAME,
    MODEL_ALIAS
)

print("\nRegistered Model Information")

print("Model Name:", model_version.name)
print("Version:", model_version.version)
print("Run ID:", model_version.run_id)
print("Status:", model_version.status)
print("Source:", model_version.source)
print("Aliases:", model_version.aliases)
print("Tags:", model_version.tags)  
run = client.get_run(model_version.run_id)

print("\nTraining Run Information")

print("Run Name:", run.info.run_name)

print("\nHyperparameters")

for key, value in run.data.params.items():
    print(key, ":", value)

print("\nPerformance Metrics")

for key, value in run.data.metrics.items():
    print(key, ":", round(value, 4))
    import mlflow.sklearn

# Construct registered model URI
model_uri = (
    f"models:/{model_version.name}/"
    f"{model_version.version}"
)

print("\nModel URI:", model_uri)

# Load the trained model
model = mlflow.sklearn.load_model(model_uri)

print("\nModel loaded successfully")

print("\nModel Type:")
print(type(model))

print("\nModel Structure:")
print(model)
from mlflow.artifacts import load_dict

# Retrieve decision configuration
decision_uri = (
    f"runs:/{model_version.run_id}/"
    "decision_config.json"
)

decision_config = load_dict(decision_uri)

print("\nDecision Configuration:")

for key, value in decision_config.items():
    print(key, ":", value)

# Verify configuration belongs to this model
if decision_config["model_uri"] != model_version.source:
    raise ValueError(
        "Decision configuration does not match "
        "the registered model source."
    )

# Extract operational configuration
threshold = decision_config["threshold"]

features = decision_config["features"]

print("\nDecision Threshold:", threshold)

print("\nExpected Features:", features)
import pandas as pd
import numpy as np

# Simulated engine sensor readings
sample_data = pd.DataFrame(
    [
        [1200, 3.2, 6.5, 2.1, 85, 92],
        [1800, 2.1, 8.4, 1.5, 105, 110],
        [900, 4.2, 5.8, 2.8, 78, 85]
    ],
    columns=features
)

print("\nInput Engine Readings:")

print(sample_data.to_string(index=False))
probabilities = model.predict_proba(sample_data)

print("\nPrediction Probabilities:")

print(probabilities)
positive_class = decision_config["positive_class"]

positive_index = list(model.classes_).index(
    positive_class
)

positive_probabilities = probabilities[
    :, positive_index
]
# Default model classification
default_predictions = model.predict(sample_data)

# Classification using optimized threshold
optimized_predictions = (
    positive_probabilities >= threshold
).astype(int)
prediction_results = pd.DataFrame({
    "Engine": ["Engine 1", "Engine 2", "Engine 3"],
    "Probability_Class_1": positive_probabilities,
    "Default_Prediction": default_predictions,
    "Optimized_Prediction": optimized_predictions
})

print("\nPrediction Results:")

print(
    prediction_results.round(4).to_string(
        index=False
    )
)