"""Offline prediction parity check for this project's trusted cloudpickle exports.

Run python src/verify_package.py [--package PATH]. Exit 0 on success, 1 on failure.
Only open packages you trust. A manifest checks integrity, not authorship.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import cloudpickle
import pandas as pd
import yaml

DEFAULT = Path(__file__).resolve().parents[1] / "model_package"
COLUMNS = {
    "engine_rpm": "Engine rpm",
    "lub_oil_pressure": "Lub oil pressure",
    "fuel_pressure": "Fuel pressure",
    "coolant_pressure": "Coolant pressure",
    "lub_oil_temp": "lub oil temp",
    "coolant_temp": "Coolant temp",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_files(root):
    check(root.is_dir(), f"Missing package {root}. Run the champion export first.")
    paths = {}
    for path in root.rglob("*"):
        check(not path.is_symlink(), f"Unexpected link: {path}")
        if path.is_file() and path != root / "manifest.json":
            paths[path.relative_to(root).as_posix()] = path
    manifest = read(root / "manifest.json")
    check(manifest["algorithm"] == "sha256" and manifest["package_version"] == "1.0",
          "Unsupported manifest format")
    expected = manifest["files"]
    check(set(paths) == set(expected), f"Missing or unexpected files: {sorted(set(paths) ^ set(expected))}")
    for name, path in paths.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        check(digest == expected[name], f"Checksum mismatch: {name}")
    print(f"1. Integrity PASS for {len(paths)} files")


def load_package(root):
    verify_files(root)
    meta = read(root / "metadata.json")
    rule = read(root / "decision_config.json")
    spec = yaml.safe_load((root / "model" / "MLmodel").read_text(encoding="utf-8"))
    check(meta["model_name"] == "EngineConditionClassifier" and meta["alias_at_export"] == "champion"
          and meta["approval_status"] == "approved" and meta["recommendation"] == "GO",
          "Missing approved champion status at export")
    check(meta["training_run_id"] == spec["run_id"] and
          rule["model_uri"] == meta["source"] == "models:/" + spec["model_id"],
          "Model identity differs across package files")
    check(rule["comparison_operator"] == ">=" and rule["positive_class"] == 1
          and 0 <= rule["threshold"] <= 1 and rule["threshold"] == meta["threshold"],
          "Invalid decision configuration")
    features = rule["features"]
    check(len(features) == len(COLUMNS) and set(features) == set(COLUMNS.values()),
          "Unexpected feature schema")
    print(f"2. {meta['model_name']} v{meta['model_version']} | class 1 when score >= {rule['threshold']}")

    # Read the local model only. Never follow artifact_path or resolve registry aliases.
    flavor = spec["flavors"]["sklearn"]
    check(flavor["serialization_format"] == "cloudpickle" and flavor["pickled_model"] == "model.pkl",
          "Expected this project's cloudpickle model.pkl")
    with (root / "model" / "model.pkl").open("rb") as stream:
        model = cloudpickle.load(stream)
    check(list(model.feature_names_in_) == features, "Fitted feature names or order differ")
    check(set(model.classes_) == {0, 1}, "Expected binary classes 0 and 1")
    print(f"3. Loaded local {type(model).__name__} with {len(features)} features")
    return model, rule


def predict(model, rule, reading):
    check(set(reading) == set(COLUMNS), "Example has missing or extra sensors")
    row = {COLUMNS[key]: value for key, value in reading.items()}
    x = pd.DataFrame([row], columns=rule["features"], dtype=float)
    index = list(model.classes_).index(rule["positive_class"])
    score = float(model.predict_proba(x)[0, index])
    check(0 <= score <= 1, "Invalid probability")
    return score, int(score >= rule["threshold"])


def verify(root):
    model, rule = load_package(root)
    references = read(root / "prediction_example.json")
    examples = references["examples"]
    tol = float(references["absolute_tolerance"])
    check(0 <= tol <= 1e-6 and len(examples) == 3, "Expected three examples and tolerance <= 1e-6")
    print(f"4. Prediction check | absolute tolerance {tol:g}")
    print("Engine    Expected      Actual    Expected class   Actual class   Result")
    failures = []
    for i, case in enumerate(examples, 1):
        score, label = predict(model, rule, case["input"])
        expected = case["expected_output"]
        target = float(expected["probability_class_1"])
        category = expected["predicted_class"]
        passed = (0 <= target <= 1 and abs(score - target) <= tol and label == category)
        print(f"{i:>6}  {target:>10.7f}  {score:>10.7f}  {category:>16}  {label:>13}   "
              f"{'PASS' if passed else 'FAIL'}")
        if not passed:
            failures.append(i)
    check(not failures, f"Prediction mismatch for examples {failures}")
    print("PASS: All three local predictions match the exported references.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT, help="Path to a trusted model_package")
    args = parser.parse_args()
    try:
        verify(args.package)
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
