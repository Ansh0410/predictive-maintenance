"""Inspect or export a trusted local MLflow champion from the project root.
python src/export_champion.py --inspect
python src/export_champion.py --export
Only load artifacts from a trusted local registry. Pickle loading executes code.
"""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import shutil
import sys
import argparse
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import sqlite3
import multiprocessing
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
NAME = "EngineConditionClassifier"


def connect(db):
    import mlflow
    from mlflow import MlflowClient


    uri = "sqlite:///" + db.as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient()


def inspect_snapshot(db, stage):
    from mlflow.artifacts import download_artifacts
    client = connect(db)
    mv = client.get_model_version_by_alias(NAME, "champion")
    print(f"{NAME}@champion -> version {mv.version} ({mv.status})")
    print("Training run:", mv.run_id)
    for tag in ("approval_status", "recommendation", "approved_evaluation_run_id",
                "evaluation_run_id", "promotion_run_id"):
        print(tag, mv.tags.get(tag, "missing"))

    def download(source, folder):
        dest = db.parent / folder
        dest.mkdir()
        return Path(download_artifacts(artifact_uri=source, dst_path=str(dest)))

    model = download(f"models:/{NAME}/{mv.version}", "model")
    rule_path = download(f"runs:/{mv.run_id}/decision_config.json", "rule")
    print("\nModel files")
    for p in sorted(model.rglob("*")):
        if p.is_file():
            print(p.relative_to(model), p.stat().st_size, "bytes")
    spec = yaml.safe_load((model / "MLmodel").read_text(encoding="utf-8"))
    rule = json.loads(rule_path.read_text(encoding="utf-8"))
    print("\nRecorded training environment")
    print("Python", spec["flavors"]["python_function"].get("python_version"))
    print("MLflow", spec.get("mlflow_version"))
    print("scikit-learn", spec["flavors"]["sklearn"].get("sklearn_version"))
    print("Model requirements")
    print((model / "requirements.txt").read_text(encoding="utf-8"))
    print("\nCurrent Python", platform.python_version())
    for name in ("mlflow", "scikit-learn", "xgboost", "cloudpickle", "numpy", "pandas", "scipy"):
        try:
            print(name, metadata.version(name))
        except metadata.PackageNotFoundError:
            print(name, "distribution missing")
    print("\nDecision rule", json.dumps(rule, indent=2))
    training = client.get_run(mv.run_id)
    score = training.data.metrics.get("matched_threshold")
    threshold = float(rule["threshold"])
    checks = {
        "Model source matches rule": rule["model_uri"] == mv.source,
        "Model belongs to training run": spec.get("run_id") == mv.run_id,
        "Decision operator and positive class": rule["comparison_operator"] == ">=" and rule["positive_class"] == 1,
        "Threshold matches training": score is not None and 0 <= threshold <= 1
            and math.isclose(threshold, score, abs_tol=1e-8),
    }
    for check, ok in checks.items():
        print(check, "PASS" if ok else "CHECK REQUIRED")
    if not all(checks.values()):
        raise ValueError("Inspection failed")
    if stage is None:
        print("Inspection only. No export or approval was performed.")
        return
    export(client, mv, model, rule_path, rule, stage, db.parent)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def snapshot(dest):
    # Keep any MLflow schema initialization isolated from the project's SQLite DB.
    source = ROOT / "mlflow.db"
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(dest)) as dst:
            src.backup(dst)
    return dest


def evidence(client, rule):
    """Verify the exact approved version, including its archived decision."""
    from api import ChampionStore
    from evaluate_registered_model import assess, BASELINE_KEYS
    from mlflow.artifacts import load_dict

    key = ChampionStore(client).identity()
    version, training_id, source, promotion_id, evaluation_id = key
    mv = client.get_model_version(NAME, version)
    training, evaluation, promotion = (client.get_run(r) for r in
                                       (training_id, evaluation_id, promotion_id))
    for run in (training, evaluation, promotion):
        require(run.info.status == "FINISHED" and run.info.lifecycle_stage == "active",
                f"Inactive or unfinished run {run.info.run_id}")
    tags = mv.tags
    audit = promotion.data.tags
    require(audit.get("promotion_status") == "verified" and
            audit.get("model_name") == NAME and audit.get("model_version") == version
            and audit.get("evaluation_run_id") == evaluation_id, "Invalid promotion run")
    record = load_dict(f"runs:/{promotion_id}/approval.json")
    result = load_dict(f"runs:/{promotion_id}/result.json")
    review = record["review"]
    require(record["run_id"] == promotion_id and review["model"] == NAME
            and review["version"] == version and review["source"] == source
            and review["training_run"] == training_id and review["evaluation_run"] == evaluation_id
            and record["approver"] == tags["approved_by"] == audit["approved_by"]
            and record["approved_at_utc"] == tags["approved_at_utc"]
            and result["aliases"]["champion"] == version, "Approval record mismatch")
    for tag in ("approval_status", "approved_by", "approved_at_utc",
                "approved_evaluation_run_id", "promotion_run_id"):
        require(result["verified_tags"][tag] == tags[tag], f"Approval mismatch for {tag}")

    params, metrics = evaluation.data.params, evaluation.data.metrics
    report = load_dict(f"runs:/{evaluation_id}/reports/evaluation.json")
    require(params["source_model"] == source == rule["model_uri"]
            and params["model_name"] == NAME and params["model_version"] == version
            and params["source_run_id"] == training_id and report["decision_config"] == rule
            and float(params["threshold"]) == review["threshold"] == rule["threshold"]
            and evaluation.data.tags["recommendation"] == "GO"
            and metrics["acceptance_passed"] == 1, "Evaluation mismatch")
    policy = {k.removeprefix("acceptance."): float(v) for k, v in params.items()
              if k.startswith("acceptance.")}
    require(policy == review["policy"] and "min_fault_recall" in policy,
            "Approved acceptance rules differ from evaluation")
    baseline = {k: training.data.metrics[v] for k, v in BASELINE_KEYS.items()}
    scores = {k.removeprefix("test_optimized_"): v for k, v in metrics.items()
              if k.startswith("test_optimized_")}
    decision = assess(policy, scores, baseline)
    require(decision == report["acceptance"] == review["decision"]
            and decision["recommendation"] == "GO", "Approved decision mismatch")
    for metric in ("auc", "fault_recall"):
        require(float(tags["test_" + metric]) == scores[metric], f"Mismatch for {metric}")
    info = dict(model_name=NAME, model_version=version, source=source, alias_at_export="champion",
                algorithm=tags.get("algorithm") or training.data.params.get("algorithm"),
                training_run_id=training_id, evaluation_run_id=evaluation_id,
                promotion_run_id=promotion_id, approval_status=tags["approval_status"],
                approved_by=tags["approved_by"], approved_at_utc=tags["approved_at_utc"],
                recommendation=decision["recommendation"], acceptance=policy,
                test_auc=scores["auc"], test_fault_recall=scores["fault_recall"],
                threshold=rule["threshold"])
    return key, info


def hashes(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        require(not path.is_symlink(), f"Unexpected link {path.name}")
        if path.is_file() and path != folder / "manifest.json":
            with path.open("rb") as stream:
                files[path.relative_to(folder).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def predict(model, rule, reading):
    import pandas as pd
    from api import COLUMNS, Reading
    values = Reading(**reading).model_dump()
    names = rule["features"]
    require(list(model.feature_names_in_) == names if hasattr(model, "feature_names_in_")
            else model.n_features_in_ == len(names), "Unexpected model inputs")
    require(set(model.classes_) == {0, 1}, "Unexpected class labels")
    row = {COLUMNS[k]: value for k, value in values.items()}
    frame = pd.DataFrame([row], columns=names, dtype=float)
    index = list(model.classes_).index(rule["positive_class"])
    score = float(model.predict_proba(frame)[0, index])
    require(0 <= score <= 1, "Invalid prediction")
    return dict(probability_class_1=score, predicted_class=int(score >= rule["threshold"]))


def export(client, mv, model_dir, rule_path, rule, stage, temp):
    import mlflow.sklearn
    from api import ChampionStore

    key, info = evidence(client, rule)
    require(key[:3] == (str(mv.version), mv.run_id, mv.source), "Champion mismatch")
    print("Approval, evaluation and promotion records verified.")
    original = ChampionStore(client).load(key)
    shutil.copytree(model_dir, stage / "model")
    shutil.copyfile(rule_path, stage / "decision_config.json")
    require(hashes(model_dir) == hashes(stage / "model"), "Model copy mismatch")
    saved = read(stage / "decision_config.json")
    require(saved == rule and tuple(saved["features"]) == original.features,
            "Copied rule mismatch")
    # Load from a local directory independently of the registered model URI.
    packaged = mlflow.sklearn.load_model(str(stage / "model"))
    examples = []
    for rpm, oil, fuel, coolant, oil_temp, coolant_temp in (
            (1200, 3.2, 6.5, 2.1, 85, 92), (1800, 2.1, 8.4, 1.5, 105, 110),
            (900, 4.2, 5.8, 2.8, 78, 85)):
        reading = dict(engine_rpm=rpm, lub_oil_pressure=oil, fuel_pressure=fuel,
                       coolant_pressure=coolant, lub_oil_temp=oil_temp, coolant_temp=coolant_temp)
        expected = predict(original.model, rule, reading)
        actual = predict(packaged, saved, reading)
        require(math.isclose(actual["probability_class_1"], expected["probability_class_1"],
                             rel_tol=0, abs_tol=1e-6)
                and actual["predicted_class"] == expected["predicted_class"],
                f"Prediction mismatch for example {len(examples)+1}")
        examples.append(dict(input=reading, expected_output=expected))
    print(f"Prediction parity PASS for {len(examples)} examples")
    write(stage / "prediction_example.json", dict(examples=examples, absolute_tolerance=1e-6))
    write(stage / "metadata.json", dict(info, exported_at_utc=datetime.now(timezone.utc).isoformat()))
    write(stage / "manifest.json", dict(package_version="1.0", algorithm="sha256", files=hashes(stage)))
    require(read(stage / "manifest.json")["files"] == hashes(stage), "Checksum mismatch")
    # Resolve the alias again from a fresh DB snapshot just before publication.
    fresh = connect(snapshot(temp / "final.db"))
    require(evidence(fresh, rule) == (key, info), "Champion or approval changed during export")
    print("Manifest and final champion check PASS")


def worker(db, stage):
    try:
        inspect_snapshot(db, stage)
    except Exception as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true", help="Read model metadata only")
    mode.add_argument("--export", action="store_true", help="Build a new verified model_package")
    args = parser.parse_args()
    if not (ROOT / "mlflow.db").is_file():
        parser.error("Missing mlflow.db. Save this script in the project's src folder.")
    output = ROOT / "model_package"
    if args.export and (output.exists() or output.is_symlink()):
        parser.error("model_package already exists. Move it aside before exporting again.")
    # A child process releases SQLite and artifact handles before Windows cleanup.
    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory(
            dir=ROOT if args.export else None, prefix=".champion-") as staging:
        db = snapshot(Path(temp) / "registry.db")
        stage = Path(staging) / "package" if args.export else None
        proc = multiprocessing.get_context("spawn").Process(target=worker, args=(db, stage))
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            return 1
        if args.export:
            require(not output.exists() and not output.is_symlink(), "Output appeared during export")
            stage.rename(output)
            print("Verified champion package saved to", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
