"""Evaluate a trusted local MLflow candidate. Run from the project root:
    python src/evaluate_registered_model.py
    python src/evaluate_registered_model.py --check-only
    python src/evaluate_registered_model.py --preview

Requires this project's training-run tags and decision_config.json. Only the
test split is scored. Approval, deployment, aliases and training runs are untouched.
"""
import argparse
from collections import Counter
import os
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.artifacts import load_dict
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "Predictive Maintenance - Test Evaluation"
TARGET = "Engine Condition"
OUTPUT = ROOT / "reports" / "test_evaluation"
BASELINE_KEYS = {
    "auc": "validation_auc",
    "fault_recall": "matched_fault_recall",
    "healthy_recall": "matched_healthy_recall",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


# All enabled rules must pass at full precision. A GO is a recommendation only.
RULES = {
    "min_fault_recall": ("fault_recall", ">="),
    "min_healthy_recall": ("healthy_recall", ">="),
    "min_fault_precision": ("fault_precision", ">="),
    "min_auc": ("auc", ">="),
    "max_auc_gap": ("absolute_auc_gap", "<="),
}


def load_policy(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    policy = config.get("acceptance") if isinstance(config, dict) else None
    require(isinstance(policy, dict) and "min_fault_recall" in policy,
            "Set acceptance.min_fault_recall in params.yaml as a fraction between 0 and 1")
    for key, value in policy.items():
        require(key in RULES, f"Unknown acceptance rule: {key}")
        require(type(value) in (int, float) and 0 <= value <= 1,
                f"acceptance.{key} must be a number between 0 and 1")
    return dict(sorted(policy.items()))


def assess(policy, optimized, baseline):
    values = dict(optimized, absolute_auc_gap=abs(optimized["auc"] - baseline["auc"]))
    checks = {}
    for key, limit in policy.items():
        metric, operator = RULES[key]
        actual = float(values[metric])
        require(0 <= actual <= 1, f"Invalid metric: {metric}")
        passed = actual >= limit if operator == ">=" else actual <= limit
        checks[key] = dict(metric=metric, actual=actual, operator=operator, limit=limit,
                           status="passed" if passed else "failed")
    failed = [k for k, v in checks.items() if v["status"] == "failed"]
    return dict(recommendation="NO-GO" if failed else "GO", failed_rules=failed, checks=checks)


def show_assessment(decision):
    print("\nAcceptance at the saved threshold")
    for key, row in decision["checks"].items():
        print(f"{key}: {row['actual']:.4%} {row['operator']} {row['limit']:.4%} "
              f"-> {row['status']}")
    print("Recommendation:", decision["recommendation"], "(manual approval required)")


def candidate(client, name, alias):
    # Pin the version once, even if the alias changes while scoring.
    mv = client.get_model_version_by_alias(name, alias)
    require(mv.status == "READY" and mv.run_id, "Candidate is not ready or lacks a source run")
    source = client.get_run(mv.run_id)
    require(source.info.status == "FINISHED", "Source training run is not finished")
    rule = load_dict(f"runs:/{mv.run_id}/decision_config.json")
    require(rule["model_uri"] == mv.source, "Decision configuration belongs to another model")
    require(rule["comparison_operator"] == ">=" and rule["positive_class"] == 1,
            "This project expects class 1 and a >= threshold")
    threshold = float(rule["threshold"])
    target = float(source.data.params["target_recall"])
    require(0 <= threshold <= 1 and 0 <= target <= 1, "Invalid threshold or recall target")
    metrics = source.data.metrics
    require(np.isclose(threshold, metrics["matched_threshold"], atol=1e-8, rtol=0),
            "Threshold differs from the source run")
    baseline = {k: float(metrics[v]) for k, v in BASELINE_KEYS.items()}
    require(all(0 <= v <= 1 for v in baseline.values()), "Invalid validation metrics")
    return mv, source, rule, target, baseline


def records(frame):
    # Treat missing sensor values consistently in overlap and multiset checks.
    values = frame.astype(object)
    return Counter(values.where(values.notna(), None).itertuples(index=False, name=None))


def checked_data(features, training_tags):
    require(features and TARGET not in features and len(set(features)) == len(features),
            "Invalid feature list")
    paths = {s: ROOT / "data" / "splits" / f"{s}.csv" for s in ("train", "validation", "test")}
    paths["raw"] = ROOT / "data" / "engine_data.csv"
    frames, hashes = {}, {}
    for split, path in paths.items():
        content = path.read_bytes()
        key = f"{split}_data_sha256"
        hashes[key] = digest(content)
        if split != "test" or key in training_tags:
            require(training_tags.get(key) == hashes[key], f"Training fingerprint mismatch: {path}")
        df = pd.read_csv(BytesIO(content))
        require(set(df.columns) == set(features + [TARGET]), f"Unexpected schema: {path}")
        require(set(df[TARGET].unique()) == {0, 1}, f"Missing or invalid classes: {path}")
        df = df[features + [TARGET]].astype(float)
        require(not np.isinf(df.to_numpy()).any(), f"Infinite values: {path}")
        frames[split] = df

    test = frames["test"]
    require(not test.duplicated().any(), "Duplicate test records")
    test_inputs = set(records(test[features]))
    for split in ("train", "validation"):
        overlap = test_inputs.intersection(records(frames[split][features]))
        require(not overlap, f"{len(overlap)} sensor inputs shared by {split} and test")
    combined = Counter()
    for split in ("train", "validation", "test"):
        combined.update(records(frames[split]))
    require(combined == records(frames["raw"]), "Split records do not reproduce the raw dataset")
    print(f"Data checks passed for {len(test)} test rows")
    return test[features], test[TARGET].astype(int), hashes


def scores(y, predicted, auc):
    # Legacy metric names use 'fault' for class 1 and 'healthy' for class 0.
    tn, fp, fn, tp = map(int, confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(auc=auc, accuracy=(tp + tn) / len(y),
                balanced_accuracy=(recall + specificity) / 2,
                fault_recall=recall, healthy_recall=specificity,
                fault_precision=tp / (tp + fp) if tp + fp else 0.0,
                fault_f1=2 * tp / (2 * tp + fp + fn),
                true_negatives=tn, false_positives=fp, false_negatives=fn, true_positives=tp)


def evaluate(uri, x, y, rule):
    model = mlflow.sklearn.load_model(uri)
    require(set(model.classes_) == {0, 1}, "Unexpected fitted classes")
    if hasattr(model, "feature_names_in_"):
        require(list(model.feature_names_in_) == rule["features"], "Fitted feature order differs")
    column = list(model.classes_).index(rule["positive_class"])
    prob = model.predict_proba(x)[:, column]
    require(np.all((prob >= 0) & (prob <= 1)), "Invalid probability")
    auc = float(roc_auc_score(y, prob))
    fixed = (prob >= float(rule["threshold"])).astype(int)
    return {"default": scores(y, model.predict(x), auc), "optimized": scores(y, fixed, auc)}


def reports(folder, results, baseline):
    comparison = pd.DataFrame({k.title() + " Threshold": v for k, v in results.items()})
    gen = pd.DataFrame({"Validation": baseline,
                        "Test": {k: results["optimized"][k] for k in baseline}})
    gen["Difference"] = gen["Test"] - gen["Validation"]
    comparison.to_csv(folder / "test_metrics.csv")
    gen.to_csv(folder / "generalization.csv")
    print(comparison.round(4).to_string())
    print(gen.round(4).to_string())
    metrics = {}
    for strategy, m in results.items():
        matrix = [[m["true_negatives"], m["false_positives"]],
                  [m["false_negatives"], m["true_positives"]]]
        pd.DataFrame(matrix, index=["actual_0", "actual_1"],
                     columns=["predicted_0", "predicted_1"]).to_csv(folder / f"confusion_{strategy}.csv")
        metrics.update({f"test_{strategy}_{k}": v for k, v in m.items()})
    for k, value in baseline.items():
        metrics["validation_" + k] = value
        metrics["test_minus_validation_" + k] = gen.at[k, "Difference"]
    return metrics


def log_evaluation(client, folder, params, metrics, tags):
    # Reuse a verified result on an identical rerun, including after a tag-write interruption.
    files = {f.name: digest(f.read_bytes()) for f in folder.iterdir()}
    key = digest(json.dumps([params, tags, files], sort_keys=True).encode())
    tags["evaluation_key"] = key
    exp = mlflow.set_experiment(EXPERIMENT)
    found = client.search_runs([exp.experiment_id], filter_string=(
        f"tags.evaluation_key = '{key}' AND attributes.status = 'FINISHED'"))
    if found:
        rid = found[0].info.run_id
        print("Reusing matching evaluation")
    else:
        label = f"{params['model_name']} v{params['model_version']} - holdout"
        with mlflow.start_run(run_name=label, tags=tags) as evaluation:
            rid = evaluation.info.run_id
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(str(folder), artifact_path="reports")
    print("Evaluation run:", rid)
    saved = client.get_run(rid)
    require(saved.info.status == "FINISHED", "Evaluation did not finish")
    require(all(saved.data.tags.get(k) == v for k, v in tags.items()), "Evaluation tag mismatch")
    require(all(saved.data.params[k] == str(v) for k, v in params.items()), "Parameter mismatch")
    require(all(np.isclose(saved.data.metrics[k], v, rtol=1e-12, atol=1e-12)
                for k, v in metrics.items()), "Metric mismatch")
    remote = Path(client.download_artifacts(rid, "reports"))
    require(all(digest((remote / k).read_bytes()) == h for k, h in files.items()),
            "Archived reports differ from local reports")
    return rid


def update_registry(client, mv, alias, rid, optimized, policy_tags):
    current = client.get_model_version_by_alias(mv.name, alias)
    require((current.version, current.run_id, current.source) == (mv.version, mv.run_id, mv.source),
            "Alias changed. Evaluation saved, registry update skipped.")
    updates = dict(test_auc=str(optimized["auc"]), test_fault_recall=str(optimized["fault_recall"]),
                   **policy_tags, evaluation_run_id=rid, evaluation_status="completed")
    for key, value in updates.items():
        if current.tags.get(key) != value:
            client.set_model_version_tag(mv.name, mv.version, key, value)
    saved = client.get_model_version(mv.name, mv.version)
    require(all(saved.tags.get(k) == v for k, v in updates.items()), "Registry tag verification failed")
    print("Verified evaluation tags:", updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="EngineConditionClassifier")
    parser.add_argument("--alias", default="candidate")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preview", action="store_true", help="Score without logging or changing reports or tags")
    modes.add_argument("--check-only", action="store_true", help="Verify inputs without scoring or logging")
    modes.add_argument("--snapshot-only", action="store_true", help="Save the current candidate identity for DVC")
    modes.add_argument("--from-snapshot", action="store_true", help="Require the DVC candidate snapshot to match")
    args = parser.parse_args()
    db = ROOT / "mlflow.db"
    require(db.is_file(), f"Missing {db}. Place this script inside the project's src folder.")
    require(not mlflow.active_run() and not os.getenv("MLFLOW_RUN_ID"),
            "Use a fresh process without MLFLOW_RUN_ID to keep evaluation separate")
    uri = f"sqlite:///{db.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    mv, source, rule, target, baseline = candidate(client, args.model_name, args.alias)
    # Exclude timestamps and mutable evaluation tags so an unchanged candidate
    # produces identical bytes and DVC can skip scoring.
    snapshot = ROOT / "reports" / "registry_candidate.json"
    identity = dict(name=mv.name, version=str(mv.version), alias=args.alias,
                    source_run_id=mv.run_id, model_source=mv.source, decision=rule,
                    validation=baseline, training_recall_target=target,
                    hashes={k: v for k, v in source.data.tags.items() if k.endswith("_data_sha256")})
    if args.snapshot_only:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps(identity, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Resolved {mv.name}@{args.alias} to v{mv.version} ({mv.run_id})")
        return
    if args.from_snapshot:
        require(json.loads(snapshot.read_text(encoding="utf-8")) == identity,
                "Candidate changed since DVC resolved it. Repeat dvc repro evaluate.")
    policy = load_policy(ROOT / "params.yaml")
    print("Active acceptance rules:", policy)
    model_uri = f"models:/{mv.name}/{mv.version}"
    print(f"@{args.alias} -> {model_uri} | training run {mv.run_id}")
    print("Threshold:", rule["threshold"], "| training recall target:", target)
    x, y, hashes = checked_data(rule["features"], source.data.tags)
    if args.check_only:
        print("Preflight passed. No scoring, evaluation run or registry update.")
        return

    results = evaluate(model_uri, x, y, rule)
    optimized = results["optimized"]
    decision = assess(policy, optimized, baseline)
    show_assessment(decision)
    if args.preview:
        print("Preview only. No evaluation run, report writes or registry updates.")
        return
    policy_tags = dict(
        acceptance_min_fault_recall=str(policy["min_fault_recall"]),
        recall_target_status=decision["checks"]["min_fault_recall"]["status"],
        training_recall_target=str(target),
        recommendation=decision["recommendation"],
        failed_rules=",".join(decision["failed_rules"]) or "none",
    )
    params = dict(model_name=mv.name, model_version=mv.version, model_uri=model_uri,
                  alias_at_evaluation=args.alias, source_run_id=mv.run_id, source_model=mv.source,
                  threshold=rule["threshold"], positive_class=rule["positive_class"],
                  comparison_operator=rule["comparison_operator"], training_target_recall=target, test_rows=len(y))
    params.update({f"acceptance.{k}": v for k, v in policy.items()})
    tags = dict(source_run_id=mv.run_id, registry_model=mv.name, registry_version=str(mv.version),
                **policy_tags, evaluator_sha256=digest(Path(__file__).read_bytes()), **hashes)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        metrics = reports(folder, results, baseline)
        metrics["acceptance_passed"] = int(decision["recommendation"] == "GO")
        metrics["absolute_auc_gap"] = abs(optimized["auc"] - baseline["auc"])
        metadata = dict(parameters=params, lineage=tags.copy(), decision_config=rule, acceptance=decision)
        (folder / "acceptance.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
        (folder / "evaluation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        rid = log_evaluation(client, folder, params, metrics, tags)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for f in folder.iterdir():
            (OUTPUT / f.name).write_bytes(f.read_bytes())
        print("Local reports:", OUTPUT)
    update_registry(client, mv, args.alias, rid, optimized, policy_tags)


if __name__ == "__main__":
    main()
