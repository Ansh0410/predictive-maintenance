"""Local MLflow registry promotion. Run one writer at a time.
--preview checks eligibility. --approve requires interactive sign-off.
--status shows aliases and approval metadata. No model is deployed.
"""
from datetime import datetime, timezone
import getpass
import json
import tempfile
import argparse
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.artifacts import load_dict

import evaluate_registered_model as evaluator

ROOT = Path(__file__).resolve().parents[1]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def inspect_candidate(client, name):
    # Reuse the evaluator's model/threshold checks and policy comparison logic.
    mv, source, rule, training_target, baseline = evaluator.candidate(client, name, "candidate")
    rid = mv.tags.get("evaluation_run_id")
    print(f"Candidate: {name} v{mv.version} | source run: {mv.run_id}")
    check(source.info.lifecycle_stage == "active", "Training run was deleted")
    check(mv.tags.get("evaluation_status") == "completed" and rid, "No completed evaluation linked")
    run = client.get_run(rid)
    exp = client.get_experiment(run.info.experiment_id)
    print("Evaluation run:", rid)
    check(exp.name == evaluator.EXPERIMENT and exp.lifecycle_stage == "active",
          "Unexpected or inactive evaluation experiment")
    check(run.info.status == "FINISHED" and run.info.lifecycle_stage == "active",
          "Evaluation is incomplete or deleted")

    params, tags, metrics = run.data.params, run.data.tags, run.data.metrics
    expected = dict(model_name=name, model_version=str(mv.version),
                    model_uri=f"models:/{name}/{mv.version}", alias_at_evaluation="candidate",
                    source_run_id=mv.run_id, source_model=mv.source,
                    training_target_recall=str(training_target), threshold=str(rule["threshold"]),
                    positive_class=str(rule["positive_class"]), comparison_operator=rule["comparison_operator"])
    for key, value in expected.items():
        check(params.get(key) == value, f"Evaluation identity mismatch: {key}")
    report = load_dict(f"runs:/{rid}/reports/evaluation.json")
    archived = load_dict(f"runs:/{rid}/reports/acceptance.json")
    check(report["decision_config"] == rule, "Saved decision rule differs from source")
    check({k: str(v) for k, v in report["parameters"].items()} == params,
          "Archived parameters differ from logged parameters")
    check(all(tags.get(k) == v for k, v in report["lineage"].items()),
          "Archived lineage differs from evaluation tags")

    policy = evaluator.load_policy(ROOT / "params.yaml")
    recorded = {k.removeprefix("acceptance."): float(v) for k, v in params.items()
                if k.startswith("acceptance.")}
    check(policy == recorded, "Acceptance policy changed. Re-evaluate the candidate.")
    paths = {s: ROOT / "data" / "splits" / f"{s}.csv" for s in ("train", "validation", "test")}
    paths["raw"] = ROOT / "data" / "engine_data.csv"
    for split, path in paths.items():
        key = f"{split}_data_sha256"
        actual = evaluator.digest(path.read_bytes())
        check(tags.get(key) == actual, f"Dataset changed: {path.name}")
        if split != "test" or key in source.data.tags:
            check(source.data.tags.get(key) == actual, f"Training data mismatch: {path.name}")
    code = Path(evaluator.__file__).read_bytes()
    check(tags.get("evaluator_sha256") == evaluator.digest(code),
          "Evaluator changed since scoring. Verify the file and re-evaluate.")
    print("Verified candidate, decision rule, evaluation, policy and dataset fingerprints.")

    prefix = "test_optimized_"
    scores = {k[len(prefix):]: v for k, v in metrics.items() if k.startswith(prefix)}
    decision = evaluator.assess(policy, scores, baseline)
    evaluator.show_assessment(decision)
    check(decision == archived == report["acceptance"], "Archived decision differs from recomputed result")
    go = decision["recommendation"] == "GO"
    check(metrics["acceptance_passed"] == int(go), "Logged acceptance flag disagrees")
    for key, value in {"recommendation": decision["recommendation"],
                       "recall_target_status": decision["checks"]["min_fault_recall"]["status"],
                       "failed_rules": ",".join(decision["failed_rules"]) or "none"}.items():
        check(tags.get(key) == mv.tags.get(key) == value, f"Inconsistent {key}")
    for key, value in {"test_auc": scores["auc"], "test_fault_recall": scores["fault_recall"],
                       "acceptance_min_fault_recall": policy["min_fault_recall"]}.items():
        check(float(mv.tags[key]) == value, f"Registry metric mismatch: {key}")

    now = client.get_model_version_by_alias(name, "candidate")
    aliases = client.get_registered_model(name).aliases
    check((now.version, now.source, now.run_id, now.tags) == (mv.version, mv.source, mv.run_id, mv.tags)
          and str(aliases.get("candidate")) == str(mv.version), "Candidate changed during preview")
    champion = aliases.get("champion")
    approval = mv.tags.get("approval_status", "unset")
    print("Current champion:", champion or "none", "| approval:", approval)
    print(f"Class 0 false-positive rate: {1-scores['healthy_recall']:.2%}")
    reasons = []
    if not go:
        reasons.append("Failed rules: " + ", ".join(decision["failed_rules"]))
    if str(champion) == str(mv.version):
        reasons.append("Candidate is already champion")
    if approval not in {"pending", "approved", "unset"}:
        reasons.append(f"Review approval status '{approval}' before continuing")
    if reasons:
        print("BLOCKED - " + " | ".join(reasons))
        return None
    return dict(model=name, version=str(mv.version), source=mv.source,
                training_run=mv.run_id, evaluation_run=rid, approval_before=approval,
                policy=policy, decision=decision, threshold=rule["threshold"],
                false_positive_rate=1-scores["healthy_recall"],
                aliases_before={k: str(v) for k, v in aliases.items()})


AUDIT = "Predictive Maintenance - Model Promotions"


def aliases(client, name):
    return {k: str(v) for k, v in client.get_registered_model(name).aliases.items()}


def status(client, name):
    current = aliases(client, name)
    print("Aliases:", current)
    if "champion" in current:
        mv = client.get_model_version(name, current["champion"])
        print("Champion:", f"models:/{name}@champion", "-> version", mv.version)
        for key in ("approval_status", "approved_by", "approved_at_utc", "approved_evaluation_run_id",
                    "promotion_run_id", "deployment_status"):
            print(key, mv.tags.get(key, "unset"))


def archive(client, rid, filename, record):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / filename
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        client.log_artifact(rid, str(path))
    check(load_dict(f"runs:/{rid}/{filename}") == record, "Audit readback failed")


def commit_approval(client, review, approver, reason):
    name, version = review["model"], review["version"]
    before = review["aliases_before"]
    old = before.get("champion")
    exp = client.get_experiment_by_name(AUDIT)
    eid = exp.experiment_id if exp else client.create_experiment(AUDIT)
    when = datetime.now(timezone.utc).isoformat()
    audit = client.create_run(eid, run_name=f"{name} v{version} promotion",
                              tags={"model_name": name, "model_version": version,
                                    "evaluation_run_id": review["evaluation_run"],
                                    "previous_champion": old or "none", "approved_by": approver,
                                    "promotion_status": "requested"})
    rid = audit.info.run_id
    print("Promotion audit run:", rid)
    updates = {"approved_by": approver, "approved_at_utc": when,
               "approved_evaluation_run_id": review["evaluation_run"],
               "promotion_run_id": rid, "approval_status": "approved"}
    original = client.get_model_version(name, version).tags.copy()
    expected = {**before, "champion": version}
    if old:
        expected["previous"] = old
    changes = []
    try:
        archive(client, rid, "approval.json", dict(review=review, approver=approver,
                local_user=getpass.getuser(), justification=reason, approved_at_utc=when,
                aliases_requested=expected, run_id=rid))
        check(aliases(client, name) == before, "Registry aliases changed during approval")
        check(original.get("evaluation_run_id") == review["evaluation_run"] and
              original.get("approval_status", "unset") == review["approval_before"],
              "Approval or evaluation changed")
        # Apply champion last. Each MLflow mutation is a separate operation.
        for key, value in updates.items():
            changes.append(("tag", key, value, original.get(key)))
            client.set_model_version_tag(name, version, key, value)
        for key in ("previous", "champion"):
            if expected.get(key) != before.get(key):
                live = aliases(client, name)
                check(live.get("candidate") == version and live.get("champion") == old
                      and live.get(key) == before.get(key), "Registry changed during promotion")
                changes.append(("alias", key, expected[key], before.get(key)))
                client.set_registered_model_alias(name, key, expected[key])
        final = client.get_model_version_by_alias(name, "champion")
        check(str(final.version) == version and aliases(client, name) == expected
              and all(final.tags.get(k) == v for k, v in updates.items()),
              "Registry readback failed")
        archive(client, rid, "result.json", dict(aliases=expected, verified_tags=updates))
        client.set_tag(rid, "promotion_status", "verified")
        client.set_terminated(rid, status="FINISHED")
    except (Exception, KeyboardInterrupt):
        # Best effort only. Never overwrite a different writer's new value.
        for kind, key, value, prior in reversed(changes):
            try:
                if kind == "alias" and aliases(client, name).get(key) == value:
                    if prior is None:
                        client.delete_registered_model_alias(name, key)
                    else:
                        client.set_registered_model_alias(name, key, prior)
                elif kind == "tag" and client.get_model_version(name, version).tags.get(key) == value:
                    if prior is None:
                        client.delete_model_version_tag(name, version, key)
                    else:
                        client.set_model_version_tag(name, version, key, prior)
            except Exception as error:
                print("Could not restore", key, error, file=sys.stderr)
        print("Promotion interrupted. Verify --status and audit run", rid, file=sys.stderr)
        client.set_tag(rid, "promotion_status", "failed_check_registry")
        client.set_terminated(rid, status="FAILED")
        raise
    print("Verified champion assignment. Deployment status unchanged.")
    status(client, name)


def approve(client, review):
    print("This changes the registry. Consumers using @champion may load this version.")
    print("Prior aliases:", review["aliases_before"])
    approver = input("Approver name: ").strip()
    reason = input("Reason for approval and scope: ").strip()
    check(0 < len(approver) <= 150 and reason, "Provide an approver and justification")
    phrase = f"PROMOTE {review['model']} v{review['version']}"
    if input(f"Type {phrase} to confirm: ").strip() != phrase:
        print("Cancelled. No changes.")
        return 1
    print("Rechecking evidence after confirmation...")
    check(inspect_candidate(client, review["model"]) == review,
          "Candidate, evaluation, policy or registry changed. Preview again.")
    commit_approval(client, review, approver, reason)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for option in ("preview", "approve", "status"):
        modes.add_argument("--" + option, action="store_true")
    parser.add_argument("--model-name", default="EngineConditionClassifier")
    args = parser.parse_args()
    db = ROOT / "mlflow.db"
    check(db.is_file(), f"Missing database: {db}")
    uri = f"sqlite:///{db.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    if args.status:
        status(client, args.model_name)
        return 0
    review = inspect_candidate(client, args.model_name)
    if review is None:
        return 1
    if args.preview:
        print("ELIGIBLE FOR MANUAL REVIEW ONLY. No changes.")
        return 0
    return approve(client, review)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as exc:
        print("Stopped:", exc, file=sys.stderr)
        sys.exit(2)
