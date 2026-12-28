"""Smoke-test the package API over HTTP using only the Python standard library."""
import argparse
import json
import time
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "model_package"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise SystemExit("FAIL: " + message)


def request(port, path, data=None, status=200):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        if data is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        check(response.status == status, f"{path} returned HTTP {response.status}, expected {status}")
        return json.loads(body)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8002)
    port = parser.parse_args().port
    meta = read("metadata.json")
    rule = read("decision_config.json")
    refs = read("prediction_example.json")
    deadline = time.monotonic() + 90
    while True:
        try:
            health = request(port, "/health")
            break
        except OSError as error:
            if time.monotonic() >= deadline:
                raise SystemExit(f"API unreachable on port {port}: {error}. Run docker logs engine-api.")
            time.sleep(1)
    check(health["status"] == "ready" and health["model_version"] == meta["model_version"], "Health mismatch")
    info = request(port, "/model-info")
    check(info.get("model_source") == "package", "API must use package mode")
    for key in ("training_run_id", "evaluation_run_id", "promotion_run_id", "model_name", "model_version", "threshold"):
        check(info[key] == meta[key], f"{key} differs from local export")
    for key in ("features", "threshold", "positive_class", "comparison_operator"):
        check(info[key] == rule[key], f"Decision rule mismatch for {key}")
    print(f"PASS: {info['model_name']} v{info['model_version']} | package | threshold {info['threshold']}")
    tol = float(refs["absolute_tolerance"])
    check(0 <= tol <= 1e-6 and len(refs["examples"]) == 3, "Invalid reference file")
    for i, case in enumerate(refs["examples"], 1):
        result = request(port, "/predict", case["input"])
        for key in ("model_version", "promotion_run_id", "threshold"):
            check(result[key] == meta[key], f"Example {i}: {key} mismatch")
        expected = case["expected_output"]
        p = result["probability_class_1"]
        label = result["predicted_class"]
        check(0 <= p <= 1 and abs(p - expected["probability_class_1"]) <= tol
              and label == expected["predicted_class"] == int(p >= rule["threshold"]),
              f"Example {i}: prediction mismatch")
        print(f"PASS: Engine {i} | score {p:.7f} | class {label}")
    request(port, "/predict", {}, status=422)
    print("PASS: API rejected an empty reading with HTTP 422")


if __name__ == "__main__":
    main()
