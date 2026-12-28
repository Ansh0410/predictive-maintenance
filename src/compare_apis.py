"""Run from the project root: python src/compare_apis.py --keep-open
Use only trusted local model artifacts. This script never exports or promotes models.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "model_package"
PORTS = {"registry": 8000, "package": 8001}
HOST = "127.0.0.1"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(name):
    return json.loads((PACKAGE / name).read_text(encoding="utf-8"))


def request(mode, path, payload=None):
    conn = HTTPConnection(HOST, PORTS[mode], timeout=120)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload, allow_nan=False),
                         {"Content-Type": "application/json"})
        res = conn.getresponse()
        body = res.read().decode()
        check(res.status == 200, f"{mode} {path} returned HTTP {res.status}: {body[:500]}")
        return json.loads(body)
    finally:
        conn.close()


def launch(children):
    for port in PORTS.values():
        with socket.socket() as sock:
            try:
                sock.bind((HOST, port))
            except OSError as error:
                raise RuntimeError(f"Port {port} unavailable. Stop your old Uvicorn instance or use --existing if both are running.") from error
    for mode, port in PORTS.items():
        env = dict(os.environ, MODEL_SOURCE=mode, MODEL_PACKAGE_DIR=str(PACKAGE))
        cmd = [sys.executable, "-m", "uvicorn", "src.api:app", "--host", HOST,
               "--port", str(port), "--no-access-log", "--log-level", "warning"]
        children[mode] = subprocess.Popen(cmd, cwd=ROOT, env=env)
        print(f"Starting {mode} on http://{HOST}:{port} (PID {children[mode].pid})", flush=True)
    deadline = time.monotonic() + 120
    for mode, proc in children.items():
        while True:
            check(proc.poll() is None, f"{mode} startup failed. See the server error above.")
            try:
                with socket.create_connection((HOST, PORTS[mode]), timeout=1):
                    break
            except OSError:
                check(time.monotonic() < deadline, f"Timed out waiting for {mode}")
                time.sleep(0.25)


def verify():
    meta = read("metadata.json")
    rule = read("decision_config.json")
    refs = read("prediction_example.json")
    cases = refs["examples"]
    tol = float(refs["absolute_tolerance"])
    check(len(cases) == 3 and 0 <= tol <= 1e-6, "Unexpected example count or tolerance")
    identity = {k: meta[k] for k in ("model_name", "model_version", "training_run_id",
                                     "promotion_run_id", "evaluation_run_id", "threshold")}
    for key in ("positive_class", "features", "comparison_operator"):
        identity[key] = rule[key]
    check(rule["threshold"] == meta["threshold"] and rule["positive_class"] == 1
          and rule["comparison_operator"] == ">=", "Invalid package decision rule")
    print("\n1. Checking /health and /model-info")
    for mode in PORTS:
        health = request(mode, "/health")
        info = request(mode, "/model-info")
        print(f"{mode}: {health['status']} | source={info.get('model_source')} | "
              f"v{info['model_version']} | threshold={info['threshold']}")
        check(health["status"] == "ready" and health["model_version"] == info["model_version"],
              f"{mode} readiness mismatch")
        check(info.get("model_source") == mode, f"Wrong source on port {PORTS[mode]}. Check api.py and MODEL_SOURCE.")
        for key, value in identity.items():
            check(info.get(key) == value, f"{mode}: {key} differs from export. Check whether the champion has changed.")
    print("Model identity, run IDs, features and decision rule match.")
    print(f"\n2. Sending each example to both /predict endpoints (tolerance {tol:g})")
    print("Engine    Registry    Package   Reference    Classes R/P/Ref   Result")
    failed = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, case in enumerate(cases, 1):
            jobs = [pool.submit(request, mode, "/predict", case["input"]) for mode in PORTS]
            pair = [job.result() for job in jobs]
            for result in pair:
                for key in ("model_version", "promotion_run_id", "threshold"):
                    check(result[key] == identity[key], f"Example {i}: {key} changed while testing")
            results = pair + [case["expected_output"]]
            scores = [float(r["probability_class_1"]) for r in results]
            labels = [r["predicted_class"] for r in results]
            ok = (all(0 <= p <= 1 for p in scores) and max(scores)-min(scores) <= tol
                  and len(set(labels)) == 1 and all(y == int(p >= rule["threshold"])
                                                   for p, y in zip(scores, labels)))
            print(f"{i:>6}  " + "  ".join(f"{v:9.7f}" for v in scores) +
                  "         " + "/".join(map(str, labels)) + ("        PASS" if ok else "        FAIL"))
            if not ok:
                failed.append(i)
    check(not failed, f"Prediction differences for examples {failed}")
    print("\nPASS: Both servers matched all three exported predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--keep-open", action="store_true", help="Wait for Enter after success for Swagger testing")
    group.add_argument("--existing", action="store_true", help="Only test servers already running on 8000 and 8001")
    args = parser.parse_args()
    children = {}
    try:
        check((PACKAGE / "prediction_example.json").is_file(), "Missing model_package. Complete the champion export first.")
        if not args.existing:
            check((ROOT / "mlflow.db").is_file(), "Missing project mlflow.db")
            launch(children)
        verify()
        if args.keep_open:
            print("Registry http://127.0.0.1:8000/docs\nPackage  http://127.0.0.1:8001/docs")
            input("Press Enter to stop both servers... ")
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in children.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
