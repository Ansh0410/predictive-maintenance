"""Check the deployed Space against champion v1, then start local Streamlit."""
import getpass
import os
from pathlib import Path
import subprocess
import sys
from space_client import SPACE, call

KEYS = "engine_rpm lub_oil_pressure fuel_pressure coolant_pressure lub_oil_temp coolant_temp".split()
SAMPLES = [(1200,3.2,6.5,2.1,85,92,.5588821,1),
           (1800,2.1,8.4,1.5,105,110,.3501491,0),
           (900,4.2,5.8,2.8,78,85,.4532878,0)]
THRESHOLD = .45958396792411804
PROMOTION = "9441c6aaac7e4a08b1744a3d33b19d35"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    print("Checking", SPACE + "/health", flush=True)
    try:
        health = call(SPACE, "/health")
    except PermissionError:
        print("Check that your Space is running. For private access use a Space-only read token.")
        token = getpass.getpass("Paste token here (hidden), or press Enter to stop: ").strip()
        require(token.startswith("hf_") and token.isascii() and not any(c.isspace() for c in token),
                "No valid token supplied.")
        os.environ["ENGINE_SPACE_TOKEN"] = token
        health = call(SPACE, "/health")
    require(health.get("status") == "ready" and health.get("model_version") == "1",
            "Expected ready champion v1. Check /health.")
    print("PASS /health")
    info = call(SPACE, "/model-info")
    require(info.get("model_name") == "EngineConditionClassifier" and info.get("model_source") == "package"
            and info.get("model_version") == "1" and info.get("promotion_run_id") == PROMOTION
            and info.get("threshold") == THRESHOLD and info.get("positive_class") == 1
            and info.get("comparison_operator") == ">=", "Model or threshold differs from approved v1.")
    print("PASS /model-info | packaged champion v1")
    for i,row in enumerate(SAMPLES,1):
        data = call(SPACE,"/predict",dict(zip(KEYS,row[:6])))
        score = data.get("probability_class_1")
        require(data.get("model_version") == "1" and data.get("promotion_run_id") == PROMOTION
                and data.get("threshold") == THRESHOLD and type(score) in (int,float)
                and abs(score-row[6]) <= 1e-6 and data.get("predicted_class") == row[7],
                f"Engine {i} differs from the v1 reference.")
        print(f"PASS Engine {i} | {score:.7f} | class {row[7]}")


if __name__ == "__main__":
    os.environ["ENGINE_API_URL"] = SPACE
    try:
        verify()
    except (ValueError, PermissionError) as error:
        sys.exit(f"STOP: {error}")
    if "--check-only" not in sys.argv:
        subprocess.run([sys.executable,"-m","streamlit","run",str(Path(__file__).with_name("app.py")),
                        "--server.address","127.0.0.1","--server.port","8501",
                        "--browser.gatherUsageStats","false"],check=True)
