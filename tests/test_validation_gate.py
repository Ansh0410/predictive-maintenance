"""Run with python tests/test_validation_gate.py from the project root."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_validation import SENSORS, TARGET, validate

with TemporaryDirectory() as folder:
    work = Path(folder)
    sample = work / "sample.csv"
    marker = work / "validation_passed.txt"
    report = work / "data_validation_summary.csv"
    # Synthetic readings only. The real dataset is never modified.
    df = pd.DataFrame({s: range(1, 101) for s in SENSORS})
    df[TARGET] = [0, 1] * 50
    df.to_csv(sample, index=False)
    assert validate(sample, work) == 0 and marker.exists()
    df.loc[0, "Fuel pressure"] = None
    df.to_csv(sample, index=False)
    assert validate(sample, work) == 0 and marker.exists()
    assert "WARNING" in pd.read_csv(report).status.values
    df.loc[1, TARGET] = 2
    df.loc[2, "Engine rpm"] = -50
    df.loc[0:19, "Fuel pressure"] = None
    df.to_csv(sample, index=False)
    assert validate(sample, work) == 1 and not marker.exists()
    results = pd.read_csv(report)
    assert set(results.loc[results.status == "ERROR", "check"]) == {
        "Labels outside 0 and 1", "Negative RPM", "Missing / Fuel pressure"
    }
    df.drop(columns=[TARGET]).to_csv(sample, index=False)
    assert validate(sample, work) == 1 and not marker.exists()
    print("All four validation tests passed.")
