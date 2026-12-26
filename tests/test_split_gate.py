"""Run from the project root after dvc repro. Only changes temporary copies."""
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from validate_splits import validate


def test_split_gate():
    with TemporaryDirectory() as folder:
        data = Path(folder)
        reports = data / "reports"
        shutil.copyfile(ROOT / "data/engine_data.csv", data / "engine_data.csv")
        splits = data / "splits"
        shutil.copytree(ROOT / "data/splits", splits)
        marker = reports / "splits_passed.txt"
        assert validate(data, reports) == 0 and marker.exists()

        # Replace a test record with a train record of the same class.
        train = pd.read_csv(splits / "train.csv", float_precision="round_trip")
        test = pd.read_csv(splits / "test.csv", float_precision="round_trip")
        label = test.at[0, "Engine Condition"]
        test.iloc[0] = train.loc[train["Engine Condition"] == label].iloc[0]
        test.to_csv(splits / "test.csv", index=False)
        assert validate(data, reports) == 1 and not marker.exists()
        result = pd.read_csv(reports / "split_validation_summary.csv").set_index("check")
        assert result.at["Total rows", "status"] == "PASS"
        assert result.at["No repeated full rows", "status"] == "ERROR"
        assert result.at["Original records preserved", "status"] == "ERROR"
        print("Both split validation tests passed.")


if __name__ == "__main__":
    test_split_gate()
