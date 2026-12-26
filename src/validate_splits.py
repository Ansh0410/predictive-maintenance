"""Reconcile splits from data_split.py without modifying any source CSV."""
from math import ceil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Engine Condition"
PARTS = ("train", "validation", "test")


def ordered(frame):
    """The splitter shuffled rows. Compare the contents in a common order."""
    return frame.sort_values(list(frame.columns)).reset_index(drop=True)


def validate(data=ROOT / "data", reports=ROOT / "reports"):
    reports.mkdir(parents=True, exist_ok=True)
    marker = reports / "splits_passed.txt"
    marker.unlink(missing_ok=True)
    summary = reports / "split_validation_summary.csv"
    rows = []

    def check(name, passed, detail=""):
        rows.append({"check": name, "status": "PASS" if passed else "ERROR",
                     "detail": detail})

    # Read the source exactly as data_split.py does. Round-trip its CSV outputs.
    frames = {}
    paths = {"original": data / "engine_data.csv"}
    paths.update({name: data / "splits" / f"{name}.csv" for name in PARTS})
    for name, path in paths.items():
        try:
            precision = None if name == "original" else "round_trip"
            frames[name] = pd.read_csv(path, float_precision=precision)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            check(f"Read {name}", False, str(exc))

    if len(frames) == len(paths):
        original = frames["original"]
        columns = list(original.columns)
        check("Source has target", TARGET in columns)
        # sklearn rounds fractional test_size up at each of the two splits.
        temporary = ceil(len(original) * 0.30)
        test_size = ceil(temporary * 0.50)
        expected = {"train": len(original) - temporary,
                    "validation": temporary - test_size, "test": test_size}

        for name in PARTS:
            frame = frames[name]
            check(f"{name} columns", list(frame.columns) == columns)
            check(f"{name} size", len(frame) == expected[name],
                  f"actual {len(frame)}, expected {expected[name]}")
            if TARGET in frame and TARGET in original:
                labels = frame[TARGET]
                check(f"{name} labels", set(labels) == {0, 1})
                # Allow rounding across the two stratified allocations.
                expected_ones = len(frame) * original[TARGET].eq(1).mean()
                ones = labels.eq(1).sum()
                check(f"{name} stratification", abs(ones - expected_ones) <= 1,
                      f"class 1 rows {ones}, proportional count {expected_ones:.2f}")

        if all(list(frames[name].columns) == columns for name in PARTS):
            combined = pd.concat([frames[name] for name in PARTS], ignore_index=True)
            check("Total rows", len(combined) == len(original), str(len(combined)))
            copies = combined.duplicated().sum()
            check("No repeated full rows", copies == 0, f"{copies} extra copies")
            try:
                pd.testing.assert_frame_equal(ordered(original), ordered(combined),
                                              check_exact=True)
            except AssertionError:
                check("Original records preserved", False,
                      "Recombined values, row multiplicities or data types differ")
            else:
                check("Original records preserved", True)

    result = pd.DataFrame(rows)
    result.to_csv(summary, index=False)
    print(result.to_string(index=False))
    if (result["status"] == "ERROR").any():
        print("Split validation failed. See", summary)
        return 1
    marker.write_text("Split validation passed\n", encoding="utf-8")
    print("Split validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(validate())
