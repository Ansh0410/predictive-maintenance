"""Validate engine data without changing the original CSV."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "engine_data.csv"
REPORTS = ROOT / "reports"
TARGET = "Engine Condition"
SENSORS = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure",
    "Coolant pressure", "lub oil temp", "Coolant temp",
]
COLUMNS = SENSORS + [TARGET]

# Proposed project policy. Missing percentages are measured per sensor.
STOP_MISSING_PCT = 20
HIGH_MISSING_PCT = 5
MINORITY_WARNING_PCT = 10


def inspect_data(path):
    """Collect findings, including passes, so the report shows what was checked."""
    results = []

    def record(check, count, detail="", severity="ERROR"):
        status = severity if count else "PASS"
        results.append({
            "check": check, "status": status,
            "count": int(count), "detail": detail,
        })

    # 1. Only continue if the file can be read and the schema is usable.
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        record("Read CSV", 1, str(exc))
        return results

    record("Nonempty dataset", df.empty, f"{len(df):,} rows")
    missing = sorted(set(COLUMNS) - set(df.columns))
    extra = sorted(set(df.columns) - set(COLUMNS))
    record("Missing columns", len(missing), ", ".join(missing))
    record("Unexpected columns", len(extra), ", ".join(extra))
    if df.empty or missing:
        return results

    # 2. Separate malformed values from genuinely missing readings.
    raw = df[COLUMNS]
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    invalid = raw.notna() & numeric.isna()
    for column in COLUMNS:
        record(f"Non-numeric / {column}", invalid[column].sum())

    for sensor in SENSORS:
        values = numeric[sensor]
        record(f"Infinite / {sensor}", np.isinf(values).sum())
        count = raw[sensor].isna().sum()
        percent = 100 * count / len(df)
        severity = "ERROR" if percent >= STOP_MISSING_PCT else "WARNING"
        detail = f"{percent:.2f}% missing"
        if percent >= HIGH_MISSING_PCT:
            detail += " (high)"
        record(f"Missing / {sensor}", count, detail, severity)

        # Outliers are observations to investigate. Never delete rows here.
        finite = values[np.isfinite(values)]
        if not finite.empty:
            q1, q3 = finite.quantile([0.25, 0.75])
            iqr = q3 - q1
            outside = ~finite.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            record(f"IQR outliers / {sensor}", outside.sum(),
                   f"Observed range {finite.min():.6g} to {finite.max():.6g}", "WARNING")

    # Assumption for this dataset: RPM is a non-negative speed.
    record("Negative RPM", (numeric["Engine rpm"] < 0).sum())

    # 3. Labels must be present and binary. Report bad text separately above.
    labels = numeric[TARGET]
    record("Missing labels", raw[TARGET].isna().sum())
    valid = labels.isin([0, 1])
    record("Labels outside 0 and 1", (labels.notna() & ~valid).sum())
    counts = labels[valid].value_counts().reindex([0, 1], fill_value=0)
    record("Absent classes", (counts == 0).sum(),
           f"0 = {counts[0]}, 1 = {counts[1]}")
    if counts.min() > 0:
        pct = 100 * counts.min() / counts.sum()
        record("Class imbalance", pct < MINORITY_WARNING_PCT,
               f"Minority share {pct:.2f}%", "WARNING")

    # 4. Avoid counting malformed strings as matching missing values.
    clean = numeric.loc[~invalid.any(axis=1)]
    record("Duplicate rows", clean.duplicated().sum(), "Copies after first occurrence")
    groups = clean.groupby(SENSORS, dropna=False)[TARGET].nunique()
    record("Conflicting labels", (groups > 1).sum(),
           "Sensor combinations with multiple labels", "WARNING")
    return results


def validate(path=DATA, reports=REPORTS):
    """Write the report before returning a failure to DVC."""
    reports.mkdir(parents=True, exist_ok=True)
    marker = reports / "validation_passed.txt"
    marker.unlink(missing_ok=True)
    summary = reports / "data_validation_summary.csv"
    findings = pd.DataFrame(inspect_data(path))
    findings.to_csv(summary, index=False)
    issues = findings[findings["status"] != "PASS"]
    if not issues.empty:
        print(issues.to_string(index=False))
    print("Report:", summary)
    errors = (findings["status"] == "ERROR").sum()
    warnings = (findings["status"] == "WARNING").sum()
    print(f"{errors} failed checks, {warnings} warnings")
    if errors:
        return 1
    marker.write_text("Validation passed\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(validate())
