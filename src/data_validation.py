import pandas as pd
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "engine_data.csv"
print(ROOT)
print(DATA_FILE)
print(DATA_FILE.exists())
# Load the dataset
df = pd.read_csv(DATA_FILE)
print("\nDataset loaded successfully")
print(df.head())
# --------------------------------------------------
# 1. Dataset Dimensions
# --------------------------------------------------

print("\nDataset Dimensions")

print("Shape:", df.shape)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# --------------------------------------------------
# 2. Schema Validation
# --------------------------------------------------

expected_columns = {
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition"
}
actual_columns = set(df.columns)

print("\nExpected Columns:")
print(expected_columns)

print("\nActual Columns:")
print(actual_columns)   
missing_columns = expected_columns - actual_columns

unexpected_columns = actual_columns - expected_columns

print("\nMissing Columns:", missing_columns)
print("Unexpected Columns:", unexpected_columns)

if missing_columns or unexpected_columns:

    raise ValueError(
        f"Schema validation failed.\n"
        f"Missing columns: {missing_columns}\n"
        f"Unexpected columns: {unexpected_columns}"
    )

else:
    print("\nSchema validation passed")
    # --------------------------------------------------
# 3. Data Type Validation
# --------------------------------------------------

print("\nData Types of Columns:")

print(df.dtypes)

non_numeric_columns = df.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nNon-numeric columns:", non_numeric_columns)

if non_numeric_columns:
    raise ValueError(
        f"Non-numeric columns detected: {non_numeric_columns}"
    )

else:
    print("Data type validation passed")
    # --------------------------------------------------
# 4. Missing Value Validation
# --------------------------------------------------

print("\nMissing Value Matrix:")

print(df.isna().head())
missing_values = df.isna().sum()

print("\nMissing Values by Column:")

print(missing_values)
missing_percentage = df.isna().mean() * 100

print("\nMissing Value Percentage:")

print(missing_percentage.round(2))
total_missing = df.isna().sum().sum()

rows_with_missing = df.isna().any(axis=1).sum()

print("\nTotal Missing Values:", total_missing)

print("Rows with Missing Values:", rows_with_missing)
if total_missing > 0:

    print("WARNING: Missing values detected")

else:

    print("Missing value validation passed")


# --------------------------------------------------
# 5. Duplicate Record Validation
# --------------------------------------------------

print("\nDuplicate Record Detection:")

print(df.duplicated().head())
duplicate_count = df.duplicated().sum()

duplicate_percentage = df.duplicated().mean() * 100

print("\nDuplicate Records:", duplicate_count)

print(
    "Duplicate Percentage:",
    round(duplicate_percentage, 2)
)
duplicate_records = df[df.duplicated(keep=False)]

print("\nAll Duplicate Observations:")

print(duplicate_records.head())
if duplicate_count > 0:

    print("WARNING: Duplicate records detected")

else:

    print("Duplicate validation passed")

    # --------------------------------------------------
# 6. Duplicate Feature Validation
# --------------------------------------------------

features = df.drop(columns=["Engine Condition"])

duplicate_features = features.duplicated().sum()

print("\nDuplicate Feature Records:", duplicate_features)
feature_columns = features.columns.tolist()

label_counts = (
    df.groupby(feature_columns, dropna=False)
    ["Engine Condition"]
    .nunique()
)

conflicting_labels = (label_counts > 1).sum()

print("Conflicting Feature Groups:", conflicting_labels)
# --------------------------------------------------
# 7. Target Variable Validation
# --------------------------------------------------

target_column = "Engine Condition"

target = df[target_column]

print("\nTarget Variable:")
print(target.head())

unique_values = target.unique()

print("\nUnique Target Values:")
print(unique_values)

print("\nNumber of Unique Classes:")
print(target.nunique())
missing_target = target.isna().sum()

print("\nMissing Target Values:", missing_target)

if missing_target > 0:

    raise ValueError(
        f"Target contains {missing_target} missing values"
    )

else:

    print("Missing target validation passed")

    expected_target_values = {0, 1}

actual_target_values = set(target.unique())

print("\nExpected Target Values:", expected_target_values)

print("Actual Target Values:", actual_target_values)

if actual_target_values != expected_target_values:

    raise ValueError(
        f"Invalid target values detected: {actual_target_values}"
    )

else:

    print("Target class validation passed")
    class_counts = target.value_counts()

print("\nClass Distribution:")
print(class_counts)
class_percentage = target.value_counts(
    normalize=True
) * 100

print("\nClass Distribution Percentage:")

print(class_percentage.round(2))
target_summary = pd.DataFrame({

    "Count": class_counts,

    "Percentage": class_percentage.round(2)

})

print("\nTarget Summary:")

print(target_summary)

majority_class = class_counts.max()

minority_class = class_counts.min()

imbalance_ratio = majority_class / minority_class

print("\nImbalance Ratio:", round(imbalance_ratio, 2))

baseline_accuracy = class_counts.max() / len(target)

print(
    "\nMajority Class Baseline Accuracy:",
    round(baseline_accuracy * 100, 2),
    "%"
)

# --------------------------------------------------
# 8. Logical and Physical Validation
# --------------------------------------------------

sensor_data = df.drop(columns=["Engine Condition"])

sensor_summary = sensor_data.agg(
    ["min", "median", "max"]
).T

print("\nSensor Reading Summary:")

print(sensor_summary.round(4))

# Check infinite values

infinite_values = np.isinf(sensor_data).sum()

print("\nInfinite Values by Sensor:")

print(infinite_values)

total_infinite = infinite_values.sum()

print("\nTotal Infinite Values:", total_infinite)

if total_infinite > 0:

    raise ValueError(
        "Infinite sensor readings detected"
    )

else:

    print("Infinite value validation passed")

# Engine RPM validation

negative_rpm = (df["Engine rpm"] < 0).sum()

zero_rpm = (df["Engine rpm"] == 0).sum()

print("\nEngine RPM Validation")

print("Negative RPM:", negative_rpm)

print("Zero RPM:", zero_rpm)

if negative_rpm > 0 or zero_rpm > 0:

    print("WARNING: Non-positive RPM detected")

else:

    print("RPM sign validation passed")

print("\nLowest RPM Observation:")

print(df.loc[df["Engine rpm"].idxmin()])

# Pressure validation

pressure_columns = [
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure"
]

pressure_data = df[pressure_columns]

negative_pressure = (pressure_data < 0).sum()

zero_pressure = (pressure_data == 0).sum()

print("\nNegative Pressure Readings:")

print(negative_pressure)

print("\nZero Pressure Readings:")

print(zero_pressure)

total_non_positive_pressure = (
    negative_pressure.sum()
    + zero_pressure.sum()
)

if total_non_positive_pressure > 0:

    print("WARNING: Non-positive pressure readings detected")

else:

    print("Pressure sign validation passed")

    print("\nMinimum Pressure Observations:")

print(df.loc[pressure_data.idxmin()])
temperature_columns = [
    "lub oil temp",
    "Coolant temp"
]

temperature_data = df[temperature_columns]

# Temperature validation

impossible_temperature = (
    temperature_data < -273.15
).sum()

print("\nPhysically Impossible Temperatures:")

print(impossible_temperature)

if impossible_temperature.sum() > 0:

    raise ValueError(
        "Physically impossible temperature detected"
    )

else:

    print("Absolute temperature validation passed")

    print("\nHighest Temperature Observations:")

print(df.loc[temperature_data.idxmax()])
print("\nTop 5 Coolant Temperatures:")

print(df.nlargest(5, "Coolant temp"))

# --------------------------------------------------
# Logical and Physical Validation Summary
# --------------------------------------------------

physical_summary = pd.DataFrame({

    "Validation Check": [

        "Infinite values",
        "Negative RPM",
        "Zero RPM",
        "Negative pressure readings",
        "Zero pressure readings",
        "Impossible temperature readings"

    ],

    "Count": [

        total_infinite,
        negative_rpm,
        zero_rpm,
        negative_pressure.sum(),
        zero_pressure.sum(),
        impossible_temperature.sum()

    ]

})

physical_summary["Status"] = np.where(
    physical_summary["Count"] == 0,
    "PASS",
    "REVIEW"
)

print("\nPhysical Validation Summary:")

print(physical_summary)

# Create reports directory

REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Save physical validation results

physical_summary.to_csv(
    REPORT_DIR / "physical_validation_summary.csv",
    index=False
)

# Save sensor statistics

sensor_summary.to_csv(
    REPORT_DIR / "sensor_range_summary.csv",
    index_label="Sensor"
)

print("\nValidation reports generated successfully")
