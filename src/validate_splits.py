from pathlib import Path
import pandas as pd

# Define project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

TARGET = "Engine Condition"

# Load original dataset
original = pd.read_csv(DATA_DIR / "engine_data.csv")

# Load the three split datasets
train = pd.read_csv(
    DATA_DIR / "splits" / "train.csv",
    float_precision="round_trip"
)

val = pd.read_csv(
    DATA_DIR / "splits" / "validation.csv",
    float_precision="round_trip"
)

test = pd.read_csv(
    DATA_DIR / "splits" / "test.csv",
    float_precision="round_trip"
)

datasets = {
    "Training": train,
    "Validation": val,
    "Test": test
}

# Validation 1: Schema consistency
for name, df in datasets.items():
    assert list(df.columns) == list(original.columns), (
        f"Schema mismatch in {name}"
    )

print("PASS: Schema consistency")

# Combine all three datasets
combined = pd.concat(
    [train, val, test],
    ignore_index=True
)

# Validation 2: Record count
assert len(combined) == len(original), "Record count mismatch"

print("PASS: Record count reconciliation")

# Validation 3: Duplicate and overlapping records
assert not combined.duplicated().any(), "Duplicate records found"

print("PASS: No duplicate or overlapping records")

# Validation 4: Verify original record contents
columns = list(original.columns)

pd.testing.assert_frame_equal(
    original.sort_values(columns).reset_index(drop=True),
    combined.sort_values(columns).reset_index(drop=True),
    check_exact=True
)

print("PASS: Original data contents preserved")

# Validation 5: Class distributions
for name, df in datasets.items():
    print(f"\n{name} class distribution (%)")
    distribution = df[TARGET].value_counts(
        normalize=True
    ).sort_index() * 100

    print(distribution.round(2))