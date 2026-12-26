from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Define project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT_DIR / "data" / "engine_data.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "splits"

# Load data
df = pd.read_csv(DATA_FILE)

TARGET = "Engine Condition"

# Split into training and temporary datasets
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df[TARGET]
)

# Split temporary data into validation and test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df[TARGET]
)

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save datasets
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Verify sizes
print("Original:", df.shape)
print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)