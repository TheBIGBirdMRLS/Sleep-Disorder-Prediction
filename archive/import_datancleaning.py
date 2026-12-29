from pathlib import Path

import pandas as pd

# Paths relative to this script (works outside Kaggle/Jupyter)
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "Sleep_health_and_lifestyle_dataset.csv"
CLEAN_DATA_PATH = BASE_DIR / "sleep_health_cleaned.csv"

EXPECTED_COLUMNS = [
    "Person ID",
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Blood Pressure",
    "Heart Rate",
    "Daily Steps",
    "Sleep Disorder",
]

NUMERIC_RANGES = {
    "age": (0, 120),
    "sleep_duration": (0.0, 24.0),
    "quality_of_sleep": (1, 10),
    "physical_activity_level": (0, 1440),
    "stress_level": (1, 10),
    "heart_rate": (30, 220),
    "daily_steps": (0, 100000),
    "systolic_bp": (60, 250),
    "diastolic_bp": (40, 150),
}


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw CSV without turning the valid 'None' target label into NaN."""
    # keep_default_na=False prevents pandas from parsing "None" in Sleep Disorder as missing.
    df = pd.read_csv(path, keep_default_na=False)
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")
    return df


def clean_sleep_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean the Sleep Health and Lifestyle dataset for modeling."""
    cleaned = df.copy()

    # 1. Standardize column names to snake_case
    cleaned.columns = [
        col.strip().lower().replace(" ", "_") for col in cleaned.columns
    ]

    # 2. Strip extra whitespace from all text columns and normalize empty strings to NA
    text_cols = cleaned.select_dtypes(include="str").columns
    for col in text_cols:
        cleaned[col] = cleaned[col].str.strip()
        cleaned[col] = cleaned[col].replace({"": pd.NA})

    # 3. Drop identifier column (not a predictive feature)
    if "person_id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["person_id"])

    # 4. Ensure missing target values (if any) are labeled 'None' and report other missing values
    cleaned["sleep_disorder"] = cleaned["sleep_disorder"].fillna("None")
    remaining_nulls = cleaned.isna().sum()
    if remaining_nulls.any():
        print("Rows with unexpected missing values dropped:")
        print(remaining_nulls[remaining_nulls > 0])
        cleaned = cleaned.dropna()

    # 5. Merge inconsistent BMI category label ('Normal Weight' -> 'Normal')
    cleaned["bmi_category"] = cleaned["bmi_category"].replace(
        {"Normal Weight": "Normal"}
    )

    # 6. Split 'Blood Pressure' (e.g. '126/83') into numeric systolic_bp and diastolic_bp
    bp_parts = cleaned["blood_pressure"].str.extract(r"^(\d{2,3})/(\d{2,3})$")
    invalid_bp = bp_parts.isna().any(axis=1)
    if invalid_bp.any():
        print(f"Dropping {invalid_bp.sum()} rows with invalid blood_pressure format.")
        cleaned = cleaned.loc[~invalid_bp].copy()
        bp_parts = bp_parts.loc[~invalid_bp]

    cleaned["systolic_bp"] = bp_parts[0].astype("int64")
    cleaned["diastolic_bp"] = bp_parts[1].astype("int64")
    cleaned = cleaned.drop(columns=["blood_pressure"])

    # Drop any physiologically impossible BP pairs where systolic <= diastolic
    invalid_bp_order = cleaned["systolic_bp"] <= cleaned["diastolic_bp"]
    if invalid_bp_order.any():
        print(f"Dropping {invalid_bp_order.sum()} rows where systolic_bp <= diastolic_bp.")
        cleaned = cleaned.loc[~invalid_bp_order].copy()

    # 7. Cast numeric columns and validate realistic ranges
    int_cols = [
        "age",
        "quality_of_sleep",
        "physical_activity_level",
        "stress_level",
        "heart_rate",
        "daily_steps",
        "systolic_bp",
        "diastolic_bp",
    ]
    cleaned["sleep_duration"] = pd.to_numeric(cleaned["sleep_duration"], errors="raise").astype("float64")
    for col in int_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise").astype("int64")

    for col, (low, high) in NUMERIC_RANGES.items():
        out_of_range = ~cleaned[col].between(low, high)
        if out_of_range.any():
            print(f"Warning: {out_of_range.sum()} rows in '{col}' outside [{low}, {high}].")

    # 8. Keep columns in a clean, readable order (target last)
    column_order = [
        "gender",
        "age",
        "occupation",
        "sleep_duration",
        "quality_of_sleep",
        "physical_activity_level",
        "stress_level",
        "bmi_category",
        "systolic_bp",
        "diastolic_bp",
        "heart_rate",
        "daily_steps",
        "sleep_disorder",
    ]
    cleaned = cleaned[column_order]

    # 9. Drop exact duplicate rows (after dropping person_id)
    if drop_duplicates:
        before_dedup = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        print(f"\nDropped {before_dedup - len(cleaned)} duplicate rows.")
    else:
        cleaned = cleaned.reset_index(drop=True)

    return cleaned


def print_data_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    """Print a concise summary of cleaning results and data quality caveats."""
    print(f"\nRaw shape:     {raw_df.shape}")
    print(f"Cleaned shape: {clean_df.shape}")

    none_labels = (raw_df["Sleep Disorder"] == "None").sum()
    print(
        f"\nNote: 'Sleep Disorder' has {none_labels} 'None' values "
        "(preserved as a valid class instead of NaN)."
    )

    print("\nMissing values after cleaning:")
    print(clean_df.isna().sum())

    print("\nColumn types:")
    print(clean_df.dtypes)

    print("\nBMI Category counts:")
    print(clean_df["bmi_category"].value_counts())

    print("\nSleep Disorder target counts:")
    print(clean_df["sleep_disorder"].value_counts())

    feature_cols = [c for c in clean_df.columns if c != "sleep_disorder"]
    exact_dupes = clean_df.duplicated().sum()
    conflict_groups = (clean_df.groupby(feature_cols)["sleep_disorder"].nunique() > 1).sum()
    print(f"\nDuplicate rows (after dropping person_id): {exact_dupes}")
    print(f"Identical feature profiles with conflicting labels: {conflict_groups}")

    print("\nNumeric summary:")
    print(clean_df.describe().round(2).to_string())

    print("\nFirst 5 cleaned rows:")
    print(clean_df.head().to_string(index=False))


def main() -> None:
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df = clean_sleep_data(raw_df, drop_duplicates=True)
    print_data_report(raw_df, clean_df)

    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"\nSaved cleaned dataset to: {CLEAN_DATA_PATH}")


if __name__ == "__main__":
    main()