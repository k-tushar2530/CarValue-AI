
# ==========================================================
# Project: Intelligent Used Car Price Prediction
# Phase 2: Advanced Data Cleaning and Preprocessing
# Level: MSc Data Science
# ==========================================================

import pandas as pd
import numpy as np
import re
from pathlib import Path


# ==========================================================
# DISPLAY CONFIGURATION
# ==========================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "Car details v3.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# PART 1: INITIAL DATA CLEANING
# ==========================================================

print("=" * 70)
print("INTELLIGENT USED CAR PRICE PREDICTION")
print("PHASE 2: ADVANCED DATA CLEANING AND PREPROCESSING")
print("=" * 70)


# 1. Load original dataset

df = pd.read_csv(DATA_PATH)

original_rows = len(df)
original_columns = df.shape[1]

print("\n1. ORIGINAL DATASET")
print("Original shape:", df.shape)

df = df.copy()


# 2. Schema validation

required_columns = [
    "name",
    "year",
    "selling_price",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\n2. SCHEMA VALIDATION")
print("All required columns are available.")


# 3. Duplicate analysis

duplicate_count = df.duplicated().sum()

print("\n3. DUPLICATE ANALYSIS")
print("Duplicate records:", duplicate_count)

print(
    "Duplicate percentage:",
    round(duplicate_count / original_rows * 100, 2),
    "%"
)

# Save duplicate records

duplicate_records = df.loc[
    df.duplicated(keep=False)
]

duplicate_records.to_csv(
    REPORT_DIR / "duplicate_records.csv",
    index=False
)


# 4. Remove exact duplicates

df = df.drop_duplicates().reset_index(drop=True)

print("\n4. AFTER DUPLICATE REMOVAL")
print("Dataset shape:", df.shape)
print("Records removed:", duplicate_count)


# 5. String normalization

string_columns = df.select_dtypes(
    include=["object", "string"]
).columns

for column in string_columns:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .replace("", pd.NA)
    )

print("\n5. STRING NORMALIZATION")
print("Unnecessary whitespace removed.")


# Remove additional duplicates after normalization

normalized_duplicate_count = df.duplicated().sum()

df = df.drop_duplicates().reset_index(drop=True)

print(
    "Additional duplicates after normalization:",
    normalized_duplicate_count
)

print("Updated dataset shape:", df.shape)


# 6. Missing value assessment

missing_report = pd.DataFrame({
    "Missing_Count": df.isna().sum(),
    "Missing_Percentage": (
        df.isna().mean() * 100
    ).round(2)
})

print("\n6. MISSING VALUES AFTER DUPLICATE REMOVAL")
print(missing_report)

missing_report.to_csv(
    REPORT_DIR / "missing_values_after_deduplication.csv",
    index_label="Feature"
)

print("\n" + "=" * 70)
print("PREPROCESSING PART 1 COMPLETED")
print("=" * 70)


# ==========================================================
# PART 2: NUMERICAL FEATURE EXTRACTION
# ==========================================================

print("\n" + "=" * 70)
print("ADVANCED NUMERICAL FEATURE EXTRACTION")
print("=" * 70)


# 7. Function to extract numerical values with known units

def extract_numeric(value, unit_pattern):

    if pd.isna(value):
        return np.nan

    text = str(value).replace(",", "").strip().lower()

    pattern = (
        r"([+-]?\d+(?:\.\d+)?)\s*"
        + unit_pattern
    )

    match = re.fullmatch(pattern, text)

    if match:
        return float(match.group(1))

    return np.nan


# 8. Mileage extraction

df["mileage_value"] = df["mileage"].apply(
    lambda value: extract_numeric(
        value,
        r"(?:kmpl|km/l|km/kg)"
    )
)

df["mileage_unit"] = (
    df["mileage"]
    .str.lower()
    .str.extract(
        r"(kmpl|km/l|km/kg)\s*$",
        expand=False
    )
    .replace({"kmpl": "km/l"})
)

print("\n7. MILEAGE EXTRACTION")

print(
    df[
        ["mileage", "mileage_value", "mileage_unit"]
    ].head(10)
)


# 9. Engine capacity extraction

df["engine_cc"] = df["engine"].apply(
    lambda value: extract_numeric(value, r"cc")
)

print("\n8. ENGINE CAPACITY EXTRACTION")

print(
    df[["engine", "engine_cc"]].head(10)
)


# 10. Maximum power extraction

df["max_power_bhp"] = df["max_power"].apply(
    lambda value: extract_numeric(value, r"bhp")
)

print("\n9. MAXIMUM POWER EXTRACTION")

print(
    df[["max_power", "max_power_bhp"]].head(10)
)


# ==========================================================
# 11. CORRECTED TORQUE EXTRACTION FUNCTION
# ==========================================================

def extract_torque(value):

    if pd.isna(value):
        return np.nan, np.nan, np.nan

    # Normalize text

    text = str(value).lower().strip()

    text = text.replace(",", "")
    text = text.replace("–", "-")
    text = text.replace("—", "-")

    # Extract initial torque magnitude

    torque_match = re.match(
        r"^\s*([+-]?\d+(?:\.\d+)?)",
        text
    )

    if not torque_match:
        return np.nan, np.nan, np.nan

    magnitude = float(torque_match.group(1))

    torque = np.nan

    # Corrected torque unit detection
    # Supports values such as 190Nm and 22.4kgm

    has_kgm = bool(
        re.search(
            r"(?<![a-z])kg\s*f?\s*[.\-·]?\s*m\b",
            text
        )
    )

    has_nm = bool(
        re.search(
            r"(?<![a-z])n\s*[.\-·]?\s*m\b",
            text
        )
    )

    # Handle dual-unit representation
    # Example: 110(11.2)@ 4800

    dual_match = re.match(
        r"^\s*(\d+(?:\.\d+)?)"
        r"\s*\((\d+(?:\.\d+)?)\)",
        text
    )

    if dual_match:

        nm_value = float(dual_match.group(1))
        kgm_value = float(dual_match.group(2))

        converted_value = kgm_value * 9.80665

        # Check consistency between both values

        if np.isclose(
            nm_value,
            converted_value,
            rtol=0.03
        ):

            torque = nm_value

    # Convert kgf.m into Nm

    elif has_kgm and not has_nm:

        torque = magnitude * 9.80665

    # Torque already expressed in Nm

    elif has_nm and not has_kgm:

        torque = magnitude

    # Unknown or ambiguous units remain missing

    # Extract RPM information

    remaining_text = text[torque_match.end():]

    rpm_match = re.search(
        r"(?:@|\bat\b|/)\s*(\d+(?:\.\d+)?)"
        r"(?:\s*[-~]\s*(\d+(?:\.\d+)?))?",
        remaining_text
    )

    rpm_min = np.nan
    rpm_max = np.nan

    if rpm_match:

        rpm_min = float(rpm_match.group(1))

        if rpm_match.group(2):

            rpm_max = float(rpm_match.group(2))

        else:

            rpm_max = rpm_min

    return round(torque, 2), rpm_min, rpm_max


# ==========================================================
# 12. TORQUE PARSER UNIT TESTING
# ==========================================================

test_cases = [
    (
        "190Nm@ 2000rpm",
        (190.0, 2000.0, 2000.0)
    ),
    (
        "250Nm@ 1500-2500rpm",
        (250.0, 1500.0, 2500.0)
    ),
    (
        "12.7@ 2,700(kgm@ rpm)",
        (124.54, 2700.0, 2700.0)
    ),
    (
        "400 Nm /2000 rpm",
        (400.0, 2000.0, 2000.0)
    ),
    (
        "110(11.2)@ 4800",
        (110.0, 4800.0, 4800.0)
    ),
    (
        "210 / 1900",
        (np.nan, 1900.0, 1900.0)
    ),
    (
        "400Nm",
        (400.0, np.nan, np.nan)
    )
]

print("\nTORQUE PARSER TESTING")
print("-" * 70)

test_results = []

for input_value, expected in test_cases:

    actual = extract_torque(input_value)

    passed = np.allclose(
        actual,
        expected,
        equal_nan=True
    )

    test_results.append({
        "Input": input_value,
        "Expected_Torque": expected[0],
        "Actual_Torque": actual[0],
        "Expected_Min_RPM": expected[1],
        "Actual_Min_RPM": actual[1],
        "Expected_Max_RPM": expected[2],
        "Actual_Max_RPM": actual[2],
        "Status": "Passed" if passed else "Failed"
    })

    assert passed, (
        f"Test failed for {input_value}. "
        f"Expected: {expected}, Actual: {actual}"
    )

    print(f"PASSED: {input_value} -> {actual}")

print("\nAll torque parser tests passed successfully.")

# Save test results

pd.DataFrame(test_results).to_csv(
    REPORT_DIR / "torque_parser_test_report.csv",
    index=False
)


# ==========================================================
# 13. APPLY TORQUE EXTRACTION
# ==========================================================

torque_features = df["torque"].apply(
    extract_torque
)

df[
    ["torque_nm", "torque_rpm_min", "torque_rpm_max"]
] = pd.DataFrame(
    torque_features.tolist(),
    index=df.index
)

print("\n10. ADVANCED TORQUE EXTRACTION")

print(
    df[
        [
            "torque",
            "torque_nm",
            "torque_rpm_min",
            "torque_rpm_max"
        ]
    ].head(15)
)


# 14. Extraction quality analysis

extraction_mapping = {
    "mileage": "mileage_value",
    "engine": "engine_cc",
    "max_power": "max_power_bhp",
    "torque": "torque_nm"
}

quality_results = []

for original, extracted in extraction_mapping.items():

    available = df[original].notna().sum()

    failed = (
        df[original].notna()
        & df[extracted].isna()
    ).sum()

    successful = available - failed

    success_rate = (
        successful / available * 100
        if available > 0 else 0
    )

    quality_results.append({
        "Original_Feature": original,
        "Extracted_Feature": extracted,
        "Available_Values": available,
        "Successful_Extractions": successful,
        "Failed_Extractions": failed,
        "Success_Rate": round(success_rate, 2)
    })

extraction_report = pd.DataFrame(
    quality_results
)

print("\n11. EXTRACTION QUALITY ANALYSIS")

print(
    extraction_report.to_string(index=False)
)

extraction_report.to_csv(
    REPORT_DIR / "feature_extraction_report.csv",
    index=False
)


# 15. Save incomplete torque records

unparsed_torque = df.loc[
    df["torque"].notna()
    & (
        df["torque_nm"].isna()
        | df["torque_rpm_min"].isna()
        | df["torque_rpm_max"].isna()
    ),
    [
        "name",
        "torque",
        "torque_nm",
        "torque_rpm_min",
        "torque_rpm_max"
    ]
]

unparsed_torque.to_csv(
    REPORT_DIR / "unparsed_torque_records.csv",
    index=False
)

print(
    "\nIncomplete torque records:",
    len(unparsed_torque)
)


# 16. Numerical feature summary

new_features = [
    "mileage_value",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"
]

print("\n12. EXTRACTED FEATURE STATISTICS")

print(df[new_features].describe().T)

print("\n13. MISSING VALUES IN EXTRACTED FEATURES")

print(df[new_features].isna().sum())

print("\n14. MILEAGE UNIT DISTRIBUTION")

print(df["mileage_unit"].value_counts(dropna=False))


# 17. Save intermediate dataset

df.to_csv(
    PROCESSED_DIR / "extracted_car_data.csv",
    index=False
)

print("\n15. UPDATED DATASET")
print("Dataset shape:", df.shape)
print("New features created:", 7)
print("Intermediate dataset saved successfully.")

print("\n" + "=" * 70)
print("PREPROCESSING PART 2 COMPLETED")
print("=" * 70)


# ==========================================================
# PART 3: DATA VALIDATION AND OUTLIER DETECTION
# ==========================================================

print("\n" + "=" * 70)
print("DATA VALIDATION AND OUTLIER DETECTION")
print("=" * 70)


# 18. Identify failed maximum power extractions

failed_power = df.loc[
    df["max_power"].notna()
    & df["max_power_bhp"].isna(),
    ["name", "max_power"]
]

print("\n16. FAILED POWER EXTRACTIONS")

print(failed_power)

failed_power.to_csv(
    REPORT_DIR / "unparsed_power_records.csv",
    index=False
)


# 19. Numerical value validation

validation_rules = {
    "mileage_value": df["mileage_value"] <= 0,

    "engine_cc": df["engine_cc"] <= 0,

    "max_power_bhp": df["max_power_bhp"] <= 0,

    "torque_nm": df["torque_nm"] <= 0,

    "torque_rpm_min": df["torque_rpm_min"] <= 0,

    "torque_rpm_max": df["torque_rpm_max"] <= 0,

    "seats": (
        (df["seats"] <= 0)
        | (df["seats"] % 1 != 0)
    ) & df["seats"].notna()
}

validation_results = []

invalid_value_records = []

for column, invalid_mask in validation_rules.items():

    invalid_count = invalid_mask.sum()

    validation_results.append({
        "Feature": column,
        "Invalid_Count": invalid_count,
        "Treatment": "Converted to missing"
    })

    # Document invalid values before replacement

    for index in df.index[invalid_mask]:

        invalid_value_records.append({
            "Row_Index": index,
            "Car_Name": df.loc[index, "name"],
            "Feature": column,
            "Original_Value": df.loc[index, column]
        })

    # Replace invalid values with NaN

    df.loc[invalid_mask, column] = np.nan


# Export invalid numerical records

pd.DataFrame(
    invalid_value_records,
    columns=[
        "Row_Index",
        "Car_Name",
        "Feature",
        "Original_Value"
    ]
).to_csv(
    REPORT_DIR / "invalid_numerical_records.csv",
    index=False
)


# 20. Validate RPM range consistency

invalid_rpm_range = (
    df["torque_rpm_min"] > df["torque_rpm_max"]
)

validation_results.append({
    "Feature": "Torque RPM range",
    "Invalid_Count": invalid_rpm_range.sum(),
    "Treatment": "Converted to missing"
})

df.loc[
    invalid_rpm_range,
    ["torque_rpm_min", "torque_rpm_max"]
] = np.nan


# 21. Validate essential dataset fields

# The selected historical dataset contains
# vehicle manufacturing years up to 2020.

DATASET_MAX_YEAR = 2020

invalid_core = (
    (df["selling_price"] <= 0)
    | (df["km_driven"] < 0)
    | (df["year"] < 1886)
    | (df["year"] > DATASET_MAX_YEAR)
    | df[
        ["selling_price", "km_driven", "year"]
    ].isna().any(axis=1)
)

invalid_core_count = invalid_core.sum()

invalid_core_records = df.loc[invalid_core]

invalid_core_records.to_csv(
    REPORT_DIR / "invalid_core_records.csv",
    index=False
)

validation_results.append({
    "Feature": "Essential fields",
    "Invalid_Count": invalid_core_count,
    "Treatment": "Removed invalid records"
})

df = df.loc[~invalid_core].reset_index(drop=True)


# 22. Export data validation report

validation_report = pd.DataFrame(
    validation_results
)

print("\n17. DATA VALIDATION REPORT")

print(
    validation_report.to_string(index=False)
)

validation_report.to_csv(
    REPORT_DIR / "data_validation_report.csv",
    index=False
)


# ==========================================================
# 23. IQR-BASED OUTLIER DETECTION
# ==========================================================

outlier_columns = [
    "selling_price",
    "km_driven",
    "year",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max",
    "seats"
]

outlier_results = []


def analyze_outliers(series, feature):

    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    valid_count = series.notna().sum()

    # Avoid misleading IQR flags for constant
    # or highly concentrated discrete features

    if valid_count == 0 or pd.isna(IQR) or IQR == 0:

        return {
            "Feature": feature,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "Lower_Bound": lower_bound,
            "Upper_Bound": upper_bound,
            "Outlier_Count": np.nan,
            "Outlier_Percentage": np.nan,
            "Status": "IQR not informative"
        }

    outlier_mask = (
        (series < lower_bound)
        | (series > upper_bound)
    )

    outlier_count = outlier_mask.sum()

    return {
        "Feature": feature,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Outlier_Count": outlier_count,
        "Outlier_Percentage": round(
            outlier_count / valid_count * 100,
            2
        ),
        "Status": "Flagged for investigation"
    }


# Analyze numerical features

for column in outlier_columns:

    outlier_results.append(
        analyze_outliers(
            df[column],
            column
        )
    )


# Analyze mileage separately for each unit
# km/l and km/kg must not be treated as identical

for unit, group in df.groupby("mileage_unit"):

    outlier_results.append(
        analyze_outliers(
            group["mileage_value"],
            f"mileage_value ({unit})"
        )
    )


# Generate outlier analysis report

outlier_report = pd.DataFrame(
    outlier_results
)

print("\n18. IQR OUTLIER ANALYSIS")

print(
    outlier_report.to_string(index=False)
)

outlier_report.to_csv(
    REPORT_DIR / "outlier_analysis_report.csv",
    index=False
)

print("\nStatistical outliers are retained.")
print("No records removed solely based on IQR.")


# ==========================================================
# PART 4: FINAL CLEANED DATASET GENERATION
# ==========================================================

# 24. Remove original specification strings
# Extracted numerical features are retained

columns_to_drop = [
    "mileage",
    "engine",
    "max_power",
    "torque"
]

df_cleaned = df.drop(
    columns=columns_to_drop
).copy()


# 25. Remove duplicates created by transformation

transformed_duplicate_count = (
    df_cleaned.duplicated().sum()
)

# Document transformed duplicate records

transformed_duplicates = df_cleaned.loc[
    df_cleaned.duplicated(keep=False)
]

transformed_duplicates.to_csv(
    REPORT_DIR / "transformed_duplicate_records.csv",
    index=False
)

df_cleaned = (
    df_cleaned
    .drop_duplicates()
    .reset_index(drop=True)
)

print(
    "\nDuplicates after feature transformation:",
    transformed_duplicate_count
)


# 26. Final missing value analysis

final_missing_report = pd.DataFrame({
    "Missing_Count": df_cleaned.isna().sum(),
    "Missing_Percentage": (
        df_cleaned.isna().mean() * 100
    ).round(2)
})

print("\n19. FINAL MISSING VALUE ANALYSIS")

print(final_missing_report)

final_missing_report.to_csv(
    REPORT_DIR / "final_missing_values.csv",
    index_label="Feature"
)


# 27. Final dataset validation

assert df_cleaned.shape[1] == 16, (
    "Unexpected number of columns"
)

assert df_cleaned.duplicated().sum() == 0, (
    "Duplicate records remain"
)

assert df_cleaned["selling_price"].notna().all(), (
    "Missing target values detected"
)

assert (df_cleaned["selling_price"] > 0).all(), (
    "Invalid selling prices detected"
)

assert len(df_cleaned) > 0, (
    "Final dataset is empty"
)

print("\nFinal dataset validation passed.")


# 28. Save final cleaned dataset

CLEANED_PATH = (
    PROCESSED_DIR / "cleaned_car_data.csv"
)

df_cleaned.to_csv(
    CLEANED_PATH,
    index=False
)


# 29. Final preprocessing summary

total_duplicates_removed = (
    duplicate_count
    + normalized_duplicate_count
    + transformed_duplicate_count
)

preprocessing_summary = pd.DataFrame({
    "Metric": [
        "Original Records",
        "Exact Duplicates Removed",
        "Normalized Duplicates Removed",
        "Transformed Duplicates Removed",
        "Total Duplicates Removed",
        "Invalid Core Records Removed",
        "Final Records",
        "Original Columns",
        "Final Columns",
        "Remaining Missing Cells",
        "Rows With Missing Values",
        "Data Retention Percentage"
    ],

    "Value": [
        original_rows,
        duplicate_count,
        normalized_duplicate_count,
        transformed_duplicate_count,
        total_duplicates_removed,
        invalid_core_count,
        len(df_cleaned),
        original_columns,
        df_cleaned.shape[1],
        df_cleaned.isna().sum().sum(),
        df_cleaned.isna().any(axis=1).sum(),
        round(
            len(df_cleaned) / original_rows * 100,
            2
        )
    ]
})

print("\n20. FINAL PREPROCESSING SUMMARY")

print(
    preprocessing_summary.to_string(index=False)
)

preprocessing_summary.to_csv(
    REPORT_DIR / "preprocessing_summary.csv",
    index=False
)


# 30. Verify record count consistency

expected_final_rows = (
    original_rows
    - total_duplicates_removed
    - invalid_core_count
)

assert len(df_cleaned) == expected_final_rows, (
    "Record count mismatch"
)

print("\nRecord count consistency check passed.")


# 31. Display final dataset information

print("\n21. FINAL DATASET INFORMATION")

df_cleaned.info()

print("\n22. FIRST FIVE CLEANED RECORDS")

print(df_cleaned.head())

print("\nCleaned dataset saved to:")

print(CLEANED_PATH)

print("\nFinal dataset shape:", df_cleaned.shape)

print(
    "\nMissing values retained "
    "for training-based imputation."
)

print("\n" + "=" * 70)
print("PHASE 2: DATA PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)
