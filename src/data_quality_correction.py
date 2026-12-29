
# ==========================================================
# Project: Intelligent Used Car Price Prediction
# Phase 2: Domain-Aware Data Quality Correction
# Level: MSc Data Science
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path


# ==========================================================
# DISPLAY CONFIGURATION
# ==========================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

DATA_PATH = PROCESSED_DIR / "cleaned_car_data.csv"

EXTRACTED_PATH = (
    PROCESSED_DIR / "extracted_car_data.csv"
)

FINAL_PATH = (
    PROCESSED_DIR / "validated_car_data.csv"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 1. LOAD DATASETS
# ==========================================================

df = pd.read_csv(DATA_PATH)

extracted_df = pd.read_csv(EXTRACTED_PATH)

original_rows = len(df)
original_columns = df.shape[1]

print("=" * 70)
print("DOMAIN-AWARE DATA QUALITY CORRECTION")
print("=" * 70)

print("\n1. INPUT DATASET")

print("Dataset shape:", df.shape)

print(
    "Missing cells before correction:",
    df.isna().sum().sum()
)


# ==========================================================
# 2. DEFINE SUSPICIOUS VALUE THRESHOLDS
# ==========================================================

# Dataset-specific investigation thresholds.
# These are not universal automotive limits.

MAX_TORQUE_NM = 800

MIN_TORQUE_RPM = 500

MAX_TORQUE_RPM = 8000


# ==========================================================
# 3. IDENTIFY SUSPICIOUS TORQUE VALUES
# ==========================================================

invalid_torque_mask = (
    df["torque_nm"] > MAX_TORQUE_NM
)

invalid_torque_count = invalid_torque_mask.sum()

print("\n2. SUSPICIOUS TORQUE VALUES")

print(
    df.loc[
        invalid_torque_mask,
        [
            "name",
            "year",
            "engine_cc",
            "max_power_bhp",
            "torque_nm"
        ]
    ].to_string(index=False)
)

print(
    "\nSuspicious torque records:",
    invalid_torque_count
)


# ==========================================================
# 4. IDENTIFY SUSPICIOUS RPM VALUES
# ==========================================================

invalid_rpm_min_mask = (
    (df["torque_rpm_min"] < MIN_TORQUE_RPM)
    | (df["torque_rpm_min"] > MAX_TORQUE_RPM)
)

invalid_rpm_max_mask = (
    (df["torque_rpm_max"] < MIN_TORQUE_RPM)
    | (df["torque_rpm_max"] > MAX_TORQUE_RPM)
)

invalid_rpm_mask = (
    invalid_rpm_min_mask
    | invalid_rpm_max_mask
)

print("\n3. SUSPICIOUS RPM VALUES")

print(
    df.loc[
        invalid_rpm_mask,
        [
            "name",
            "year",
            "torque_nm",
            "torque_rpm_min",
            "torque_rpm_max"
        ]
    ].to_string(index=False)
)

print(
    "\nSuspicious RPM records:",
    invalid_rpm_mask.sum()
)


# ==========================================================
# 5. IDENTIFY TOTAL AFFECTED RECORDS
# ==========================================================

affected_mask = (
    invalid_torque_mask
    | invalid_rpm_mask
)

affected_records = df.loc[
    affected_mask
].copy()

print("\n4. TOTAL AFFECTED RECORDS")

print(
    "Unique affected records:",
    affected_mask.sum()
)

affected_records.to_csv(
    REPORT_DIR / "affected_vehicle_records.csv",
    index=False
)


# ==========================================================
# 6. GENERATE CORRECTION AUDIT REPORT
# ==========================================================

correction_records = []

correction_rules = {
    "torque_nm": (
        invalid_torque_mask,
        "Suspicious torque magnitude or unit label"
    ),

    "torque_rpm_min": (
        invalid_rpm_min_mask,
        "Suspicious minimum torque RPM"
    ),

    "torque_rpm_max": (
        invalid_rpm_max_mask,
        "Suspicious maximum torque RPM"
    )
}

for feature, (mask, reason) in correction_rules.items():

    for index in df.index[mask]:

        correction_records.append({
            "Row_Index": index,
            "Car_Name": df.loc[index, "name"],
            "Manufacturing_Year": df.loc[index, "year"],
            "Feature": feature,
            "Original_Value": df.loc[index, feature],
            "Corrected_Value": np.nan,
            "Treatment": "Converted to missing",
            "Reason": reason
        })


correction_report = pd.DataFrame(
    correction_records,
    columns=[
        "Row_Index",
        "Car_Name",
        "Manufacturing_Year",
        "Feature",
        "Original_Value",
        "Corrected_Value",
        "Treatment",
        "Reason"
    ]
)

correction_report.to_csv(
    REPORT_DIR / "domain_correction_audit.csv",
    index=False
)

print("\n5. CORRECTION AUDIT REPORT")

print(
    correction_report.to_string(index=False)
)


# ==========================================================
# 7. APPLY DOMAIN-AWARE CORRECTIONS
# ==========================================================

# Do not guess replacement specifications.
# Only suspicious measurements are converted to NaN.

df.loc[
    invalid_torque_mask,
    "torque_nm"
] = np.nan

df.loc[
    invalid_rpm_min_mask,
    "torque_rpm_min"
] = np.nan

df.loc[
    invalid_rpm_max_mask,
    "torque_rpm_max"
] = np.nan

print("\n6. DOMAIN CORRECTIONS APPLIED")

print("Suspicious measurements converted to missing.")

print("No vehicle records have been removed.")


# ==========================================================
# 8. FINAL DATA VALIDATION
# ==========================================================

assert len(df) == original_rows, (
    "Unexpected record loss"
)

assert df.shape[1] == original_columns, (
    "Unexpected column changes"
)

assert not (
    df["torque_nm"] > MAX_TORQUE_NM
).any(), (
    "Suspicious torque values remain"
)

assert not (
    (df["torque_rpm_min"] < MIN_TORQUE_RPM)
    | (df["torque_rpm_min"] > MAX_TORQUE_RPM)
).any(), (
    "Suspicious minimum RPM values remain"
)

assert not (
    (df["torque_rpm_max"] < MIN_TORQUE_RPM)
    | (df["torque_rpm_max"] > MAX_TORQUE_RPM)
).any(), (
    "Suspicious maximum RPM values remain"
)

assert not (
    df["torque_rpm_min"] > df["torque_rpm_max"]
).any(), (
    "Invalid RPM ranges remain"
)

assert df["selling_price"].notna().all(), (
    "Missing target values detected"
)

assert (df["selling_price"] > 0).all(), (
    "Invalid selling prices detected"
)

print("\n7. FINAL VALIDATION")

print("All domain validation checks passed.")


# ==========================================================
# 9. UPDATED NUMERICAL STATISTICS
# ==========================================================

print("\n8. UPDATED TORQUE AND RPM STATISTICS")

print(
    df[
        [
            "torque_nm",
            "torque_rpm_min",
            "torque_rpm_max"
        ]
    ].describe().T
)


# ==========================================================
# 10. UPDATED MISSING VALUE REPORT
# ==========================================================

missing_report = pd.DataFrame({
    "Missing_Count": df.isna().sum(),

    "Missing_Percentage": (
        df.isna().mean() * 100
    ).round(2)
})

print("\n9. UPDATED MISSING VALUE ANALYSIS")

print(missing_report)

missing_report.to_csv(
    REPORT_DIR / "validated_missing_values.csv",
    index_label="Feature"
)


# ==========================================================
# 11. SAVE FINAL VALIDATED DATASET
# ==========================================================

df.to_csv(
    FINAL_PATH,
    index=False
)

print("\n10. FINAL VALIDATED DATASET")

print("Dataset shape:", df.shape)

print("Saved to:", FINAL_PATH)


# ==========================================================
# 12. DOMAIN CORRECTION SUMMARY
# ==========================================================

correction_summary = pd.DataFrame({
    "Metric": [
        "Input Records",
        "Input Columns",
        "Suspicious Torque Records",
        "Suspicious Minimum RPM Values",
        "Suspicious Maximum RPM Values",
        "Unique Affected Records",
        "Total Corrected Measurements",
        "Records Removed",
        "Final Records",
        "Final Columns",
        "Remaining Missing Cells",
        "Rows With Missing Values",
        "Remaining Exact Duplicate Rows",
        "Maximum Validated Torque",
        "Minimum Validated RPM",
        "Maximum Validated RPM"
    ],

    "Value": [
        original_rows,
        original_columns,
        invalid_torque_count,
        invalid_rpm_min_mask.sum(),
        invalid_rpm_max_mask.sum(),
        affected_mask.sum(),
        len(correction_report),
        original_rows - len(df),
        len(df),
        df.shape[1],
        df.isna().sum().sum(),
        df.isna().any(axis=1).sum(),
        df.duplicated().sum(),
        df["torque_nm"].max(),
        df["torque_rpm_min"].min(),
        df["torque_rpm_max"].max()
    ]
})

correction_summary.to_csv(
    REPORT_DIR / "domain_correction_summary.csv",
    index=False
)

print("\n11. DOMAIN CORRECTION SUMMARY")

print(
    correction_summary.to_string(index=False)
)

print("\n" + "=" * 70)
print("DOMAIN-AWARE DATA VALIDATION COMPLETED")
print("=" * 70)
