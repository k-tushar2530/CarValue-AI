# ==========================================================
# Project: Intelligent Used Car Price Prediction
# Phase 2: Final Data Quality Investigation
# ==========================================================

import pandas as pd
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "extracted_car_data.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("FINAL DATA QUALITY INVESTIGATION")
print("=" * 70)

columns = [
    "name",
    "year",
    "engine_cc",
    "max_power_bhp",
    "torque",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"
]

# 1. Investigate highest torque values

print("\n1. TOP 15 TORQUE VALUES")

print(
    df.nlargest(15, "torque_nm")[columns]
    .to_string(index=False)
)

# 2. Investigate highest RPM values

print("\n2. TOP 10 RPM VALUES")

print(
    df.nlargest(10, "torque_rpm_max")[columns]
    .to_string(index=False)
)

# 3. Investigate lowest RPM values

print("\n3. LOWEST 10 RPM VALUES")

print(
    df.nsmallest(10, "torque_rpm_min")[columns]
    .to_string(index=False)
)

# 4. Identify suspicious specifications
# These thresholds are investigation flags,
# not automatic deletion rules.

suspicious_mask = (
    (df["torque_nm"] > 800)
    | (df["torque_rpm_max"] > 8000)
    | (df["torque_rpm_min"] < 500)
)

suspicious_records = df.loc[
    suspicious_mask,
    columns
]

print("\n4. SUSPICIOUS SPECIFICATION RECORDS")

print(
    suspicious_records.to_string(index=False)
)

print(
    "\nTotal suspicious records:",
    len(suspicious_records)
)

# 5. Export investigation report

suspicious_records.to_csv(
    REPORT_DIR / "suspicious_specifications.csv",
    index=False
)

print("\nInvestigation report saved successfully.")

print("\nNo dataset values have been modified.")

print("=" * 70)
print("DATA QUALITY INVESTIGATION COMPLETED")
print("=" * 70)