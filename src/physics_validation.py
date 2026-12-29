
# ==========================================================
# PHASE 4.3.1: PHYSICS-INFORMED SPECIFICATION VALIDATION
# Intelligent Used Car Price Prediction
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = (
    PROCESSED_DIR
    / "train_indicator_features.csv"
)

train = pd.read_csv(TRAIN_PATH)

print("=" * 75)
print("PHYSICS-INFORMED SPECIFICATION VALIDATION")
print("=" * 75)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BHP_TO_KW = 0.745699872

POWER_TOLERANCE = 1.20

# A tolerance of 20% is used as an exploratory
# screening threshold, not a verified engineering limit.

required_columns = [
    "name",
    "year",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"
]

assert set(required_columns).issubset(train.columns)

audit = train.copy()

# ==========================================================
# 2. VALID SPECIFICATION RECORDS
# ==========================================================

valid_mask = (
    audit["max_power_bhp"].notna()
    & audit["torque_nm"].notna()
    & audit["torque_rpm_min"].notna()
    & audit["torque_rpm_max"].notna()
    & (audit["max_power_bhp"] > 0)
    & (audit["torque_nm"] > 0)
    & (audit["torque_rpm_min"] > 0)
    & (
        audit["torque_rpm_max"]
        >= audit["torque_rpm_min"]
    )
)

# ==========================================================
# 3. PHYSICAL POWER CALCULATIONS
# ==========================================================

audit["recorded_power_kw"] = (
    audit["max_power_bhp"] * BHP_TO_KW
)

audit["implied_power_min_kw"] = (
    audit["torque_nm"]
    * audit["torque_rpm_min"]
    / 9549.2966
).where(valid_mask)

audit["implied_power_max_kw"] = (
    audit["torque_nm"]
    * audit["torque_rpm_max"]
    / 9549.2966
).where(valid_mask)

audit["implied_power_min_bhp"] = (
    audit["implied_power_min_kw"]
    / BHP_TO_KW
)

audit["implied_power_max_bhp"] = (
    audit["implied_power_max_kw"]
    / BHP_TO_KW
)

audit["power_ratio_min"] = (
    audit["implied_power_min_kw"]
    / audit["recorded_power_kw"]
).where(valid_mask)

audit["power_ratio_max"] = (
    audit["implied_power_max_kw"]
    / audit["recorded_power_kw"]
).where(valid_mask)

# ==========================================================
# 4. PHYSICAL CONSISTENCY FLAGS
# ==========================================================

audit["physics_validation_status"] = (
    "Insufficient specifications"
)

audit.loc[
    valid_mask,
    "physics_validation_status"
] = "Passed screening"

upper_rpm_flag = (
    valid_mask
    & (
        audit["power_ratio_max"]
        > POWER_TOLERANCE
    )
)

lower_rpm_flag = (
    valid_mask
    & (
        audit["power_ratio_min"]
        > POWER_TOLERANCE
    )
)

audit.loc[
    upper_rpm_flag,
    "physics_validation_status"
] = "Upper RPM inconsistency"

audit.loc[
    lower_rpm_flag,
    "physics_validation_status"
] = "Lower RPM inconsistency"

# ==========================================================
# 5. SUSPICIOUS SPECIFICATIONS
# ==========================================================

suspicious = audit.loc[
    upper_rpm_flag | lower_rpm_flag
].copy()

report_columns = [
    "name",
    "year",
    "fuel",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max",
    "implied_power_min_bhp",
    "implied_power_max_bhp",
    "power_ratio_min",
    "power_ratio_max",
    "physics_validation_status"
]

suspicious = suspicious.sort_values(
    "power_ratio_max",
    ascending=False
)

suspicious[report_columns].to_csv(
    REPORT_DIR
    / "physics_inconsistent_specifications.csv",
    index=False
)

print("\nSUSPICIOUS VEHICLE SPECIFICATIONS")

print(
    suspicious[report_columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================================
# 6. ORIGINAL SPECIFICATION AUDIT
# ==========================================================

raw_path = (
    PROCESSED_DIR
    / "extracted_car_data.csv"
)

if raw_path.exists():

    raw = pd.read_csv(raw_path)

    # Match suspicious training records to original
    # extracted specifications using identifying fields.
    # These fields are not guaranteed unique vehicle IDs.

    match_columns = [
        "name",
        "year",
        "km_driven",
        "fuel",
        "engine_cc",
        "max_power_bhp",
        "torque_nm"
    ]

    suspicious_keys = suspicious[
        match_columns
    ].drop_duplicates()

    original_records = raw.merge(
        suspicious_keys,
        on=match_columns,
        how="inner"
    )

    original_columns = [
        "name",
        "year",
        "km_driven",
        "fuel",
        "engine",
        "max_power",
        "torque",
        "torque_nm"
    ]

    original_records[
        original_columns
    ].to_csv(
        REPORT_DIR
        / "physics_original_specification_audit.csv",
        index=False
    )

    print("\nORIGINAL SPECIFICATION VALUES")

    print(
        original_records[original_columns]
        .to_string(index=False)
    )

else:

    print(
        "\nOriginal extracted dataset unavailable."
    )

# ==========================================================
# 7. VALIDATION SUMMARY
# ==========================================================

status_report = (
    audit["physics_validation_status"]
    .value_counts()
    .rename_axis("Status")
    .reset_index(name="Records")
)

status_report["Percentage"] = (
    status_report["Records"]
    / len(audit)
    * 100
).round(4)

status_report.to_csv(
    REPORT_DIR
    / "physics_validation_status.csv",
    index=False
)

summary = pd.DataFrame({

    "Metric": [
        "Training Records",
        "Valid Specification Records",
        "Insufficient Specification Records",
        "Suspicious Records",
        "Lower RPM Inconsistencies",
        "Upper RPM Only Inconsistencies",
        "Power Ratio Tolerance",
        "Records Removed",
        "Specifications Modified"
    ],

    "Value": [
        len(audit),
        int(valid_mask.sum()),
        int((~valid_mask).sum()),
        len(suspicious),
        int(lower_rpm_flag.sum()),
        int(
            (
                upper_rpm_flag
                & ~lower_rpm_flag
            ).sum()
        ),
        POWER_TOLERANCE,
        0,
        0
    ]

})

summary.to_csv(
    REPORT_DIR
    / "physics_validation_summary.csv",
    index=False
)

print("\nPHYSICS VALIDATION STATUS")

print(status_report.to_string(index=False))

print("\nPHYSICS VALIDATION SUMMARY")

print(summary.to_string(index=False))

# ==========================================================
# 8. AUTOMATED VALIDATION
# ==========================================================

assert len(audit) == len(train)

assert status_report["Records"].sum() == len(train)

assert len(suspicious) == int(
    (upper_rpm_flag | lower_rpm_flag).sum()
)

pd.testing.assert_frame_equal(
    train,
    audit[train.columns]
)

print("\nOriginal dataset preserved.")

print("No vehicle records removed.")

print("No specifications automatically corrected.")

print("Testing dataset not used in this analysis.")

print("\nAll audit validation checks passed.")

print("=" * 75)
print("PHASE 4.3.1 COMPLETED SUCCESSFULLY")
print("=" * 75)
