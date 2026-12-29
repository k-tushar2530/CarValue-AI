
# ==========================================================
# PHASE 4.3.2: PHYSICS-INFORMED DATA CORRECTION
# Intelligent Used Car Price Prediction
# Level: MSc Data Science
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "feature_engineering"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

BHP_TO_KW = 0.745699872
POWER_TOLERANCE = 1.20

print("=" * 75)
print("PHASE 4.3.2: PHYSICS-INFORMED DATA CORRECTION")
print("=" * 75)


# ==========================================================
# 2. LOAD FEATURE DATASETS
# ==========================================================

train = pd.read_csv(
    PROCESSED_DIR / "train_indicator_features.csv"
)

test = pd.read_csv(
    PROCESSED_DIR / "test_indicator_features.csv"
)

print("\nOriginal training shape:", train.shape)
print("Original testing shape:", test.shape)

assert list(train.columns) == list(test.columns)

assert train["selling_price"].notna().all()
assert test["selling_price"].notna().all()


# ==========================================================
# 3. REUSABLE PHYSICS SCREENING FUNCTION
# ==========================================================

def calculate_physics_ratio(dataset):

    power = pd.to_numeric(
        dataset["max_power_bhp"],
        errors="coerce"
    )

    torque = pd.to_numeric(
        dataset["torque_nm"],
        errors="coerce"
    )

    rpm_min = pd.to_numeric(
        dataset["torque_rpm_min"],
        errors="coerce"
    )

    rpm_max = pd.to_numeric(
        dataset["torque_rpm_max"],
        errors="coerce"
    )

    valid_mask = (
        power.notna()
        & torque.notna()
        & rpm_min.notna()
        & rpm_max.notna()
        & (power > 0)
        & (torque > 0)
        & (rpm_min > 0)
        & (rpm_max >= rpm_min)
    )

    recorded_power_kw = (
        power * BHP_TO_KW
    ).where(valid_mask)

    implied_power_min_kw = (
        torque * rpm_min / 9549.2966
    ).where(valid_mask)

    implied_power_max_kw = (
        torque * rpm_max / 9549.2966
    ).where(valid_mask)

    ratio_min = (
        implied_power_min_kw / recorded_power_kw
    )

    ratio_max = (
        implied_power_max_kw / recorded_power_kw
    )

    return ratio_min, ratio_max


# ==========================================================
# 4. REUSABLE PHYSICS CORRECTION FUNCTION
# ==========================================================

def correct_physics_specifications(dataset):

    result = dataset.copy()

    ratio_min, ratio_max = (
        calculate_physics_ratio(result)
    )

    # Conservative correction:
    # Flag only inconsistencies already present
    # at the minimum recorded torque RPM.

    correction_mask = (
        ratio_min > POWER_TOLERANCE
    ).fillna(False)

    audit_columns = [
        "name",
        "year",
        "km_driven",
        "engine_cc",
        "max_power_bhp",
        "torque_nm",
        "torque_rpm_min",
        "torque_rpm_max",
        "torque_density"
    ]

    correction_audit = result.loc[
        correction_mask,
        audit_columns
    ].copy()

    correction_audit["Power_Ratio_Min"] = (
        ratio_min.loc[correction_mask]
    )

    correction_audit["Power_Ratio_Max"] = (
        ratio_max.loc[correction_mask]
    )

    correction_audit["Corrected_Torque_NM"] = np.nan

    correction_audit["Correction_Reason"] = (
        "Torque and RPM imply power above "
        "recorded maximum power tolerance"
    )

    # Replace unreliable torque magnitude.
    # Do not invent a replacement specification.

    result.loc[
        correction_mask,
        "torque_nm"
    ] = np.nan

    # Recalculate the dependent torque feature.

    valid_engine_litres = (
        result["engine_litres"].where(
            result["engine_litres"] > 0
        )
    )

    result["torque_density"] = (
        result["torque_nm"]
        / valid_engine_litres
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Recalculate missingness indicators.

    result["torque_missing"] = (
        result["torque_nm"]
        .isna()
        .astype("int8")
    )

    specification_indicators = [
        "engine_missing",
        "power_missing",
        "torque_missing",
        "rpm_missing",
        "seats_missing",
        "mileage_missing"
    ]

    result["missing_specification_count"] = (
        result[specification_indicators]
        .sum(axis=1)
        .astype("int8")
    )

    return result, correction_audit


# ==========================================================
# 5. AUTOMATED SYNTHETIC TESTS
# ==========================================================

print("\nPHYSICS CORRECTION UNIT TESTS")

synthetic = pd.DataFrame({

    "max_power_bhp": [58, 100, 100, 100],

    "torque_nm": [789, 150, np.nan, 150],

    "torque_rpm_min": [2250, 2000, 2000, 2000],

    "torque_rpm_max": [2250, 2000, 2000, 8000]

})

synthetic_ratio_min, synthetic_ratio_max = (
    calculate_physics_ratio(synthetic)
)

test_results = [

    (
        "Detect inconsistent Maruti Zen D torque",
        synthetic_ratio_min.iloc[0] > POWER_TOLERANCE
    ),

    (
        "Preserve physically consistent specification",
        synthetic_ratio_min.iloc[1] <= POWER_TOLERANCE
    ),

    (
        "Handle missing torque safely",
        pd.isna(synthetic_ratio_min.iloc[2])
    ),

    (
        "Distinguish upper RPM only inconsistency",
        (
            synthetic_ratio_min.iloc[3]
            <= POWER_TOLERANCE
        )
        and (
            synthetic_ratio_max.iloc[3]
            > POWER_TOLERANCE
        )
    )

]

test_report = pd.DataFrame(
    test_results,
    columns=["Test_Name", "Passed"]
)

for name, passed in test_results:

    print(
        f"{'PASSED' if passed else 'FAILED'}: {name}"
    )

assert test_report["Passed"].all()

test_report.to_csv(
    REPORT_DIR / "physics_correction_tests.csv",
    index=False
)


# ==========================================================
# 6. APPLY CORRECTION
# ==========================================================

print("\nAPPLYING PHYSICS CORRECTION")

train_corrected, train_audit = (
    correct_physics_specifications(train)
)

test_corrected, _ = (
    correct_physics_specifications(test)
)

# Only training correction details are reported.
# Test inputs receive the same fixed transformation.

train_audit.to_csv(
    REPORT_DIR / "physics_correction_audit.csv",
    index=False
)

print("\nTraining corrections:")

print(
    train_audit.round(4).to_string(index=False)
)


# ==========================================================
# 7. DATA INTEGRITY VALIDATION
# ==========================================================

def validate_corrected_data(
    original,
    corrected,
    dataset_name
):

    assert original.shape == corrected.shape

    assert list(original.columns) == list(
        corrected.columns
    )

    allowed_changes = [
        "torque_nm",
        "torque_density",
        "torque_missing",
        "missing_specification_count"
    ]

    unchanged_columns = [
        column
        for column in original.columns
        if column not in allowed_changes
    ]

    pd.testing.assert_frame_equal(
        original[unchanged_columns],
        corrected[unchanged_columns]
    )

    ratio_min, _ = calculate_physics_ratio(
        corrected
    )

    assert not (
        ratio_min > POWER_TOLERANCE
    ).any()

    assert corrected.loc[
        corrected["torque_nm"].isna(),
        "torque_density"
    ].isna().all()

    assert corrected["torque_missing"].eq(
        corrected["torque_nm"].isna().astype(int)
    ).all()

    assert corrected[
        "missing_specification_count"
    ].between(0, 6).all()

    assert not np.isinf(
        corrected["torque_density"]
    ).any()

    assert corrected["selling_price"].equals(
        original["selling_price"]
    )

    print(
        f"{dataset_name} validation passed."
    )


validate_corrected_data(
    train,
    train_corrected,
    "Training"
)

validate_corrected_data(
    test,
    test_corrected,
    "Testing"
)


# ==========================================================
# 8. TRAINING MISSING VALUE COMPARISON
# ==========================================================

comparison_features = [
    "torque_nm",
    "torque_density",
    "torque_missing",
    "missing_specification_count"
]

missing_report = pd.DataFrame({

    "Feature": comparison_features,

    "Missing_Before": [
        train[feature].isna().sum()
        for feature in comparison_features
    ],

    "Missing_After": [
        train_corrected[feature].isna().sum()
        for feature in comparison_features
    ]

})

missing_report["Additional_Missing"] = (
    missing_report["Missing_After"]
    - missing_report["Missing_Before"]
)

missing_report.to_csv(
    REPORT_DIR / "physics_missing_value_comparison.csv",
    index=False
)

print("\nMISSING VALUE COMPARISON")

print(
    missing_report.to_string(index=False)
)


# ==========================================================
# 9. SAVE CORRECTED FEATURE DATASETS
# ==========================================================

train_path = (
    PROCESSED_DIR
    / "train_physics_validated_features.csv"
)

test_path = (
    PROCESSED_DIR
    / "test_physics_validated_features.csv"
)

train_corrected.to_csv(
    train_path,
    index=False
)

test_corrected.to_csv(
    test_path,
    index=False
)


# ==========================================================
# 10. PHYSICS CORRECTION SUMMARY
# ==========================================================

summary = pd.DataFrame({

    "Metric": [

        "Training Records",

        "Testing Records",

        "Total Columns",

        "Training Torque Corrections",

        "Training Torque Missing Before",

        "Training Torque Missing After",

        "Training Torque Density Missing Before",

        "Training Torque Density Missing After",

        "Training Missing Specification Records Before",

        "Training Missing Specification Records After",

        "Physics Screening Tolerance",

        "Passed Unit Tests",

        "Records Removed",

        "Target Values Modified"

    ],

    "Value": [

        len(train_corrected),

        len(test_corrected),

        train_corrected.shape[1],

        len(train_audit),

        train["torque_nm"].isna().sum(),

        train_corrected["torque_nm"].isna().sum(),

        train["torque_density"].isna().sum(),

        train_corrected["torque_density"].isna().sum(),

        (
            train["missing_specification_count"] > 0
        ).sum(),

        (
            train_corrected[
                "missing_specification_count"
            ] > 0
        ).sum(),

        POWER_TOLERANCE,

        test_report["Passed"].sum(),

        0,

        0

    ]

})

summary.to_csv(
    REPORT_DIR / "physics_correction_summary.csv",
    index=False
)

print("\nPHYSICS CORRECTION SUMMARY")

print(summary.to_string(index=False))


# ==========================================================
# 11. COMPLETION MESSAGE
# ==========================================================

print("\nCorrected datasets saved:")

print(train_path)
print(test_path)

print("\nNo vehicle records removed.")
print("No target values modified.")
print("No replacement torque values invented.")
print("No permanent imputation performed.")
print("All data integrity checks passed.")

print("\n" + "=" * 75)
print("PHASE 4.3.2 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nNEXT PHASE:")
print("REUSABLE SCIKIT-LEARN PREPROCESSING PIPELINES")
