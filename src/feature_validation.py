
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 4.5: FEATURE VALIDATION AND LEAKAGE PREVENTION
# Level: MSc Data Science
# ==========================================================

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.model_selection import train_test_split

from preprocessing_pipeline import (
    FEATURE_CONFIGURATIONS,
    TARGET_COLUMN,
    RANDOM_STATE,
    REPORT_DIR,
    build_preprocessor,
    build_model_pipeline,
    get_feature_columns,
    load_training_data,
    prepare_xy,
    validate_matrix
)


# ==========================================================
# 1. VALIDATION CONFIGURATION
# ==========================================================

CV_FOLDS = 5

FORBIDDEN_FEATURES = {
    "selling_price",
    "log_selling_price",
    "predicted_price",
    "price_residual",
    "price_per_km",
    "price_per_year",
    "name_parse_status"
}


# ==========================================================
# 2. FEATURE SCHEMA VALIDATION
# ==========================================================

def validate_feature_schema(dataset):

    records = []

    for configuration in FEATURE_CONFIGURATIONS:

        columns = get_feature_columns(configuration)

        missing = set(columns) - set(dataset.columns)

        forbidden = set(columns) & FORBIDDEN_FEATURES

        assert not missing, (
            f"Missing columns: {missing}"
        )

        assert not forbidden, (
            f"Forbidden features: {forbidden}"
        )

        assert len(columns) == len(set(columns))

        X, y = prepare_xy(dataset, configuration)

        assert TARGET_COLUMN not in X.columns
        assert len(X) == len(y)
        assert X.index.equals(y.index)

        records.append({
            "Configuration": configuration,
            "Input_Features": len(columns),
            "Missing_Columns": len(missing),
            "Forbidden_Features": len(forbidden),
            "Duplicate_Columns": 0,
            "Target_Excluded": True,
            "Schema_Passed": True
        })

    return pd.DataFrame(records)


# ==========================================================
# 3. TRAINING-ONLY IMPUTATION TEST
# ==========================================================

def test_imputation_isolation(train, validation):

    X_train, _ = prepare_xy(train, "F5")
    X_validation, _ = prepare_xy(validation, "F5")

    X_train = X_train.copy()
    X_validation = X_validation.copy()

    # Controlled synthetic modification.
    # Original dataset remains unchanged.

    X_train["max_power_bhp"] = 100.0
    X_validation["max_power_bhp"] = 10000.0

    X_train.loc[
        X_train.index[0],
        "max_power_bhp"
    ] = np.nan

    preprocessor = build_preprocessor("F5")

    preprocessor.fit(X_train)

    numerical_pipeline = (
        preprocessor.named_transformers_["numerical"]
    )

    imputer = numerical_pipeline.named_steps["imputer"]

    scaler = numerical_pipeline.named_steps["scaler"]

    numerical_columns = (
        FEATURE_CONFIGURATIONS["F5"]["numerical"]
    )

    position = numerical_columns.index(
        "max_power_bhp"
    )

    learned_median = float(
        imputer.statistics_[position]
    )

    learned_mean = float(
        scaler.mean_[position]
    )

    assert np.isclose(learned_median, 100.0)
    assert np.isclose(learned_mean, 100.0)

    statistics_before = imputer.statistics_.copy()

    scaling_before = scaler.mean_.copy()

    transformed = preprocessor.transform(
        X_validation
    )

    validate_matrix(transformed)

    assert np.array_equal(
        statistics_before,
        imputer.statistics_,
        equal_nan=True
    )

    assert np.array_equal(
        scaling_before,
        scaler.mean_,
        equal_nan=True
    )

    return [
        {
            "Test": "Training-only numerical median",
            "Expected": 100.0,
            "Observed": learned_median,
            "Passed": True
        },
        {
            "Test": "Training-only scaling mean",
            "Expected": 100.0,
            "Observed": learned_mean,
            "Passed": True
        },
        {
            "Test": "Transform does not refit imputer",
            "Expected": True,
            "Observed": True,
            "Passed": True
        },
        {
            "Test": "Transform does not refit scaler",
            "Expected": True,
            "Observed": True,
            "Passed": True
        }
    ]


# ==========================================================
# 4. CATEGORICAL LEAKAGE TEST
# ==========================================================

def test_category_isolation(train, validation):

    X_train, _ = prepare_xy(train, "F5")
    X_validation, _ = prepare_xy(validation, "F5")

    X_train = X_train.copy()
    X_validation = X_validation.copy()

    unseen_brand = "__VALIDATION_ONLY_BRAND__"
    unseen_model = "__VALIDATION_ONLY_MODEL__"

    X_validation["brand"] = unseen_brand
    X_validation["brand_model"] = unseen_model

    preprocessor = build_preprocessor("F5")

    preprocessor.fit(X_train)

    brand_encoder = (
        preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    model_encoder = (
        preprocessor
        .named_transformers_["high_cardinality"]
        .named_steps["encoder"]
    )

    brand_position = (
        FEATURE_CONFIGURATIONS["F5"]["categorical"]
        .index("brand")
    )

    assert unseen_brand not in (
        brand_encoder.categories_[brand_position]
    )

    assert unseen_model not in (
        model_encoder.categories_[0]
    )

    categories_before = [
        values.copy()
        for values in model_encoder.categories_
    ]

    transformed = preprocessor.transform(
        X_validation
    )

    validate_matrix(transformed)

    for before, after in zip(
        categories_before,
        model_encoder.categories_
    ):
        assert np.array_equal(before, after)

    return [
        {
            "Test": "Validation-only brand excluded",
            "Expected": True,
            "Observed": True,
            "Passed": True
        },
        {
            "Test": "Validation-only model excluded",
            "Expected": True,
            "Observed": True,
            "Passed": True
        },
        {
            "Test": "Unseen categories transformed",
            "Expected": True,
            "Observed": True,
            "Passed": True
        },
        {
            "Test": "Category vocabulary unchanged",
            "Expected": True,
            "Observed": True,
            "Passed": True
        }
    ]


# ==========================================================
# 5. MILEAGE LEAKAGE TEST
# ==========================================================

def test_mileage_isolation(train, validation):

    X_train, _ = prepare_xy(train, "F5")
    X_validation, _ = prepare_xy(validation, "F5")

    X_train = X_train.copy()
    X_validation = X_validation.copy()

    # Force controlled training medians.

    liquid_train = (
        X_train["mileage_kmpl_applicable"] == 1
    )

    gas_train = (
        X_train["mileage_kmkg_applicable"] == 1
    )

    assert liquid_train.any()
    assert gas_train.any()

    X_train.loc[
        liquid_train,
        "mileage_kmpl"
    ] = 20.0

    X_train.loc[
        gas_train,
        "mileage_kmkg"
    ] = 25.0

    liquid_validation = (
        X_validation["mileage_kmpl_applicable"] == 1
    )

    gas_validation = (
        X_validation["mileage_kmkg_applicable"] == 1
    )

    X_validation.loc[
        liquid_validation,
        "mileage_kmpl"
    ] = 1000.0

    X_validation.loc[
        gas_validation,
        "mileage_kmkg"
    ] = 2000.0

    preprocessor = build_preprocessor("F5")

    preprocessor.fit(X_train)

    mileage_transformer = (
        preprocessor.named_transformers_["mileage"]
    )

    expected_medians = np.array([20.0, 25.0])

    assert np.allclose(
        mileage_transformer.medians_,
        expected_medians
    )

    transformed = preprocessor.transform(
        X_validation
    )

    validate_matrix(transformed)

    assert np.allclose(
        mileage_transformer.medians_,
        expected_medians
    )

    return [
        {
            "Test": "Liquid mileage training isolation",
            "Expected": 20.0,
            "Observed": mileage_transformer.medians_[0],
            "Passed": True
        },
        {
            "Test": "Gas mileage training isolation",
            "Expected": 25.0,
            "Observed": mileage_transformer.medians_[1],
            "Passed": True
        }
    ]


# ==========================================================
# 6. TARGET INDEPENDENCE TEST
# ==========================================================

def test_target_independence(dataset):

    modified = dataset.copy()

    modified[TARGET_COLUMN] = (
        modified[TARGET_COLUMN] * 100
    )

    records = []

    for configuration in FEATURE_CONFIGURATIONS:

        X_original, y_original = prepare_xy(
            dataset,
            configuration
        )

        X_modified, y_modified = prepare_xy(
            modified,
            configuration
        )

        pd.testing.assert_frame_equal(
            X_original,
            X_modified
        )

        assert not y_original.equals(y_modified)

        records.append({
            "Configuration": configuration,
            "Predictors_Unchanged": True,
            "Target_Changed": True,
            "Passed": True
        })

    return pd.DataFrame(records)


# ==========================================================
# 7. NUMERICAL REDUNDANCY AUDIT
# ==========================================================

def audit_numerical_redundancy(dataset):

    records = []

    for configuration, config in (
        FEATURE_CONFIGURATIONS.items()
    ):

        numerical = config["numerical"]

        correlation = dataset[numerical].corr()

        for i, first in enumerate(numerical):

            for second in numerical[i + 1:]:

                value = correlation.loc[
                    first,
                    second
                ]

                if pd.notna(value) and abs(value) >= 0.80:

                    records.append({
                        "Configuration": configuration,
                        "Feature_1": first,
                        "Feature_2": second,
                        "Pearson_Correlation": value,
                        "Absolute_Correlation": abs(value),
                        "Exact_Linear_Redundancy": bool(
                            np.isclose(
                                abs(value),
                                1.0,
                                atol=1e-10,
                                rtol=0
                            )
                        )
                    })

    columns = [
        "Configuration",
        "Feature_1",
        "Feature_2",
        "Pearson_Correlation",
        "Absolute_Correlation",
        "Exact_Linear_Redundancy"
    ]

    report = pd.DataFrame(
        records,
        columns=columns
    )

    return report.sort_values(
        ["Configuration", "Absolute_Correlation"],
        ascending=[True, False]
    )


# ==========================================================
# 8. CROSS-VALIDATION INTEGRATION TEST
# ==========================================================

def validate_cross_validation(dataset):

    X, y = prepare_xy(dataset, "F5")

    pipeline = build_model_pipeline(
        estimator=Ridge(
            alpha=10.0,
            solver="lsqr"
        ),
        configuration="F5",
        scale=True
    )

    cloned_pipeline = clone(pipeline)

    assert cloned_pipeline is not pipeline

    cv = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(cv.split(X, y))

    # Every training record must appear exactly once
    # in a validation fold.

    validation_counts = np.zeros(
        len(X),
        dtype=int
    )

    for train_index, validation_index in splits:

        assert not np.intersect1d(
            train_index,
            validation_index
        ).size

        validation_counts[validation_index] += 1

    assert np.all(validation_counts == 1)

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=splits,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        return_estimator=True,
        error_score="raise",
        n_jobs=1
    )

    records = []

    for fold, (train_index, validation_index) in (
        enumerate(splits, start=1)
    ):

        fitted_pipeline = (
            results["estimator"][fold - 1]
        )

        fitted_preprocessor = (
            fitted_pipeline.named_steps["preprocessor"]
        )

        mileage_transformer = (
            fitted_preprocessor
            .named_transformers_["mileage"]
        )

        fold_training = X.iloc[train_index]

        expected_medians = []

        for feature, applicable_feature in [
            (
                "mileage_kmpl",
                "mileage_kmpl_applicable"
            ),
            (
                "mileage_kmkg",
                "mileage_kmkg_applicable"
            )
        ]:

            values = fold_training.loc[
                fold_training[applicable_feature] == 1,
                feature
            ]

            values = values[
                np.isfinite(values) & (values > 0)
            ]

            expected_medians.append(
                float(values.median())
                if len(values) else 0.0
            )

        assert np.allclose(
            mileage_transformer.medians_,
            expected_medians
        )

        predictions = fitted_pipeline.predict(
            X.iloc[validation_index]
        )

        assert np.isfinite(predictions).all()

        records.append({
            "Fold": fold,
            "Training_Records": len(train_index),
            "Validation_Records": len(validation_index),
            "MAE_INR": -results["test_MAE"][fold - 1],
            "RMSE_INR": -results["test_RMSE"][fold - 1],
            "R2": results["test_R2"][fold - 1],
            "Mileage_KMPL_Median":
                mileage_transformer.medians_[0],
            "Mileage_KMKG_Median":
                mileage_transformer.medians_[1],
            "Fold_Median_Validation": True,
            "Finite_Predictions": True,
            "Negative_Predictions": int(
                (predictions < 0).sum()
            ),
            "Fit_Time_Seconds":
                results["fit_time"][fold - 1]
        })

    # The original pipeline must remain unfitted.
    # cross_validate should fit independent clones.

    assert not hasattr(
        pipeline.named_steps["model"],
        "coef_"
    )

    report = pd.DataFrame(records)

    assert np.isfinite(
        report[["MAE_INR", "RMSE_INR", "R2"]]
    ).all().all()

    return report


# ==========================================================
# 9. MODEL SERIALIZATION TEST
# ==========================================================

def test_serialization(train, validation):

    X_train, y_train = prepare_xy(train, "F5")

    X_validation, _ = prepare_xy(validation, "F5")

    pipeline = build_model_pipeline(
        estimator=Ridge(
            alpha=10.0,
            solver="lsqr"
        ),
        configuration="F5",
        scale=True
    )

    pipeline.fit(X_train, y_train)

    sample = X_validation.head(25)

    predictions_before = pipeline.predict(sample)

    # Temporary artifact only.
    # This is not the final production model.

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "pipeline_test.joblib"

        joblib.dump(pipeline, path)

        restored_pipeline = joblib.load(path)

        predictions_after = restored_pipeline.predict(
            sample
        )

        artifact_size = path.stat().st_size

    assert np.isfinite(predictions_after).all()

    assert np.allclose(
        predictions_before,
        predictions_after,
        rtol=1e-10,
        atol=1e-8
    )

    maximum_difference = float(
        np.max(
            np.abs(
                predictions_before - predictions_after
            )
        )
    )

    return pd.DataFrame([{
        "Test": "Pipeline serialization",
        "Predictions_Compared": len(sample),
        "Maximum_Prediction_Difference":
            maximum_difference,
        "Temporary_Artifact_Bytes": artifact_size,
        "Passed": True
    }])


# ==========================================================
# 10. MAIN EXECUTION
# ==========================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("PHASE 4.5: FEATURE VALIDATION")
    print("AND DATA LEAKAGE PREVENTION")
    print("=" * 75)

    dataset = load_training_data()

    original_dataset = dataset.copy(deep=True)

    print("\nTraining dataset:", dataset.shape)
    print("Reserved test dataset not loaded.")

    development_train, development_validation = (
        train_test_split(
            dataset,
            test_size=0.20,
            random_state=RANDOM_STATE
        )
    )

    # ------------------------------------------------------
    # A. Feature schema
    # ------------------------------------------------------

    print("\n1. FEATURE SCHEMA VALIDATION")

    schema_report = validate_feature_schema(dataset)

    print(schema_report.to_string(index=False))

    schema_report.to_csv(
        REPORT_DIR / "feature_schema_validation.csv",
        index=False
    )

    # ------------------------------------------------------
    # B. Leakage isolation
    # ------------------------------------------------------

    print("\n2. DATA LEAKAGE ISOLATION TESTS")

    leakage_tests = []

    leakage_tests.extend(
        test_imputation_isolation(
            development_train,
            development_validation
        )
    )

    leakage_tests.extend(
        test_category_isolation(
            development_train,
            development_validation
        )
    )

    leakage_tests.extend(
        test_mileage_isolation(
            development_train,
            development_validation
        )
    )

    leakage_report = pd.DataFrame(leakage_tests)

    assert leakage_report["Passed"].all()

    print(leakage_report.to_string(index=False))

    leakage_report.to_csv(
        REPORT_DIR / "data_leakage_validation.csv",
        index=False
    )

    # ------------------------------------------------------
    # C. Target independence
    # ------------------------------------------------------

    print("\n3. TARGET INDEPENDENCE TEST")

    target_report = test_target_independence(
        dataset
    )

    print(target_report.to_string(index=False))

    target_report.to_csv(
        REPORT_DIR / "target_independence_tests.csv",
        index=False
    )

    # ------------------------------------------------------
    # D. Numerical redundancy
    # ------------------------------------------------------

    print("\n4. NUMERICAL REDUNDANCY AUDIT")

    redundancy_report = (
        audit_numerical_redundancy(dataset)
    )

    print(
        redundancy_report.round(4)
        .to_string(index=False)
    )

    redundancy_report.to_csv(
        REPORT_DIR / "final_feature_redundancy.csv",
        index=False
    )

    # ------------------------------------------------------
    # E. Cross-validation integration
    # ------------------------------------------------------

    print("\n5. CROSS-VALIDATION INTEGRATION TEST")

    cv_report = validate_cross_validation(
        dataset
    )

    print(
        cv_report.round(4)
        .to_string(index=False)
    )

    cv_report.to_csv(
        REPORT_DIR / "pipeline_cv_validation.csv",
        index=False
    )

    cv_summary = pd.DataFrame([
        {
            "Metric": metric,
            "Mean": cv_report[metric].mean(),
            "Standard_Deviation":
                cv_report[metric].std(ddof=1)
        }
        for metric in [
            "MAE_INR",
            "RMSE_INR",
            "R2"
        ]
    ])

    cv_summary.to_csv(
        REPORT_DIR / "pipeline_cv_summary.csv",
        index=False
    )

    print("\nPRELIMINARY RIDGE INTEGRATION RESULTS")

    print(
        cv_summary.round(4)
        .to_string(index=False)
    )

    # ------------------------------------------------------
    # F. Serialization
    # ------------------------------------------------------

    print("\n6. MODEL SERIALIZATION TEST")

    serialization_report = test_serialization(
        development_train,
        development_validation
    )

    print(
        serialization_report
        .to_string(index=False)
    )

    serialization_report.to_csv(
        REPORT_DIR / "pipeline_serialization_test.csv",
        index=False
    )

    # ------------------------------------------------------
    # G. Dataset integrity
    # ------------------------------------------------------

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    # ------------------------------------------------------
    # H. Final summary
    # ------------------------------------------------------

    summary = pd.DataFrame({

        "Metric": [
            "Training Records",
            "Feature Configurations Validated",
            "Leakage Isolation Tests Passed",
            "Target Independence Tests Passed",
            "Cross Validation Folds Passed",
            "Serialization Tests Passed",
            "High Correlation Feature Pairs",
            "Exact Pairwise Redundancies",
            "Negative CV Predictions",
            "Dataset Modified",
            "Reserved Test Dataset Accessed",
            "Final Production Model Saved"
        ],

        "Value": [
            len(dataset),
            len(schema_report),
            int(leakage_report["Passed"].sum()),
            int(target_report["Passed"].sum()),
            len(cv_report),
            int(serialization_report["Passed"].sum()),
            len(redundancy_report),
            int(
                redundancy_report[
                    "Exact_Linear_Redundancy"
                ].sum()
            ),
            int(cv_report["Negative_Predictions"].sum()),
            False,
            False,
            False
        ]

    })

    summary.to_csv(
        REPORT_DIR / "feature_validation_summary.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("FINAL FEATURE VALIDATION SUMMARY")
    print("=" * 75)

    print(summary.to_string(index=False))

    print("\nOriginal dataset preserved.")
    print("All leakage isolation tests passed.")
    print("Cross-validation integration passed.")
    print("Serialization validation passed.")
    print("Reserved test dataset not accessed.")

    print("\n" + "=" * 75)
    print("PHASE 4.5 COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nNEXT PHASE:")
    print("EXPERIMENT DESIGN AND RESEARCH METHODOLOGY")


# ==========================================================
# 11. SCRIPT ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
