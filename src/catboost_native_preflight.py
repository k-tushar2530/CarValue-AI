
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 7.1H - Native CatBoost Preflight Verification
"""

from pathlib import Path
import inspect
import sys

import numpy as np
import pandas as pd
import sklearn
import catboost

from catboost import CatBoostRegressor

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
    get_feature_columns
)

from baseline_training import get_verified_cv_splits

from catboost_native_training import (
    NativeCatBoostPreprocessor
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = PROJECT_ROOT / "reports"

OPTIMIZATION_DIR = REPORT_DIR / "optimization"

RANDOM_STATE = 42

checks = []


def check(name, condition):

    passed = bool(condition)

    checks.append({
        "Test": name,
        "Passed": passed
    })

    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if not passed:
        raise AssertionError(name)


def main():

    print("=" * 80)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 7.1H: NATIVE CATBOOST PREFLIGHT")
    print("=" * 80)

    # ========================================================
    # 1. ENVIRONMENT VERIFICATION
    # ========================================================

    print("\n1. ENVIRONMENT")

    print("Python:", sys.version)
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)
    print("Scikit-learn:", sklearn.__version__)
    print("CatBoost:", catboost.__version__)

    # ========================================================
    # 2. DATASET VERIFICATION
    # ========================================================

    print("\n2. TRAINING DATASET")

    dataset = load_training_data()

    X, y = prepare_xy(
        dataset,
        configuration="F6"
    )

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    print("Training shape:", X.shape)

    check(
        "Expected training records",
        len(X) == 5540
    )

    check(
        "Expected F6 input features",
        X.shape[1] == 29
    )

    check(
        "Target excluded from features",
        "selling_price" not in X.columns
    )

    check(
        "Finite target values",
        np.isfinite(y.to_numpy()).all()
    )

    check(
        "Positive target values",
        (y > 0).all()
    )

    print("\nF6 feature columns:")

    for index, feature in enumerate(
        get_feature_columns("F6"),
        start=1
    ):
        print(f"{index:02d}. {feature}")

    # ========================================================
    # 3. VERIFIED CROSS-VALIDATION
    # ========================================================

    print("\n3. CROSS-VALIDATION")

    splits = list(
        get_verified_cv_splits(X, y)
    )

    check(
        "Five verified outer folds",
        len(splits) == 5
    )

    assignments = np.zeros(len(X), dtype=int)

    for fold, (train_idx, valid_idx) in enumerate(
        splits,
        start=1
    ):

        check(
            f"Fold {fold}: no train-validation overlap",
            len(
                np.intersect1d(train_idx, valid_idx)
            ) == 0
        )

        check(
            f"Fold {fold}: unique validation assignment",
            (assignments[valid_idx] == 0).all()
        )

        assignments[valid_idx] = fold

    check(
        "Complete validation coverage",
        (assignments > 0).all()
    )

    # ========================================================
    # 4. NATIVE PREPROCESSOR VERIFICATION
    # ========================================================

    print("\n4. NATIVE CATBOOST PREPROCESSOR")

    print(
        "Constructor:",
        inspect.signature(NativeCatBoostPreprocessor)
    )

    train_idx, valid_idx = splits[0]

    X_train = X.iloc[train_idx].copy()
    X_valid = X.iloc[valid_idx].copy()

    y_train = y.iloc[train_idx].copy()

    preprocessor = NativeCatBoostPreprocessor(
        configuration="F6"
    )

    preprocessor.fit(X_train)

    train_transformed = preprocessor.transform(X_train)
    valid_transformed = preprocessor.transform(X_valid)

    check(
        "Native training output is a DataFrame",
        isinstance(train_transformed, pd.DataFrame)
    )

    check(
        "Native validation output is a DataFrame",
        isinstance(valid_transformed, pd.DataFrame)
    )

    check(
        "Training rows preserved",
        len(train_transformed) == len(X_train)
    )

    check(
        "Validation rows preserved",
        len(valid_transformed) == len(X_valid)
    )

    check(
        "Consistent transformed feature order",
        train_transformed.columns.tolist()
        == valid_transformed.columns.tolist()
    )

    check(
        "Training index preserved",
        train_transformed.index.equals(X_train.index)
    )

    check(
        "Validation index preserved",
        valid_transformed.index.equals(X_valid.index)
    )

    categorical_columns = (
        train_transformed.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()
    )

    numerical_columns = [
        column
        for column in train_transformed.columns
        if column not in categorical_columns
    ]

    print("\nTransformed training shape:",
          train_transformed.shape)

    print("Transformed validation shape:",
          valid_transformed.shape)

    print("\nCategorical columns:")

    for column in categorical_columns:
        print(
            column,
            "| Unique:",
            train_transformed[column].nunique()
        )

    print("\nNumerical columns:")

    for column in numerical_columns:
        print(column)

    check(
        "Native categorical features available",
        len(categorical_columns) > 0
    )

    check(
        "Categorical missing values handled",
        not train_transformed[
            categorical_columns
        ].isna().any().any()
    )

    check(
        "Validation categorical missing values handled",
        not valid_transformed[
            categorical_columns
        ].isna().any().any()
    )

    check(
        "Finite numerical training features",
        np.isfinite(
            train_transformed[
                numerical_columns
            ].to_numpy(dtype=float)
        ).all()
    )

    check(
        "Finite numerical validation features",
        np.isfinite(
            valid_transformed[
                numerical_columns
            ].to_numpy(dtype=float)
        ).all()
    )

    # ========================================================
    # 5. CATBOOST BASELINE SMOKE TEST
    # ========================================================

    print("\n5. CATBOOST BASELINE SMOKE TEST")

    baseline_parameters = {
        "iterations": 10,
        "learning_rate": 0.05,
        "depth": 3,
        "loss_function": "RMSE",
        "l2_leaf_reg": 3,
        "random_seed": RANDOM_STATE,
        "thread_count": 1,
        "task_type": "CPU",
        "grow_policy": "SymmetricTree",
        "boosting_type": "Plain",
        "allow_writing_files": False,
        "verbose": False
    }

    baseline_model = CatBoostRegressor(
        **baseline_parameters
    )

    baseline_model.fit(
        train_transformed,
        np.log(y_train.to_numpy()),
        cat_features=categorical_columns
    )

    predictions = np.exp(
        baseline_model.predict(valid_transformed)
    )

    check(
        "Baseline smoke test prediction count",
        len(predictions) == len(valid_idx)
    )

    check(
        "Baseline smoke test finite predictions",
        np.isfinite(predictions).all()
    )

    check(
        "Baseline smoke test positive predictions",
        (predictions > 0).all()
    )

    fitted_parameters = baseline_model.get_all_params()

    print("\nResolved baseline CatBoost parameters:")

    for parameter in [
        "bootstrap_type",
        "bagging_temperature",
        "subsample",
        "random_strength",
        "one_hot_max_size",
        "boosting_type",
        "grow_policy"
    ]:

        print(
            parameter,
            ":",
            fitted_parameters.get(
                parameter,
                "Not specified"
            )
        )

    # ========================================================
    # 6. BAYESIAN BOOTSTRAP COMPATIBILITY
    # ========================================================

    print("\n6. BAYESIAN BOOTSTRAP SMOKE TEST")

    test_parameters = baseline_parameters.copy()

    test_parameters.update({
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.5,
        "random_strength": 1.0,
        "one_hot_max_size": 5,
        "depth": 4,
        "l2_leaf_reg": 5
    })

    test_model = CatBoostRegressor(
        **test_parameters
    )

    test_model.fit(
        train_transformed,
        np.log(y_train.to_numpy()),
        cat_features=categorical_columns
    )

    test_predictions = np.exp(
        test_model.predict(valid_transformed)
    )

    check(
        "Bayesian bootstrap training successful",
        test_model.is_fitted()
    )

    check(
        "Bayesian bootstrap finite predictions",
        np.isfinite(test_predictions).all()
    )

    check(
        "Bayesian bootstrap positive predictions",
        (test_predictions > 0).all()
    )

    print(
        "Resolved bootstrap type:",
        test_model.get_all_params().get(
            "bootstrap_type"
        )
    )

    # ========================================================
    # 7. ORIGINAL CATBOOST BENCHMARKS
    # ========================================================

    print("\n7. ORIGINAL CATBOOST BENCHMARKS")

    ranking_path = (
        REPORT_DIR
        / "ensemble_research"
        / "complete_model_ranking.csv"
    )

    ranking = pd.read_csv(ranking_path)

    catboost_rows = ranking.loc[
        ranking["Model_ID"].str.contains(
            "CatBoost",
            case=False,
            na=False
        )
        & ranking["Feature_Configuration"].eq("F6")
        & ranking["Target_Mode"].eq("log")
    ]

    print(
        catboost_rows[[
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2"
        ]].to_string(index=False)
    )

    check(
        "Two original CatBoost benchmarks available",
        len(catboost_rows) == 2
    )

    # ========================================================
    # 8. OPTIMIZED MODEL SOURCE VERIFICATION
    # ========================================================

    print("\n8. PREVIOUS OPTIMIZED MODEL SOURCES")

    sources = {
        "ridge": 77134.90478663542,
        "random_forest": 78082.22646279757,
        "gradient_boosting": 74244.79012628451,
        "xgboost": 74849.44940207581,
        "lightgbm": 75445.50137233321,
        "gradient_boosting_raw_f5": 76528.49544349557,
        "gradient_boosting_raw_f2": 77201.11996098685
    }

    for model, expected_mae in sources.items():

        path = (
            OPTIMIZATION_DIR
            / model
            / "optimized_oof_predictions.csv"
        )

        check(
            f"{model}: source exists",
            path.is_file()
        )

        frame = pd.read_csv(path)

        frame = frame.sort_values(
            "Training_Row_Index"
        ).reset_index(drop=True)

        check(
            f"{model}: complete OOF predictions",
            len(frame) == 5540
        )

        check(
            f"{model}: row alignment",
            np.array_equal(
                frame["Training_Row_Index"].to_numpy(),
                np.arange(5540)
            )
        )

        check(
            f"{model}: target alignment",
            np.allclose(
                frame["Actual_Price_INR"],
                y.to_numpy()
            )
        )

        check(
            f"{model}: fold alignment",
            np.array_equal(
                frame["Fold"].to_numpy(),
                assignments
            )
        )

        check(
            f"{model}: finite predictions",
            np.isfinite(
                frame["Predicted_Price_INR"]
            ).all()
        )

        mae = np.abs(
            frame["Actual_Price_INR"]
            - frame["Predicted_Price_INR"]
        ).mean()

        check(
            f"{model}: benchmark MAE reproduced",
            np.isclose(
                mae,
                expected_mae,
                atol=0.01,
                rtol=0
            )
        )

        print(f"Verified MAE: INR {mae:,.2f}")

    # ========================================================
    # 9. PREPROCESSOR SOURCE INSPECTION
    # ========================================================

    print("\n9. EXISTING PREPROCESSOR IMPLEMENTATION")

    print(
        inspect.getsource(
            NativeCatBoostPreprocessor
        )
    )

    # ========================================================
    # 10. FINAL SUMMARY
    # ========================================================

    validation = pd.DataFrame(checks)

    print("\n" + "=" * 80)
    print("PREFLIGHT VALIDATION SUMMARY")
    print("=" * 80)

    print(validation.to_string(index=False))

    print("\nTotal checks:", len(validation))

    print(
        "Passed:",
        int(validation["Passed"].sum())
    )

    print(
        "Failed:",
        int((~validation["Passed"]).sum())
    )

    print("Full optimization performed: False")
    print("Reserved test dataset accessed: False")
    print("Production model saved: False")

    print("\nNATIVE CATBOOST PREFLIGHT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
