
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 6.4: LIGHTGBM REGRESSION
# EXPERIMENT E04
# Level: MSc Data Science
# ==========================================================

import time
import json
import warnings

import numpy as np
import pandas as pd

import lightgbm

from lightgbm import LGBMRegressor

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
    build_preprocessor
)

from experiment_config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    CV_FOLDS,
    configure_target
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits
)

import random_forest_training as framework
import xgboost_training as xgb


# ==========================================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================================

EXPERIMENT_ID = "E04"

MODEL_NAME = "LightGBM"

FEATURE_CONFIGURATIONS = ["F2", "F5", "F6"]

TARGET_MODES = ["raw", "log"]

N_ESTIMATORS = 200

REPORT_DIR = PROJECT_ROOT / "reports" / "lightgbm"

FIGURE_DIR = REPORT_DIR / "figures"

BENCHMARK_DIR = (
    PROJECT_ROOT / "reports" / "baseline_research"
)

XGB_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "xgboost"
)

RF_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "random_forest"
)

GB_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "gradient_boosting"
)

MODEL_PARAMETERS = {
    "boosting_type": "gbdt",
    "objective": "regression",
    "n_estimators": N_ESTIMATORS,
    "learning_rate": 0.05,
    "max_depth": 3,
    "num_leaves": 8,
    "min_child_samples": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "importance_type": "gain",
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
    "deterministic": True,
    "force_col_wise": True,
    "zero_as_missing": False,
    "verbosity": -1
}


# ==========================================================
# 2. CONFIGURE SHARED FRAMEWORK
# ==========================================================

def configure_framework():

    framework.MODEL_NAME = MODEL_NAME
    framework.EXPERIMENT_ID = EXPERIMENT_ID

    framework.FEATURE_CONFIGURATIONS = (
        FEATURE_CONFIGURATIONS
    )

    framework.TARGET_MODES = TARGET_MODES
    framework.REPORT_DIR = REPORT_DIR
    framework.FIGURE_DIR = FIGURE_DIR
    framework.BENCHMARK_DIR = BENCHMARK_DIR

    xgb.MODEL_NAME = MODEL_NAME
    xgb.FEATURE_CONFIGURATIONS = (
        FEATURE_CONFIGURATIONS
    )

    xgb.TARGET_MODES = TARGET_MODES
    xgb.REPORT_DIR = REPORT_DIR
    xgb.FIGURE_DIR = FIGURE_DIR
    xgb.N_ESTIMATORS = N_ESTIMATORS


# ==========================================================
# 3. SOURCE INTEGRITY
# ==========================================================

def capture_source_fingerprints():

    previous = xgb.capture_source_fingerprints()

    additional_paths = [
        XGB_REPORT_DIR
        / "xgboost_model_comparison.csv",

        XGB_REPORT_DIR
        / "xgboost_oof_predictions.csv"
    ]

    records = []

    for path in additional_paths:

        assert path.exists(), (
            f"Missing source file: {path}"
        )

        records.append({
            "Source": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "SHA256": xgb.calculate_sha256(path)
        })

    return pd.concat(
        [previous, pd.DataFrame(records)],
        ignore_index=True
    )


# ==========================================================
# 4. SAFE LIGHTGBM INPUT
# ==========================================================

def prepare_lightgbm_matrix(
    matrix,
    feature_count
):

    matrix = xgb.to_dense_matrix(matrix)

    assert matrix.shape[1] == feature_count

    # Use safe feature names because original encoded
    # names can contain characters unsupported by LightGBM.

    safe_names = [
        f"feature_{index:04d}"
        for index in range(feature_count)
    ]

    return pd.DataFrame(
        matrix,
        columns=safe_names
    )


def test_input_conversion():

    original = np.array([
        [1.0, 0.0, 3.0],
        [0.0, 2.0, 0.0]
    ])

    converted = prepare_lightgbm_matrix(
        original,
        feature_count=3
    )

    assert np.array_equal(
        converted.to_numpy(),
        original
    )

    assert converted.columns.is_unique

    assert converted.columns.tolist() == [
        "feature_0000",
        "feature_0001",
        "feature_0002"
    ]

    print("LightGBM input conversion: PASSED")


# ==========================================================
# 5. GAIN IMPORTANCE NORMALIZATION
# ==========================================================

def normalize_gain_importance(values):

    values = np.asarray(values, dtype=float)

    assert np.isfinite(values).all()
    assert (values >= 0).all()

    total = values.sum()

    if total == 0:
        return np.zeros_like(values)

    return values / total


def test_gain_normalization():

    result = normalize_gain_importance(
        [10, 20, 70]
    )

    assert np.allclose(
        result,
        [0.1, 0.2, 0.7]
    )

    assert np.isclose(result.sum(), 1.0)

    assert np.array_equal(
        normalize_gain_importance([0, 0]),
        [0, 0]
    )

    print("Gain normalization test: PASSED")


# ==========================================================
# 6. LIGHTGBM CONFIGURATION EVALUATION
# ==========================================================

def evaluate_configuration(
    dataset,
    configuration,
    target_mode
):

    model_id = (
        f"{MODEL_NAME}_{configuration}_{target_mode}"
    )

    X, y = prepare_xy(
        dataset,
        configuration=configuration
    )

    splits = get_verified_cv_splits(X, y)

    fold_records = []
    importance_records = []
    learning_records = []
    warning_records = []

    oof_predictions = np.full(
        len(dataset), np.nan
    )

    oof_folds = np.zeros(
        len(dataset), dtype=int
    )

    validation_counts = np.zeros(
        len(dataset), dtype=int
    )

    print("\n" + "-" * 75)
    print("Evaluating:", model_id)
    print("-" * 75)

    for fold, (train_idx, val_idx) in enumerate(
        splits,
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        fit_start = time.perf_counter()

        # --------------------------------------------------
        # Fit preprocessing on training fold only
        # --------------------------------------------------

        preprocessor = build_preprocessor(
            configuration=configuration,
            scale=False
        )

        train_matrix = preprocessor.fit_transform(
            X_train
        )

        val_matrix = preprocessor.transform(
            X_val
        )

        original_feature_names = (
            preprocessor.get_feature_names_out()
        )

        feature_count = len(
            original_feature_names
        )

        transformed_train = prepare_lightgbm_matrix(
            train_matrix,
            feature_count
        )

        transformed_val = prepare_lightgbm_matrix(
            val_matrix,
            feature_count
        )

        assert transformed_train.columns.equals(
            transformed_val.columns
        )

        # --------------------------------------------------
        # Model construction and training
        # --------------------------------------------------

        estimator = LGBMRegressor(
            **MODEL_PARAMETERS
        )

        model = configure_target(
            estimator,
            target_mode=target_mode
        )

        with warnings.catch_warnings(
            record=True
        ) as caught:

            warnings.simplefilter("always")

            model.fit(
                transformed_train,
                y_train.to_numpy(dtype=float)
            )

        fit_time = (
            time.perf_counter() - fit_start
        )

        for warning in caught:

            warning_records.append({
                "Model_ID": model_id,
                "Fold": fold,
                "Warning_Category":
                    warning.category.__name__,
                "Warning_Message":
                    str(warning.message)
            })

        # --------------------------------------------------
        # Validation and training predictions
        # --------------------------------------------------

        prediction_start = time.perf_counter()

        predictions = np.asarray(
            model.predict(transformed_val),
            dtype=float
        )

        prediction_time = (
            time.perf_counter()
            - prediction_start
        )

        training_predictions = np.asarray(
            model.predict(transformed_train),
            dtype=float
        )

        assert np.isfinite(predictions).all()

        assert np.isfinite(
            training_predictions
        ).all()

        if target_mode == "log":
            assert (predictions > 0).all()

        validation_metrics = calculate_metrics(
            y_val,
            predictions
        )

        training_metrics = calculate_metrics(
            y_train,
            training_predictions
        )

        oof_predictions[val_idx] = predictions
        oof_folds[val_idx] = fold
        validation_counts[val_idx] += 1

        # --------------------------------------------------
        # Extract fitted LightGBM estimator
        # --------------------------------------------------

        if target_mode == "log":
            fitted_model = model.regressor_
        else:
            fitted_model = model

        booster = fitted_model.booster_

        actual_iterations = (
            booster.current_iteration()
        )

        number_of_trees = booster.num_trees()

        assert 1 <= actual_iterations <= N_ESTIMATORS

        # --------------------------------------------------
        # Gain-based feature importance
        # --------------------------------------------------

        raw_gain = booster.feature_importance(
            importance_type="gain"
        )

        importances = normalize_gain_importance(
            raw_gain
        )

        assert len(importances) == feature_count

        for feature, gain, importance in zip(
            original_feature_names,
            raw_gain,
            importances
        ):

            importance_records.append({
                "Model_ID": model_id,
                "Fold": fold,
                "Encoded_Feature": feature,
                "Raw_Gain": float(gain),
                "Importance": float(importance)
            })

        # --------------------------------------------------
        # Boosting-stage diagnostics
        # --------------------------------------------------

        for stage in range(
            1, actual_iterations + 1
        ):

            stage_train = booster.predict(
                transformed_train,
                num_iteration=stage,
                num_threads=1
            )

            stage_val = booster.predict(
                transformed_val,
                num_iteration=stage,
                num_threads=1
            )

            if target_mode == "log":

                stage_train = np.exp(stage_train)
                stage_val = np.exp(stage_val)

            assert np.isfinite(stage_train).all()
            assert np.isfinite(stage_val).all()

            train_mae = np.mean(
                np.abs(
                    y_train.to_numpy()
                    - stage_train
                )
            )

            val_mae = np.mean(
                np.abs(
                    y_val.to_numpy()
                    - stage_val
                )
            )

            learning_records.append({
                "Model_ID": model_id,
                "Feature_Configuration":
                    configuration,
                "Target_Mode": target_mode,
                "Fold": fold,
                "Boosting_Stage": stage,
                "Training_MAE_INR": train_mae,
                "Validation_MAE_INR": val_mae,
                "Generalization_Gap_INR":
                    val_mae - train_mae
            })

        assert np.allclose(
            stage_val,
            predictions,
            rtol=1e-6,
            atol=0.1
        )

        # --------------------------------------------------
        # Fold results
        # --------------------------------------------------

        fold_records.append({
            "Experiment": EXPERIMENT_ID,
            "Model_ID": model_id,
            "Model": MODEL_NAME,
            "Feature_Configuration":
                configuration,
            "Target_Mode": target_mode,
            "Fold": fold,
            "Training_Records": len(train_idx),
            "Validation_Records": len(val_idx),
            "Encoded_Features": feature_count,
            "Trees": number_of_trees,
            "Boosting_Iterations":
                actual_iterations,
            **validation_metrics,
            "Training_MAE_INR":
                training_metrics["MAE_INR"],
            "Training_R2":
                training_metrics["R2"],
            "MAE_Generalization_Gap_INR": (
                validation_metrics["MAE_INR"]
                - training_metrics["MAE_INR"]
            ),
            "Fit_Time_Seconds": fit_time,
            "Prediction_Time_Seconds":
                prediction_time,
            "Training_Warnings": len(caught)
        })

        print(
            f"Fold {fold}/{CV_FOLDS} | "
            f"MAE: "
            f"{validation_metrics['MAE_INR']:,.2f} | "
            f"R2: "
            f"{validation_metrics['R2']:.4f} | "
            f"Trees: {number_of_trees} | "
            f"Fit: {fit_time:.2f}s"
        )

    # ------------------------------------------------------
    # Complete OOF prediction report
    # ------------------------------------------------------

    assert (validation_counts == 1).all()
    assert np.isfinite(oof_predictions).all()

    actual = y.to_numpy(dtype=float)

    absolute_error = np.abs(
        actual - oof_predictions
    )

    oof_report = pd.DataFrame({
        "Training_Row_Index":
            np.arange(len(dataset)),
        "Model_ID": model_id,
        "Model": MODEL_NAME,
        "Feature_Configuration": configuration,
        "Target_Mode": target_mode,
        "Fold": oof_folds,
        "Actual_Price_INR": actual,
        "Predicted_Price_INR": oof_predictions,
        "Residual_INR":
            actual - oof_predictions,
        "Absolute_Error_INR": absolute_error,
        "Percentage_Error":
            absolute_error / actual * 100
    })

    return (
        pd.DataFrame(fold_records),
        oof_report,
        pd.DataFrame(importance_records),
        pd.DataFrame(learning_records),
        warning_records
    )


# ==========================================================
# 7. LEARNING CURVE SUMMARY
# ==========================================================

def summarize_learning_curves(learning):

    summary = learning.groupby(
        ["Model_ID", "Boosting_Stage"],
        as_index=False
    ).agg(
        Folds_Available=("Fold", "nunique"),
        Mean_Training_MAE_INR=(
            "Training_MAE_INR", "mean"
        ),
        Mean_Validation_MAE_INR=(
            "Validation_MAE_INR", "mean"
        ),
        SD_Validation_MAE_INR=(
            "Validation_MAE_INR", "std"
        ),
        Mean_Generalization_Gap_INR=(
            "Generalization_Gap_INR", "mean"
        )
    )

    # Compare stages only when all five folds
    # have reached the same boosting iteration.

    comparable = summary.loc[
        summary["Folds_Available"] == CV_FOLDS
    ].copy()

    records = []

    for model_id, group in comparable.groupby(
        "Model_ID"
    ):

        best = group.loc[
            group[
                "Mean_Validation_MAE_INR"
            ].idxmin()
        ]

        final = group.sort_values(
            "Boosting_Stage"
        ).iloc[-1]

        records.append({
            "Model_ID": model_id,
            "Diagnostic_Best_Stage":
                int(best["Boosting_Stage"]),
            "Diagnostic_Minimum_MAE_INR":
                best["Mean_Validation_MAE_INR"],
            "Final_Stage":
                int(final["Boosting_Stage"]),
            "Final_Stage_MAE_INR":
                final["Mean_Validation_MAE_INR"],
            "Final_MAE_Above_Minimum_INR": (
                final["Mean_Validation_MAE_INR"]
                - best["Mean_Validation_MAE_INR"]
            ),
            "Final_Generalization_Gap_INR":
                final["Mean_Generalization_Gap_INR"]
        })

    return comparable, pd.DataFrame(records)


# ==========================================================
# 8. COMPLETE PROJECT MODEL RANKING
# ==========================================================

def create_combined_ranking(
    summary,
    rf_summary,
    gb_summary,
    xgb_summary
):

    baseline = pd.read_csv(
        BENCHMARK_DIR
        / "unique_model_ranking.csv"
    )

    columns = [
        "Model_ID",
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Mean_R2"
    ]

    baseline = baseline[columns].copy()

    baseline["Algorithm"] = (
        baseline["Model_ID"]
        .str.rsplit("_", n=2)
        .str[0]
    )

    frames = [baseline]

    for label, data in [
        ("Random_Forest", rf_summary),
        ("Gradient_Boosting", gb_summary),
        ("XGBoost", xgb_summary),
        ("LightGBM", summary)
    ]:

        current = data[columns].copy()
        current["Algorithm"] = label

        frames.append(current)

    ranking = pd.concat(
        frames,
        ignore_index=True
    )

    assert ranking["Model_ID"].is_unique

    ranking = ranking.sort_values(
        ["Mean_MAE_INR", "Mean_RMSE_INR"]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "Rank",
        np.arange(1, len(ranking) + 1)
    )

    return ranking


# ==========================================================
# 9. VALIDATE EXPERIMENT
# ==========================================================

def validate_results(
    dataset,
    original,
    folds,
    oof,
    summary,
    segments,
    importance,
    learning,
    learning_summary,
    stage_diagnostics,
    ranking,
    paired_reports,
    integrity,
    fingerprints_before,
    fingerprints_after,
    benchmark_comparison
):

    tests = []

    def record(name, condition):

        tests.append({
            "Test": name,
            "Passed": bool(condition)
        })

    record(
        "Training record count",
        len(dataset) == 5540
    )

    record(
        "Original fingerprints verified",
        integrity["Passed"].all()
    )

    record(
        "Current source files unchanged",
        fingerprints_before.equals(
            fingerprints_after
        )
    )

    record(
        "Expected model configurations",
        len(summary) == 6
    )

    record(
        "Expected model fits",
        len(folds) == 30
    )

    record(
        "Valid tree counts",
        folds["Trees"].between(
            1, N_ESTIMATORS
        ).all()
    )

    record(
        "Expected OOF prediction count",
        len(oof) == 33240
    )

    record(
        "Unique model-row combinations",
        not oof.duplicated([
            "Model_ID",
            "Training_Row_Index"
        ]).any()
    )

    record(
        "Complete OOF coverage",
        oof.groupby("Model_ID").size()
        .eq(len(dataset)).all()
    )

    record(
        "Finite predictions",
        np.isfinite(
            oof["Predicted_Price_INR"]
        ).all()
    )

    record(
        "Positive log predictions",
        (
            oof.loc[
                oof["Target_Mode"] == "log",
                "Predicted_Price_INR"
            ] > 0
        ).all()
    )

    record(
        "Residual consistency",
        np.allclose(
            oof["Residual_INR"],
            oof["Actual_Price_INR"]
            - oof["Predicted_Price_INR"]
        )
    )

    record(
        "Mean CV and pooled MAE agreement",
        np.allclose(
            summary["Mean_MAE_INR"],
            summary["OOF_MAE_INR"]
        )
    )

    record(
        "Complete price segment coverage",
        segments.groupby("Model_ID")[
            "Records"
        ].sum().eq(len(dataset)).all()
    )

    record(
        "Finite feature importance",
        np.isfinite(
            importance["Mean_Importance"]
        ).all()
    )

    record(
        "Normalized feature importance sums",
        np.allclose(
            importance.groupby("Model_ID")[
                "Mean_Importance"
            ].sum(),
            1.0,
            atol=1e-6
        )
    )

    record(
        "Learning curve record count",
        len(learning)
        == folds["Boosting_Iterations"].sum()
    )

    record(
        "Unique learning curve records",
        not learning.duplicated([
            "Model_ID",
            "Fold",
            "Boosting_Stage"
        ]).any()
    )

    record(
        "Comparable learning stages",
        learning_summary[
            "Folds_Available"
        ].eq(CV_FOLDS).all()
    )

    record(
        "Stage diagnostics coverage",
        len(stage_diagnostics) == 6
    )

    final_stages = learning.sort_values(
        "Boosting_Stage"
    ).groupby(
        ["Model_ID", "Fold"]
    ).tail(1)

    stage_check = final_stages.merge(
        folds[[
            "Model_ID",
            "Fold",
            "MAE_INR"
        ]],
        on=["Model_ID", "Fold"],
        validate="one_to_one"
    )

    record(
        "Final stage MAE reproduction",
        len(stage_check) == 30
        and np.allclose(
            stage_check["Validation_MAE_INR"],
            stage_check["MAE_INR"],
            rtol=1e-6,
            atol=0.1
        )
    )

    for label, (paired, paired_folds) in (
        paired_reports.items()
    ):

        record(
            f"Paired {label} comparisons",
            len(paired) == 6
        )

        record(
            f"Paired {label} fold comparisons",
            len(paired_folds) == 30
        )

    record(
        "Benchmark metric comparisons",
        len(benchmark_comparison) == 60
    )

    record(
        "Complete project model ranking",
        len(ranking) == 46
        and ranking["Model_ID"].is_unique
    )

    record(
        "Dataset unchanged",
        dataset.equals(original)
    )

    report = pd.DataFrame(tests)

    report.to_csv(
        REPORT_DIR / "lightgbm_validation.csv",
        index=False
    )

    assert report["Passed"].all(), (
        "LightGBM validation failed."
    )

    return report


# ==========================================================
# 10. MAIN EXECUTION
# ==========================================================

def main():

    start = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_framework()

    print("=" * 75)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 6.4: LIGHTGBM REGRESSION")
    print("=" * 75)

    print("LightGBM version:", lightgbm.__version__)

    test_input_conversion()
    test_gain_normalization()

    integrity = framework.verify_source_manifest()

    fingerprints_before = (
        capture_source_fingerprints()
    )

    ridge_benchmark = framework.load_benchmark()

    rf_summary, rf_best, rf_predictions = (
        xgb.load_algorithm_results(
            RF_REPORT_DIR,
            "random_forest"
        )
    )

    gb_summary, gb_best, gb_predictions = (
        xgb.load_algorithm_results(
            GB_REPORT_DIR,
            "gradient_boosting"
        )
    )

    xgb_summary, xgb_best, xgb_predictions = (
        xgb.load_algorithm_results(
            XGB_REPORT_DIR,
            "xgboost"
        )
    )

    dataset = load_training_data()

    original = dataset.copy(deep=True)

    print("\nTraining records:", len(dataset))
    print("\nModel parameters:")
    print(MODEL_PARAMETERS)

    fold_frames = []
    oof_frames = []
    importance_frames = []
    learning_frames = []
    all_warnings = []

    for configuration in FEATURE_CONFIGURATIONS:

        for target_mode in TARGET_MODES:

            (
                folds,
                oof,
                importance,
                learning,
                warning_records
            ) = evaluate_configuration(
                dataset,
                configuration,
                target_mode
            )

            fold_frames.append(folds)
            oof_frames.append(oof)
            importance_frames.append(importance)
            learning_frames.append(learning)

            all_warnings.extend(warning_records)

    folds = pd.concat(
        fold_frames,
        ignore_index=True
    )

    oof = pd.concat(
        oof_frames,
        ignore_index=True
    )

    raw_importance = pd.concat(
        importance_frames,
        ignore_index=True
    )

    learning = pd.concat(
        learning_frames,
        ignore_index=True
    )

    warning_report = pd.DataFrame(
        all_warnings,
        columns=[
            "Model_ID",
            "Fold",
            "Warning_Category",
            "Warning_Message"
        ]
    )

    # ------------------------------------------------------
    # Model performance summary
    # ------------------------------------------------------

    summary = framework.summarize_models(
        folds,
        oof,
        ridge_benchmark
    )

    summary = summary.rename(columns={
        "MAE_Improvement_vs_Benchmark_Percentage":
            "MAE_Improvement_vs_Ridge_Percentage",
        "Beats_Baseline_Benchmark":
            "Beats_Ridge_Benchmark"
    })

    for label, reference in [
        ("RF", rf_best),
        ("GB", gb_best),
        ("XGB", xgb_best)
    ]:

        summary[
            f"MAE_Improvement_vs_{label}_Percentage"
        ] = (
            (
                reference["Mean_MAE_INR"]
                - summary["Mean_MAE_INR"]
            )
            / reference["Mean_MAE_INR"]
            * 100
        )

        summary[f"Beats_{label}_Benchmark"] = (
            summary["Mean_MAE_INR"]
            < reference["Mean_MAE_INR"]
        )

    target_comparison = (
        framework.compare_target_modes(
            summary,
            folds
        )
    )

    segments = framework.analyze_price_segments(
        oof
    )

    # ------------------------------------------------------
    # Paired comparisons with previous algorithms
    # ------------------------------------------------------

    ridge_paired, ridge_folds = (
        framework.compare_with_baseline(
            oof,
            ridge_benchmark
        )
    )

    ridge_folds = ridge_folds.rename(columns={
        "Random_Forest_MAE_INR":
            "LightGBM_MAE_INR"
    })

    paired_reports = {
        "Ridge": (ridge_paired, ridge_folds)
    }

    for label, best, predictions in [
        ("RF", rf_best, rf_predictions),
        ("GB", gb_best, gb_predictions),
        ("XGB", xgb_best, xgb_predictions)
    ]:

        paired, paired_folds = (
            xgb.compare_with_reference(
                oof,
                best,
                predictions
            )
        )

        paired_folds = paired_folds.rename(
            columns={
                "XGBoost_MAE_INR":
                    "LightGBM_MAE_INR"
            }
        )

        paired_reports[label] = (
            paired,
            paired_folds
        )

    # ------------------------------------------------------
    # Feature importance and learning curves
    # ------------------------------------------------------

    importance = xgb.summarize_importance(
        raw_importance
    )

    learning_summary, stage_diagnostics = (
        summarize_learning_curves(learning)
    )

    benchmark_comparison = (
        framework.create_benchmark_comparison(
            summary
        )
    )

    benchmark_comparison = (
        benchmark_comparison.rename(columns={
            "Random_Forest_Value":
                "LightGBM_Value"
        })
    )

    ranking = create_combined_ranking(
        summary,
        rf_summary,
        gb_summary,
        xgb_summary
    )

    fingerprints_after = (
        capture_source_fingerprints()
    )

    validation = validate_results(
        dataset,
        original,
        folds,
        oof,
        summary,
        segments,
        importance,
        learning,
        learning_summary,
        stage_diagnostics,
        ranking,
        paired_reports,
        integrity,
        fingerprints_before,
        fingerprints_after,
        benchmark_comparison
    )

    # ------------------------------------------------------
    # Save research reports
    # ------------------------------------------------------

    reports = {
        "lightgbm_fold_results.csv":
            folds,
        "lightgbm_oof_predictions.csv":
            oof,
        "lightgbm_model_comparison.csv":
            summary,
        "lightgbm_target_comparison.csv":
            target_comparison,
        "lightgbm_price_segment_analysis.csv":
            segments,
        "lightgbm_fold_feature_importance.csv":
            raw_importance,
        "lightgbm_feature_importance.csv":
            importance,
        "lightgbm_learning_curves.csv":
            learning,
        "lightgbm_learning_summary.csv":
            learning_summary,
        "lightgbm_stage_diagnostics.csv":
            stage_diagnostics,
        "lightgbm_benchmark_comparison.csv":
            benchmark_comparison,
        "lightgbm_training_warnings.csv":
            warning_report,
        "lightgbm_source_fingerprints.csv":
            fingerprints_before,
        "combined_model_ranking.csv":
            ranking
    }

    for label, (paired, paired_folds) in (
        paired_reports.items()
    ):

        prefix = label.lower()

        reports[
            f"lightgbm_{prefix}_comparison.csv"
        ] = paired

        reports[
            f"lightgbm_{prefix}_fold_comparison.csv"
        ] = paired_folds

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False
        )

    # ------------------------------------------------------
    # Research visualizations
    # ------------------------------------------------------

    # The existing plotting function contains
    # XGBoost-specific titles. Update those titles
    # immediately before each figure is saved.

    original_save_figure = xgb.save_figure

    def save_lightgbm_figure(fig, filename):

        for axis in fig.axes:

            axis.set_title(
                axis.get_title().replace(
                    "XGBoost",
                    "LightGBM"
                )
            )

        if filename == "15_combined_model_ranking.png":

            fig.set_size_inches(13, 17)

            for axis in fig.axes:

                axis.set_title(
                    "Complete Project Model Ranking"
                )

                axis.tick_params(
                    axis="y",
                    labelsize=8
                )

        original_save_figure(fig, filename)

    xgb.save_figure = save_lightgbm_figure

    try:

        xgb.create_figures(
            summary,
            folds,
            oof,
            segments,
            importance,
            learning_summary,
            ranking,
            rf_best,
            gb_best
        )

    finally:

        xgb.save_figure = original_save_figure

    # ------------------------------------------------------
    # Save reproducible settings
    # ------------------------------------------------------

    settings = {
        "experiment": EXPERIMENT_ID,
        "algorithm": MODEL_NAME,
        "lightgbm_version": lightgbm.__version__,
        "feature_configurations":
            FEATURE_CONFIGURATIONS,
        "target_modes": TARGET_MODES,
        "cv_folds": CV_FOLDS,
        "parameters": MODEL_PARAMETERS,
        "primary_metric": "MAE_INR",
        "dense_input": True,
        "safe_feature_names": True,
        "importance_type": "normalized gain",
        "native_categorical_features": False,
        "early_stopping_applied": False,
        "stage_analysis_is_diagnostic_only": True,
        "reserved_test_accessed": False,
        "final_model_selected": False
    }

    with (
        REPORT_DIR / "lightgbm_settings.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(settings, file, indent=4)

    # ------------------------------------------------------
    # Final experiment summary
    # ------------------------------------------------------

    best = summary.iloc[0]

    best_stage = stage_diagnostics.loc[
        stage_diagnostics["Model_ID"]
        == best["Model_ID"]
    ].iloc[0]

    best_metrics = benchmark_comparison.loc[
        benchmark_comparison["Model_ID"]
        == best["Model_ID"]
    ]

    summary_values = {
        "Experiment": EXPERIMENT_ID,
        "Algorithm": MODEL_NAME,
        "LightGBM Version": lightgbm.__version__,
        "Training Records": len(dataset),
        "Feature Configurations": 3,
        "Target Modes": 2,
        "Model Configurations": len(summary),
        "Cross Validation Folds": CV_FOLDS,
        "Total Model Fits": len(folds),
        "Total Trees Trained":
            int(folds["Trees"].sum()),
        "Total OOF Predictions": len(oof),
        "Learning Curve Records": len(learning),
        "Aggregated Learning Records":
            len(learning_summary),
        "Source Fingerprints Verified":
            int(integrity["Passed"].sum()),
        "Current Sources Fingerprinted":
            len(fingerprints_before),
        "Validation Tests Passed":
            int(validation["Passed"].sum()),
        "Best LightGBM Model":
            best["Model_ID"],
        "Best Feature Configuration":
            best["Feature_Configuration"],
        "Best Target Mode":
            best["Target_Mode"],
        "Best Mean MAE INR":
            best["Mean_MAE_INR"],
        "Best Mean RMSE INR":
            best["Mean_RMSE_INR"],
        "Best Mean R2":
            best["Mean_R2"],
        "Best OOF MAPE Percentage":
            best["OOF_MAPE_Percentage"],
        "Best Premium MAE INR":
            best["Premium_MAE_INR"],
        "Best Mean Error INR":
            best["Mean_Error_INR"],
        "Best Within 20 Percent":
            best["Within_20_Percent"],
        "Best Severe Error Percentage":
            best["Severe_Error_Percentage"],
        "Best Negative Predictions":
            int(best["Negative_Predictions"]),
        "MAE Improvement vs Ridge Percentage":
            best["MAE_Improvement_vs_Ridge_Percentage"],
        "MAE Improvement vs RF Percentage":
            best["MAE_Improvement_vs_RF_Percentage"],
        "MAE Improvement vs GB Percentage":
            best["MAE_Improvement_vs_GB_Percentage"],
        "MAE Improvement vs XGB Percentage":
            best["MAE_Improvement_vs_XGB_Percentage"],
        "Beats Ridge Benchmark":
            bool(best["Beats_Ridge_Benchmark"]),
        "Beats Random Forest Benchmark":
            bool(best["Beats_RF_Benchmark"]),
        "Beats Gradient Boosting Benchmark":
            bool(best["Beats_GB_Benchmark"]),
        "Beats XGBoost Benchmark":
            bool(best["Beats_XGB_Benchmark"]),
        "Ridge Benchmark Metrics Improved":
            int(best_metrics["Status"].eq(
                "Improved"
            ).sum()),
        "Ridge Benchmark Metrics Equal":
            int(best_metrics["Status"].eq(
                "Equal"
            ).sum()),
        "Ridge Benchmark Metrics Worse":
            int(best_metrics["Status"].eq(
                "Worse"
            ).sum()),
        "Diagnostic Best Boosting Stage":
            int(best_stage["Diagnostic_Best_Stage"]),
        "Diagnostic Minimum MAE INR":
            best_stage["Diagnostic_Minimum_MAE_INR"],
        "Final Comparable Boosting Stage":
            int(best_stage["Final_Stage"]),
        "Complete Models Compared":
            len(ranking),
        "Current Overall MAE Leader":
            ranking.iloc[0]["Model_ID"],
        "Training Warnings":
            len(warning_report),
        "Research Figures Generated":
            len(list(FIGURE_DIR.glob("*.png"))),
        "Dense Input Applied": True,
        "Early Stopping Applied": False,
        "Dataset Modified": False,
        "Reserved Test Dataset Accessed": False,
        "Final Model Selected": False,
        "Production Model Saved": False,
        "Total Runtime Seconds":
            time.perf_counter() - start
    }

    experiment_summary = pd.DataFrame(
        list(summary_values.items()),
        columns=["Metric", "Value"]
    )

    experiment_summary.to_csv(
        REPORT_DIR
        / "lightgbm_experiment_summary.csv",
        index=False
    )

    print("\nLIGHTGBM MODEL COMPARISON")

    print(
        summary[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2"
        ]].round(4).to_string(index=False)
    )

    print("\nTOP 15 PROJECT MODELS")

    print(
        ranking.head(15)
        .round(4)
        .to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")

    print(
        experiment_summary.to_string(index=False)
    )

    print("\nReports saved to:", REPORT_DIR)

    print("\n" + "=" * 75)
    print("PHASE 6.4 COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nNEXT PHASE:")
    print("PHASE 6.5: CATBOOST REGRESSION")


if __name__ == "__main__":

    main()
