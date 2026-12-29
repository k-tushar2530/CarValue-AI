
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 6.2: GRADIENT BOOSTING REGRESSION
# EXPERIMENT E04
# Level: MSc Data Science
# ==========================================================

import time
import json
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy
)

from experiment_config import (
    PROJECT_ROOT,
    CV_FOLDS,
    get_ensemble_models,
    build_experiment_pipeline
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits
)

# Reuse the previously validated experimental framework.
import random_forest_training as framework


# ==========================================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================================

EXPERIMENT_ID = "E04"

MODEL_NAME = "Gradient_Boosting"

FEATURE_CONFIGURATIONS = ["F2", "F5", "F6"]

TARGET_MODES = ["raw", "log"]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "gradient_boosting"
)

FIGURE_DIR = REPORT_DIR / "figures"

RF_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "random_forest"
)

BENCHMARK_DIR = (
    PROJECT_ROOT / "reports" / "baseline_research"
)

DPI = 300

EXPECTED_ESTIMATORS = 200


# ==========================================================
# 2. CONFIGURE REUSABLE FRAMEWORK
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


# ==========================================================
# 3. GRADIENT BOOSTING MODEL TRAINING
# ==========================================================

def evaluate_configuration(
    dataset,
    model_definition,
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

    pipeline = build_experiment_pipeline(

        model_definition=model_definition,

        feature_configuration=configuration,

        target_mode=target_mode

    )

    fold_records = []

    warning_records = []

    importance_records = []

    learning_records = []

    oof_predictions = np.full(
        len(dataset),
        np.nan
    )

    oof_folds = np.zeros(
        len(dataset),
        dtype=int
    )

    validation_counts = np.zeros(
        len(dataset),
        dtype=int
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

        fitted_pipeline = clone(pipeline)

        fit_start = time.perf_counter()

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            fitted_pipeline.fit(
                X_train,
                y_train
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

        prediction_start = time.perf_counter()

        predictions = fitted_pipeline.predict(
            X_val
        )

        prediction_time = (
            time.perf_counter() - prediction_start
        )

        training_predictions = (
            fitted_pipeline.predict(X_train)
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

        preprocessor = (

            fitted_pipeline
            .named_steps["preprocessor"]

        )

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        fitted_model = (
            fitted_pipeline.named_steps["model"]
        )

        if target_mode == "log":

            booster = fitted_model.regressor_

        else:

            booster = fitted_model

        number_of_trees = booster.estimators_.size

        assert number_of_trees == EXPECTED_ESTIMATORS

        importances = booster.feature_importances_

        assert len(importances) == len(feature_names)

        for feature, importance in zip(

            feature_names,

            importances

        ):

            importance_records.append({

                "Model_ID": model_id,

                "Fold": fold,

                "Encoded_Feature": feature,

                "Importance": float(importance)

            })

        # --------------------------------------------------
        # Stage-wise learning analysis
        # --------------------------------------------------

        transformed_validation = (
            preprocessor.transform(X_val)
        )

        transformed_training = (
            preprocessor.transform(X_train)
        )

        training_stages = booster.staged_predict(
            transformed_training
        )

        validation_stages = booster.staged_predict(
            transformed_validation
        )

        for stage, (stage_train, stage_val) in enumerate(

            zip(training_stages, validation_stages),

            start=1

        ):

            if target_mode == "log":

                stage_train = np.exp(stage_train)

                stage_val = np.exp(stage_val)

            assert np.isfinite(stage_train).all()

            assert np.isfinite(stage_val).all()

            train_mae = np.mean(

                np.abs(
                    y_train.to_numpy() - stage_train
                )

            )

            val_mae = np.mean(

                np.abs(
                    y_val.to_numpy() - stage_val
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

        # Confirm the final boosting stage reproduces
        # the fitted pipeline's predictions.

        assert np.allclose(

            stage_val,

            predictions,

            rtol=1e-7,

            atol=1e-6

        )

        fold_records.append({

            "Experiment": EXPERIMENT_ID,

            "Model_ID": model_id,

            "Model": MODEL_NAME,

            "Feature_Configuration": configuration,

            "Target_Mode": target_mode,

            "Fold": fold,

            "Training_Records": len(train_idx),

            "Validation_Records": len(val_idx),

            "Encoded_Features": len(feature_names),

            "Trees": number_of_trees,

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

            f"Fit: {fit_time:.2f}s"

        )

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
# 4. LOAD RANDOM FOREST BENCHMARK
# ==========================================================

def load_random_forest_benchmark():

    summary = pd.read_csv(

        RF_REPORT_DIR
        / "random_forest_model_comparison.csv"

    )

    summary = summary.sort_values(

        "Mean_MAE_INR"

    ).reset_index(drop=True)

    best = summary.iloc[0]

    predictions = pd.read_csv(

        RF_REPORT_DIR
        / "random_forest_oof_predictions.csv"

    )

    predictions = predictions.loc[

        predictions["Model_ID"]
        == best["Model_ID"]

    ].copy()

    assert len(predictions) == 5540

    assert predictions[
        "Training_Row_Index"
    ].is_unique

    assert np.isclose(

        predictions["Absolute_Error_INR"].mean(),

        best["Mean_MAE_INR"],

        rtol=1e-7

    )

    return summary, best, predictions


# ==========================================================
# 5. PAIRED RANDOM FOREST COMPARISON
# ==========================================================

def compare_with_random_forest(
    oof,
    rf_best,
    rf_predictions
):

    reference = rf_predictions[[

        "Training_Row_Index",

        "Fold",

        "Actual_Price_INR",

        "Predicted_Price_INR",

        "Absolute_Error_INR"

    ]].rename(columns={

        "Fold": "RF_Fold",

        "Actual_Price_INR": "RF_Actual",

        "Predicted_Price_INR": "RF_Predicted",

        "Absolute_Error_INR": "RF_AE"

    })

    comparisons = []

    fold_comparisons = []

    for model_id, group in oof.groupby("Model_ID"):

        merged = group.merge(

            reference,

            on="Training_Row_Index",

            validate="one_to_one"

        )

        assert len(merged) == len(reference)

        assert np.array_equal(

            merged["Fold"],

            merged["RF_Fold"]

        )

        assert np.allclose(

            merged["Actual_Price_INR"],

            merged["RF_Actual"],

            rtol=0,

            atol=1e-8

        )

        merged["AE_Reduction"] = (

            merged["RF_AE"]

            - merged["Absolute_Error_INR"]

        )

        fold_differences = []

        for fold, fold_data in merged.groupby("Fold"):

            reduction = (
                fold_data["AE_Reduction"].mean()
            )

            fold_differences.append(reduction)

            fold_comparisons.append({

                "Model_ID": model_id,

                "Reference_Model":
                    rf_best["Model_ID"],

                "Fold": fold,

                "Random_Forest_MAE_INR":
                    fold_data["RF_AE"].mean(),

                "Gradient_Boosting_MAE_INR":
                    fold_data[
                        "Absolute_Error_INR"
                    ].mean(),

                "MAE_Reduction_INR": reduction,

                "Improved": reduction > 0

            })

        premium = merged.loc[

            merged["Actual_Price_INR"] >= 2000000

        ]

        mean_reduction = (
            merged["AE_Reduction"].mean()
        )

        comparisons.append({

            "Model_ID": model_id,

            "Reference_Model":
                rf_best["Model_ID"],

            "Mean_AE_Reduction_INR":
                mean_reduction,

            "MAE_Improvement_Percentage": (

                mean_reduction
                / rf_best["Mean_MAE_INR"] * 100

            ),

            "Vehicles_Improved_Percentage": (

                (merged["AE_Reduction"] > 0)
                .mean() * 100

            ),

            "Folds_Improved": int(

                (np.array(fold_differences) > 0)
                .sum()

            ),

            "Premium_MAE_Reduction_INR":
                premium["AE_Reduction"].mean()

        })

    return (

        pd.DataFrame(comparisons),

        pd.DataFrame(fold_comparisons)

    )


# ==========================================================
# 6. CONSOLIDATED ENSEMBLE COMPARISON
# ==========================================================

def create_ensemble_comparison(
    gb_summary,
    rf_summary
):

    baseline = pd.read_csv(

        BENCHMARK_DIR
        / "unique_model_ranking.csv"

    )

    ridge = baseline.loc[

        baseline["Model_ID"] == "Ridge_F6_log"

    ].copy()

    assert len(ridge) == 1

    columns = [

        "Model_ID",

        "Mean_MAE_INR",

        "Mean_RMSE_INR",

        "Mean_R2"

    ]

    ridge = ridge[columns]

    ridge["Algorithm"] = "Ridge"

    rf = rf_summary[columns].copy()

    rf["Algorithm"] = "Random Forest"

    gb = gb_summary[columns].copy()

    gb["Algorithm"] = "Gradient Boosting"

    comparison = pd.concat(

        [ridge, rf, gb],

        ignore_index=True

    )

    comparison = comparison.sort_values(

        ["Mean_MAE_INR", "Mean_RMSE_INR"]

    ).reset_index(drop=True)

    comparison.insert(

        0,

        "Rank",

        np.arange(1, len(comparison) + 1)

    )

    return comparison


# ==========================================================
# 7. BOOSTING LEARNING CURVE ANALYSIS
# ==========================================================

def summarize_learning_curves(learning):

    summary = learning.groupby(

        ["Model_ID", "Boosting_Stage"],

        as_index=False

    ).agg(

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

    records = []

    for model_id, group in summary.groupby("Model_ID"):

        best = group.loc[

            group["Mean_Validation_MAE_INR"]
            .idxmin()

        ]

        final = group.loc[

            group["Boosting_Stage"]
            == EXPECTED_ESTIMATORS

        ].iloc[0]

        records.append({

            "Model_ID": model_id,

            "Diagnostic_Best_Stage":
                int(best["Boosting_Stage"]),

            "Diagnostic_Minimum_MAE_INR":
                best["Mean_Validation_MAE_INR"],

            "Final_Stage":
                EXPECTED_ESTIMATORS,

            "Final_Stage_MAE_INR":
                final["Mean_Validation_MAE_INR"],

            "Final_MAE_Above_Minimum_INR": (

                final["Mean_Validation_MAE_INR"]
                - best["Mean_Validation_MAE_INR"]

            ),

            "Final_Generalization_Gap_INR":
                final["Mean_Generalization_Gap_INR"]

        })

    return summary, pd.DataFrame(records)


# ==========================================================
# 8. RESEARCH VISUALIZATIONS
# ==========================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR / filename,

        dpi=DPI,

        bbox_inches="tight"

    )

    plt.close(fig)


def create_figures(

    summary,

    folds,

    oof,

    segments,

    importance,

    learning_summary,

    ensemble_comparison,

    rf_best,

    ridge_benchmark

):

    ordered = summary.sort_values(
        "Mean_MAE_INR"
    )

    best_id = ordered.iloc[0]["Model_ID"]

    best = oof.loc[
        oof["Model_ID"] == best_id
    ]

    # ------------------------------------------------------
    # Figures 1-3: Primary performance metrics
    # ------------------------------------------------------

    metrics = [

        (

            "Mean_MAE_INR",

            "Mean CV MAE (INR)",

            "mean_cv_mae_inr",

            "01_mae_comparison.png"

        ),

        (

            "Mean_RMSE_INR",

            "Mean CV RMSE (INR)",

            "mean_cv_rmse_inr",

            "02_rmse_comparison.png"

        ),

        (

            "Mean_R2",

            "Mean CV R-squared",

            "mean_cv_r2",

            "03_r2_comparison.png"

        )

    ]

    for metric, label, ridge_key, filename in metrics:

        fig, ax = plt.subplots(figsize=(11, 6))

        ax.barh(

            ordered["Model_ID"],

            ordered[metric]

        )

        ax.axvline(

            ridge_benchmark[ridge_key],

            color="red",

            linestyle="--",

            label="Ridge F6 Log"

        )

        ax.axvline(

            rf_best[metric],

            color="green",

            linestyle=":",

            label="Random Forest F6 Log"

        )

        ax.invert_yaxis()

        ax.set_xlabel(label)

        ax.set_title(

            "Gradient Boosting Performance: " + label

        )

        ax.legend()

        save_figure(fig, filename)

    # ------------------------------------------------------
    # Figure 4: Raw versus log
    # ------------------------------------------------------

    pivot = summary.pivot(

        index="Feature_Configuration",

        columns="Target_Mode",

        values="Mean_MAE_INR"

    ).reindex(FEATURE_CONFIGURATIONS)

    fig, ax = plt.subplots(figsize=(9, 6))

    pivot[["raw", "log"]].plot.bar(

        ax=ax,

        rot=0

    )

    ax.set_ylabel("Mean CV MAE (INR)")

    ax.set_title("Raw versus Log Target")

    save_figure(fig, "04_raw_vs_log_target.png")

    # ------------------------------------------------------
    # Figure 5: Fold stability
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    for model_id, group in folds.groupby("Model_ID"):

        group = group.sort_values("Fold")

        ax.plot(

            group["Fold"],

            group["MAE_INR"],

            marker="o",

            label=model_id

        )

    ax.set_xticks(range(1, CV_FOLDS + 1))

    ax.set_xlabel("Validation fold")

    ax.set_ylabel("MAE (INR)")

    ax.set_title("Gradient Boosting CV Stability")

    ax.legend(fontsize=8)

    save_figure(fig, "05_cv_stability.png")

    # ------------------------------------------------------
    # Figure 6: Generalization gap
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 6))

    positions = np.arange(len(ordered))

    ax.bar(

        positions - 0.18,

        ordered["Mean_Training_MAE_INR"],

        width=0.36,

        label="Training MAE"

    )

    ax.bar(

        positions + 0.18,

        ordered["Mean_MAE_INR"],

        width=0.36,

        label="Validation MAE"

    )

    ax.set_xticks(positions)

    ax.set_xticklabels(

        ordered["Model_ID"],

        rotation=30,

        ha="right"

    )

    ax.set_ylabel("MAE (INR)")

    ax.set_title("Training versus Validation Error")

    ax.legend()

    save_figure(fig, "06_generalization_gap.png")

    # ------------------------------------------------------
    # Figure 7: Premium vehicle errors
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Premium_MAE_INR"]

    )

    ax.axvline(

        rf_best["Premium_MAE_INR"],

        color="green",

        linestyle=":",

        label="Best overall Random Forest"

    )

    ax.axvline(

        797209.1133219027,

        color="red",

        linestyle="--",

        label="Ridge benchmark"

    )

    ax.invert_yaxis()

    ax.set_xlabel("Premium MAE (INR)")

    ax.set_title("Vehicles Priced 20 Lakh and Above")

    ax.legend()

    save_figure(fig, "07_premium_segment_mae.png")

    # ------------------------------------------------------
    # Figure 8: Actual versus predicted
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(

        best["Actual_Price_INR"],

        best["Predicted_Price_INR"],

        alpha=0.35,

        s=12

    )

    maximum = max(

        best["Actual_Price_INR"].max(),

        best["Predicted_Price_INR"].max()

    )

    ax.plot(

        [0, maximum],

        [0, maximum],

        linestyle="--",

        color="red"

    )

    ax.set_xlabel("Actual price (INR)")

    ax.set_ylabel("Predicted price (INR)")

    ax.set_title(best_id + " - OOF Predictions")

    save_figure(fig, "08_actual_vs_predicted.png")

    # ------------------------------------------------------
    # Figure 9: Residual analysis
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(

        best["Predicted_Price_INR"],

        best["Residual_INR"],

        alpha=0.35,

        s=12

    )

    ax.axhline(0, color="red", linestyle="--")

    ax.set_xlabel("Predicted price (INR)")

    ax.set_ylabel("Actual minus predicted (INR)")

    ax.set_title(best_id + " - Residual Analysis")

    save_figure(fig, "09_residual_analysis.png")

    # ------------------------------------------------------
    # Figure 10: Price segment errors
    # ------------------------------------------------------

    segment = segments.loc[

        segments["Model_ID"] == best_id

    ].set_index("Segment").reindex(

        framework.PRICE_SEGMENTS

    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(segment.index, segment["MAE_INR"])

    ax.tick_params(axis="x", rotation=20)

    ax.set_ylabel("MAE (INR)")

    ax.set_title(best_id + " - Price Segment Errors")

    save_figure(fig, "10_price_segment_errors.png")

    # ------------------------------------------------------
    # Figure 11: Feature importance
    # ------------------------------------------------------

    top_features = importance.loc[

        importance["Model_ID"] == best_id

    ].nlargest(20, "Mean_Importance")

    fig, ax = plt.subplots(figsize=(11, 9))

    ax.barh(

        top_features["Encoded_Feature"],

        top_features["Mean_Importance"]

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean impurity-based importance")

    ax.set_title(best_id + " - Top 20 Features")

    save_figure(fig, "11_feature_importance.png")

    # ------------------------------------------------------
    # Figure 12: Training time
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Mean_Fit_Time_Seconds"]

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean fold training time (seconds)")

    ax.set_title("Gradient Boosting Training Time")

    save_figure(fig, "12_training_time.png")

    # ------------------------------------------------------
    # Figure 13: Best model learning curve
    # ------------------------------------------------------

    curve = learning_summary.loc[

        learning_summary["Model_ID"] == best_id

    ].sort_values("Boosting_Stage")

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(

        curve["Boosting_Stage"],

        curve["Mean_Training_MAE_INR"],

        label="Training MAE"

    )

    ax.plot(

        curve["Boosting_Stage"],

        curve["Mean_Validation_MAE_INR"],

        label="Validation MAE"

    )

    ax.set_xlabel("Boosting stage")

    ax.set_ylabel("Mean MAE (INR)")

    ax.set_title(best_id + " - Learning Curve")

    ax.legend()

    save_figure(fig, "13_best_learning_curve.png")

    # ------------------------------------------------------
    # Figure 14: All validation learning curves
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 7))

    for model_id, group in learning_summary.groupby(

        "Model_ID"

    ):

        group = group.sort_values("Boosting_Stage")

        ax.plot(

            group["Boosting_Stage"],

            group["Mean_Validation_MAE_INR"],

            label=model_id

        )

    ax.set_xlabel("Boosting stage")

    ax.set_ylabel("Mean validation MAE (INR)")

    ax.set_title("Boosting Stage Performance Comparison")

    ax.legend(fontsize=8)

    save_figure(fig, "14_all_learning_curves.png")

    # ------------------------------------------------------
    # Figure 15: Combined ensemble ranking
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 9))

    ax.barh(

        ensemble_comparison["Model_ID"],

        ensemble_comparison["Mean_MAE_INR"]

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean CV MAE (INR)")

    ax.set_title(

        "Ridge, Random Forest and Gradient Boosting"

    )

    save_figure(fig, "15_ensemble_comparison.png")


# ==========================================================
# 9. EXPERIMENT VALIDATION
# ==========================================================

def validate_results(

    dataset,

    original,

    folds,

    oof,

    summary,

    segments,

    ridge_paired,

    ridge_paired_folds,

    rf_paired,

    rf_paired_folds,

    importance,

    learning,

    learning_summary,

    ensemble_comparison,

    integrity,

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

        "Source fingerprints verified",

        integrity["Passed"].all()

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

        "Expected trees trained",

        folds["Trees"].sum() == 6000

    )

    record(

        "Expected OOF prediction count",

        len(oof) == 33240

    )

    record(

        "Unique model-row combinations",

        not oof.duplicated(

            ["Model_ID", "Training_Row_Index"]

        ).any()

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

    log_predictions = oof.loc[

        oof["Target_Mode"] == "log",

        "Predicted_Price_INR"

    ]

    record(

        "Positive log predictions",

        (log_predictions > 0).all()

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

        "Price segment coverage",

        segments.groupby("Model_ID")["Records"]
        .sum().eq(len(dataset)).all()

    )

    record(

        "Paired Ridge comparisons",

        len(ridge_paired) == 6

    )

    record(

        "Paired Ridge fold comparisons",

        len(ridge_paired_folds) == 30

    )

    record(

        "Paired Random Forest comparisons",

        len(rf_paired) == 6

    )

    record(

        "Paired Random Forest fold comparisons",

        len(rf_paired_folds) == 30

    )

    record(

        "Benchmark metric comparisons",

        len(benchmark_comparison) == 60

    )

    record(

        "Finite feature importance",

        np.isfinite(
            importance["Mean_Importance"]
        ).all()

    )

    record(

        "Feature importance sums",

        np.allclose(

            importance.groupby("Model_ID")[
                "Mean_Importance"
            ].sum(),

            1.0

        )

    )

    record(

        "Expected learning curve records",

        len(learning) == 6000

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

        "Expected aggregated learning records",

        len(learning_summary) == 1200

    )

    final_stages = learning.loc[

        learning["Boosting_Stage"]
        == EXPECTED_ESTIMATORS

    ]

    stage_check = final_stages.merge(

        folds[["Model_ID", "Fold", "MAE_INR"]],

        on=["Model_ID", "Fold"],

        validate="one_to_one"

    )

    record(

        "Final stage MAE reproduction",

        len(stage_check) == 30

        and np.allclose(

            stage_check["Validation_MAE_INR"],

            stage_check["MAE_INR"]

        )

    )

    record(

        "Combined model comparison",

        len(ensemble_comparison) == 13

    )

    record(

        "Dataset unchanged",

        dataset.equals(original)

    )

    report = pd.DataFrame(tests)

    report.to_csv(

        REPORT_DIR / "gradient_boosting_validation.csv",

        index=False

    )

    assert report["Passed"].all(), (

        "Gradient Boosting validation failed."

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

    print("PHASE 6.2: GRADIENT BOOSTING REGRESSION")

    print("=" * 75)

    # Verify previously fingerprinted research sources.

    integrity = framework.verify_source_manifest()

    ridge_benchmark = framework.load_benchmark()

    rf_summary, rf_best, rf_predictions = (

        load_random_forest_benchmark()

    )

    dataset = load_training_data()

    original = dataset.copy(deep=True)

    model_definition = get_ensemble_models()[

        MODEL_NAME

    ]

    print("\nGradient Boosting Parameters:")

    print(

        model_definition["estimator"].get_params()

    )

    print("\nRidge benchmark MAE:")

    print(

        ridge_benchmark["mean_cv_mae_inr"]

    )

    print("\nRandom Forest benchmark MAE:")

    print(rf_best["Mean_MAE_INR"])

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

                model_definition,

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

    # Reuse generic summary and analysis functions.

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

    summary["MAE_Improvement_vs_RF_Percentage"] = (

        (

            rf_best["Mean_MAE_INR"]

            - summary["Mean_MAE_INR"]

        )

        / rf_best["Mean_MAE_INR"] * 100

    )

    summary["Beats_RF_Benchmark"] = (

        summary["Mean_MAE_INR"]

        < rf_best["Mean_MAE_INR"]

    )

    target_comparison = framework.compare_target_modes(

        summary,

        folds

    )

    segments = framework.analyze_price_segments(

        oof

    )

    ridge_paired, ridge_paired_folds = (

        framework.compare_with_baseline(

            oof,

            ridge_benchmark

        )

    )

    # Correct algorithm-specific column inherited
    # from the Random Forest comparison framework.

    ridge_paired_folds = ridge_paired_folds.rename(

        columns={

            "Random_Forest_MAE_INR":
                "Gradient_Boosting_MAE_INR"

        }

    )

    rf_paired, rf_paired_folds = (

        compare_with_random_forest(

            oof,

            rf_best,

            rf_predictions

        )

    )

    importance = framework.summarize_feature_importance(

        raw_importance

    )

    benchmark_comparison = (

        framework.create_benchmark_comparison(

            summary

        )

    )

    benchmark_comparison = benchmark_comparison.rename(

        columns={

            "Random_Forest_Value":
                "Gradient_Boosting_Value"

        }

    )

    learning_summary, stage_diagnostics = (

        summarize_learning_curves(learning)

    )

    ensemble_comparison = create_ensemble_comparison(

        summary,

        rf_summary

    )

    validation = validate_results(

        dataset,

        original,

        folds,

        oof,

        summary,

        segments,

        ridge_paired,

        ridge_paired_folds,

        rf_paired,

        rf_paired_folds,

        importance,

        learning,

        learning_summary,

        ensemble_comparison,

        integrity,

        benchmark_comparison

    )

    # ------------------------------------------------------
    # Save research reports
    # ------------------------------------------------------

    reports = {

        "gradient_boosting_fold_results.csv":
            folds,

        "gradient_boosting_oof_predictions.csv":
            oof,

        "gradient_boosting_model_comparison.csv":
            summary,

        "gradient_boosting_target_comparison.csv":
            target_comparison,

        "gradient_boosting_price_segment_analysis.csv":
            segments,

        "gradient_boosting_ridge_comparison.csv":
            ridge_paired,

        "gradient_boosting_ridge_fold_comparison.csv":
            ridge_paired_folds,

        "gradient_boosting_rf_comparison.csv":
            rf_paired,

        "gradient_boosting_rf_fold_comparison.csv":
            rf_paired_folds,

        "gradient_boosting_fold_feature_importance.csv":
            raw_importance,

        "gradient_boosting_feature_importance.csv":
            importance,

        "gradient_boosting_benchmark_comparison.csv":
            benchmark_comparison,

        "gradient_boosting_training_warnings.csv":
            warning_report,

        "gradient_boosting_learning_curves.csv":
            learning,

        "gradient_boosting_learning_summary.csv":
            learning_summary,

        "gradient_boosting_stage_diagnostics.csv":
            stage_diagnostics,

        "combined_ensemble_comparison.csv":
            ensemble_comparison

    }

    for filename, report in reports.items():

        report.to_csv(

            REPORT_DIR / filename,

            index=False

        )

    create_figures(

        summary,

        folds,

        oof,

        segments,

        importance,

        learning_summary,

        ensemble_comparison,

        rf_best,

        ridge_benchmark

    )

    best = summary.iloc[0]

    best_metrics = benchmark_comparison.loc[

        benchmark_comparison["Model_ID"]

        == best["Model_ID"]

    ]

    best_stage = stage_diagnostics.loc[

        stage_diagnostics["Model_ID"]

        == best["Model_ID"]

    ].iloc[0]

    # ------------------------------------------------------
    # Save experiment configuration
    # ------------------------------------------------------

    settings = {

        "experiment": EXPERIMENT_ID,

        "model": MODEL_NAME,

        "feature_configurations":
            FEATURE_CONFIGURATIONS,

        "target_modes": TARGET_MODES,

        "cv_folds": CV_FOLDS,

        "parameters":

            model_definition["estimator"].get_params(),

        "primary_metric": "MAE_INR",

        "ridge_benchmark":
            ridge_benchmark["model_id"],

        "random_forest_benchmark":
            rf_best["Model_ID"],

        "stage_analysis_is_diagnostic_only": True,

        "early_stopping_applied": False,

        "final_model_selected": False,

        "reserved_test_accessed": False

    }

    with (

        REPORT_DIR / "gradient_boosting_settings.json"

    ).open("w", encoding="utf-8") as file:

        json.dump(

            settings,

            file,

            indent=4

        )

    # ------------------------------------------------------
    # Final experiment summary
    # ------------------------------------------------------

    summary_values = {

        "Experiment": EXPERIMENT_ID,

        "Algorithm": MODEL_NAME,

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

        "Validation Tests Passed":
            int(validation["Passed"].sum()),

        "Best Gradient Boosting Model":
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

        "Beats Ridge Benchmark":
            bool(best["Beats_Ridge_Benchmark"]),

        "Beats Random Forest Benchmark":
            bool(best["Beats_RF_Benchmark"]),

        "Ridge Benchmark Metrics Improved":
            int(
                best_metrics["Status"]
                .eq("Improved").sum()
            ),

        "Ridge Benchmark Metrics Equal":
            int(
                best_metrics["Status"]
                .eq("Equal").sum()
            ),

        "Ridge Benchmark Metrics Worse":
            int(
                best_metrics["Status"]
                .eq("Worse").sum()
            ),

        "Diagnostic Best Boosting Stage":
            int(best_stage["Diagnostic_Best_Stage"]),

        "Diagnostic Minimum MAE INR":
            best_stage["Diagnostic_Minimum_MAE_INR"],

        "Evaluated Final Boosting Stage":
            EXPECTED_ESTIMATORS,

        "Combined Models Compared":
            len(ensemble_comparison),

        "Current Overall MAE Leader":
            ensemble_comparison.iloc[0]["Model_ID"],

        "Training Warnings": len(warning_report),

        "Research Figures Generated":
            len(list(FIGURE_DIR.glob("*.png"))),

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
        / "gradient_boosting_experiment_summary.csv",

        index=False

    )

    print("\nGRADIENT BOOSTING MODEL COMPARISON")

    print(

        summary[[

            "Rank",

            "Model_ID",

            "Mean_MAE_INR",

            "Mean_RMSE_INR",

            "Mean_R2",

            "MAE_Improvement_vs_RF_Percentage"

        ]].round(4).to_string(index=False)

    )

    print("\nCOMBINED ENSEMBLE COMPARISON")

    print(

        ensemble_comparison.round(4)
        .to_string(index=False)

    )

    print("\nEXPERIMENT SUMMARY")

    print(

        experiment_summary.to_string(index=False)

    )

    print("\nReports saved to:", REPORT_DIR)

    print("\n" + "=" * 75)

    print("PHASE 6.2 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print("\nNEXT PHASE:")

    print("PHASE 6.3: XGBOOST REGRESSION")


if __name__ == "__main__":

    main()
