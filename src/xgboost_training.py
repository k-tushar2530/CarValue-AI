
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 6.3: XGBOOST REGRESSION
# EXPERIMENT E04
# Level: MSc Data Science
# ==========================================================

import time
import json
import warnings
import hashlib

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import xgboost

from xgboost import XGBRegressor
from scipy import sparse
from sklearn.base import clone

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy
)

from experiment_config import (
    PROJECT_ROOT,
    CV_FOLDS,
    RANDOM_STATE,
    configure_target
)

from preprocessing_pipeline import build_preprocessor

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits
)

import random_forest_training as framework
import gradient_boosting_training as gb


# ==========================================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================================

EXPERIMENT_ID = "E04"

MODEL_NAME = "XGBoost"

FEATURE_CONFIGURATIONS = ["F2", "F5", "F6"]

TARGET_MODES = ["raw", "log"]

REPORT_DIR = PROJECT_ROOT / "reports" / "xgboost"

FIGURE_DIR = REPORT_DIR / "figures"

BENCHMARK_DIR = (
    PROJECT_ROOT / "reports" / "baseline_research"
)

RF_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "random_forest"
)

GB_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "gradient_boosting"
)

DPI = 300

N_ESTIMATORS = 200

MODEL_PARAMETERS = {

    "n_estimators": N_ESTIMATORS,

    "learning_rate": 0.05,

    "max_depth": 3,

    "subsample": 1.0,

    "colsample_bytree": 1.0,

    "reg_alpha": 0.0,

    "reg_lambda": 1.0,

    "gamma": 0.0,

    "min_child_weight": 1,

    "tree_method": "hist",

    "objective": "reg:squarederror",

    "importance_type": "gain",

    "random_state": RANDOM_STATE,

    "n_jobs": 1,

    "verbosity": 0

}


# ==========================================================
# 2. FRAMEWORK CONFIGURATION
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
# 3. DENSE MATRIX CONVERSION
# ==========================================================

def to_dense_matrix(matrix):

    if sparse.issparse(matrix):

        matrix = matrix.toarray()

    matrix = np.asarray(
        matrix,
        dtype=np.float32
    )

    assert matrix.ndim == 2

    assert np.isfinite(matrix).all()

    return matrix


def test_dense_conversion():

    original = np.array([

        [1.0, 0.0, 3.0],

        [0.0, 2.0, 0.0]

    ])

    sparse_matrix = sparse.csr_matrix(original)

    converted = to_dense_matrix(sparse_matrix)

    assert np.array_equal(original, converted)

    assert converted.dtype == np.float32

    print("Dense conversion test: PASSED")


# ==========================================================
# 4. SOURCE INTEGRITY
# ==========================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(

            lambda: file.read(65536),

            b""

        ):

            digest.update(block)

    return digest.hexdigest()


def capture_source_fingerprints():

    paths = [

        PROJECT_ROOT / "data" / "processed"
        / "train_physics_validated_features.csv",

        PROJECT_ROOT / "reports" / "experiments"
        / "cv_fold_assignments.csv",

        BENCHMARK_DIR / "unique_model_ranking.csv",

        BENCHMARK_DIR
        / "advanced_model_benchmark_targets.csv",

        RF_REPORT_DIR
        / "random_forest_model_comparison.csv",

        RF_REPORT_DIR
        / "random_forest_oof_predictions.csv",

        GB_REPORT_DIR
        / "gradient_boosting_model_comparison.csv",

        GB_REPORT_DIR
        / "gradient_boosting_oof_predictions.csv"

    ]

    records = []

    for path in paths:

        assert path.exists(), f"Missing source: {path}"

        records.append({

            "Source": str(
                path.relative_to(PROJECT_ROOT)
            ),

            "SHA256": calculate_sha256(path)

        })

    return pd.DataFrame(records)


# ==========================================================
# 5. XGBOOST CONFIGURATION EVALUATION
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

        # --------------------------------------------------
        # Fit preprocessing exclusively on training fold
        # --------------------------------------------------

        fit_start = time.perf_counter()

        preprocessor = build_preprocessor(

            configuration=configuration,

            scale=False

        )

        transformed_train = to_dense_matrix(

            preprocessor.fit_transform(X_train)

        )

        transformed_val = to_dense_matrix(

            preprocessor.transform(X_val)

        )

        estimator = XGBRegressor(
            **MODEL_PARAMETERS
        )

        model = configure_target(

            estimator,

            target_mode=target_mode

        )

        with warnings.catch_warnings(record=True) as caught:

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

        prediction_start = time.perf_counter()

        predictions = np.asarray(

            model.predict(transformed_val),

            dtype=float

        )

        prediction_time = (
            time.perf_counter() - prediction_start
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
        # Extract fitted XGBoost model
        # --------------------------------------------------

        if target_mode == "log":

            booster = model.regressor_

        else:

            booster = model

        number_of_trees = (

            booster.get_booster()
            .num_boosted_rounds()

        )

        assert number_of_trees == N_ESTIMATORS

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        importances = booster.feature_importances_

        assert len(feature_names) == len(importances)

        assert np.isfinite(importances).all()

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
        # Boosting stage diagnostics
        # --------------------------------------------------

        for stage in range(1, N_ESTIMATORS + 1):

            stage_train = booster.predict(

                transformed_train,

                iteration_range=(0, stage)

            )

            stage_val = booster.predict(

                transformed_val,

                iteration_range=(0, stage)

            )

            if target_mode == "log":

                stage_train = np.exp(stage_train)

                stage_val = np.exp(stage_val)

            stage_train = np.asarray(

                stage_train,

                dtype=float

            )

            stage_val = np.asarray(

                stage_val,

                dtype=float

            )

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

        # Final stage must reproduce full predictions.

        assert np.allclose(

            stage_val,

            predictions,

            rtol=1e-6,

            atol=0.1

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
# 6. LOAD PREVIOUS ALGORITHM RESULTS
# ==========================================================

def load_algorithm_results(
    report_directory,
    prefix
):

    summary = pd.read_csv(

        report_directory
        / f"{prefix}_model_comparison.csv"

    )

    summary = summary.sort_values(

        "Mean_MAE_INR"

    ).reset_index(drop=True)

    best = summary.iloc[0]

    predictions = pd.read_csv(

        report_directory
        / f"{prefix}_oof_predictions.csv"

    )

    predictions = predictions.loc[

        predictions["Model_ID"] == best["Model_ID"]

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
# 7. PAIRED MODEL COMPARISONS
# ==========================================================

def compare_with_reference(
    oof,
    reference_best,
    reference_predictions
):

    reference = reference_predictions[[

        "Training_Row_Index",

        "Fold",

        "Actual_Price_INR",

        "Absolute_Error_INR"

    ]].rename(columns={

        "Fold": "Reference_Fold",

        "Actual_Price_INR": "Reference_Actual",

        "Absolute_Error_INR": "Reference_AE"

    })

    records = []

    fold_records = []

    for model_id, group in oof.groupby("Model_ID"):

        merged = group.merge(

            reference,

            on="Training_Row_Index",

            validate="one_to_one"

        )

        assert len(merged) == len(reference)

        assert np.array_equal(

            merged["Fold"],

            merged["Reference_Fold"]

        )

        assert np.allclose(

            merged["Actual_Price_INR"],

            merged["Reference_Actual"],

            rtol=0,

            atol=1e-8

        )

        merged["AE_Reduction"] = (

            merged["Reference_AE"]

            - merged["Absolute_Error_INR"]

        )

        fold_differences = []

        for fold, data in merged.groupby("Fold"):

            reduction = data["AE_Reduction"].mean()

            fold_differences.append(reduction)

            fold_records.append({

                "Model_ID": model_id,

                "Reference_Model":
                    reference_best["Model_ID"],

                "Fold": fold,

                "Reference_MAE_INR":
                    data["Reference_AE"].mean(),

                "XGBoost_MAE_INR":
                    data["Absolute_Error_INR"].mean(),

                "MAE_Reduction_INR": reduction,

                "Improved": reduction > 0

            })

        premium = merged.loc[

            merged["Actual_Price_INR"] >= 2000000

        ]

        mean_reduction = (

            merged["AE_Reduction"].mean()

        )

        records.append({

            "Model_ID": model_id,

            "Reference_Model":
                reference_best["Model_ID"],

            "Mean_AE_Reduction_INR":
                mean_reduction,

            "MAE_Improvement_Percentage": (

                mean_reduction

                / reference_best["Mean_MAE_INR"]

                * 100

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

        pd.DataFrame(records),

        pd.DataFrame(fold_records)

    )


# ==========================================================
# 8. COMBINED MODEL RANKING
# ==========================================================

def create_combined_ranking(
    summary,
    rf_summary,
    gb_summary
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

    ridge = baseline.loc[

        baseline["Model_ID"] == "Ridge_F6_log",

        columns

    ].copy()

    assert len(ridge) == 1

    ridge["Algorithm"] = "Ridge"

    rf = rf_summary[columns].copy()

    rf["Algorithm"] = "Random Forest"

    gradient = gb_summary[columns].copy()

    gradient["Algorithm"] = "Gradient Boosting"

    xgb = summary[columns].copy()

    xgb["Algorithm"] = "XGBoost"

    ranking = pd.concat(

        [ridge, rf, gradient, xgb],

        ignore_index=True

    )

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
# 9. FEATURE IMPORTANCE SUMMARY
# ==========================================================

def summarize_importance(raw_importance):

    records = []

    for model_id, group in raw_importance.groupby(

        "Model_ID"

    ):

        # Features absent in a fold receive zero importance
        # when calculating the five-fold average.

        pivot = group.pivot_table(

            index="Encoded_Feature",

            columns="Fold",

            values="Importance",

            aggfunc="sum",

            fill_value=0

        )

        pivot = pivot.reindex(

            columns=range(1, CV_FOLDS + 1),

            fill_value=0

        )

        for feature, values in pivot.iterrows():

            records.append({

                "Model_ID": model_id,

                "Encoded_Feature": feature,

                "Mean_Importance": values.mean(),

                "SD_Importance": values.std(),

                "Importance_Type": "Normalized gain"

            })

    return pd.DataFrame(records).sort_values(

        ["Model_ID", "Mean_Importance"],

        ascending=[True, False]

    ).reset_index(drop=True)


# ==========================================================
# 10. BOOSTING LEARNING CURVE SUMMARY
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

    diagnostics = []

    for model_id, group in summary.groupby("Model_ID"):

        best = group.loc[

            group["Mean_Validation_MAE_INR"].idxmin()

        ]

        final = group.loc[

            group["Boosting_Stage"] == N_ESTIMATORS

        ].iloc[0]

        diagnostics.append({

            "Model_ID": model_id,

            "Diagnostic_Best_Stage":
                int(best["Boosting_Stage"]),

            "Diagnostic_Minimum_MAE_INR":
                best["Mean_Validation_MAE_INR"],

            "Final_Stage": N_ESTIMATORS,

            "Final_Stage_MAE_INR":
                final["Mean_Validation_MAE_INR"],

            "Final_MAE_Above_Minimum_INR": (

                final["Mean_Validation_MAE_INR"]

                - best["Mean_Validation_MAE_INR"]

            ),

            "Final_Generalization_Gap_INR":

                final["Mean_Generalization_Gap_INR"]

        })

    return summary, pd.DataFrame(diagnostics)


# ==========================================================
# 11. RESEARCH VISUALIZATIONS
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

    learning,

    ranking,

    rf_best,

    gb_best

):

    ordered = summary.sort_values("Mean_MAE_INR")

    best_id = ordered.iloc[0]["Model_ID"]

    best_oof = oof.loc[

        oof["Model_ID"] == best_id

    ]

    # Figures 1-3: Main evaluation metrics

    metrics = [

        ("Mean_MAE_INR", "Mean CV MAE (INR)",

         "01_mae_comparison.png"),

        ("Mean_RMSE_INR", "Mean CV RMSE (INR)",

         "02_rmse_comparison.png"),

        ("Mean_R2", "Mean CV R-squared",

         "03_r2_comparison.png")

    ]

    for metric, label, filename in metrics:

        fig, ax = plt.subplots(figsize=(11, 6))

        ax.barh(

            ordered["Model_ID"],

            ordered[metric]

        )

        ax.axvline(

            rf_best[metric],

            linestyle="--",

            color="red",

            label="Best Random Forest by MAE"

        )

        ax.axvline(

            gb_best[metric],

            linestyle=":",

            color="green",

            label="Best Gradient Boosting by MAE"

        )

        ax.invert_yaxis()

        ax.set_xlabel(label)

        ax.set_title("XGBoost - " + label)

        ax.legend()

        save_figure(fig, filename)

    # Figure 4: Raw versus log target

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

    ax.set_title("XGBoost Raw versus Log Target")

    save_figure(fig, "04_raw_vs_log_target.png")

    # Figure 5: Fold stability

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

    ax.set_title("XGBoost Cross-validation Stability")

    ax.legend(fontsize=8)

    save_figure(fig, "05_cv_stability.png")

    # Figure 6: Training-validation gap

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

    ax.set_title("XGBoost Generalization Analysis")

    ax.legend()

    save_figure(fig, "06_generalization_gap.png")

    # Figure 7: Premium vehicle prediction

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Premium_MAE_INR"]

    )

    ax.axvline(

        668903.9567665185,

        linestyle="--",

        color="red",

        label="Previous best: GB F2 Raw"

    )

    ax.invert_yaxis()

    ax.set_xlabel("Premium segment MAE (INR)")

    ax.set_title("Vehicles Priced 20 Lakh and Above")

    ax.legend()

    save_figure(fig, "07_premium_segment_mae.png")

    # Figure 8: Actual versus predicted

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(

        best_oof["Actual_Price_INR"],

        best_oof["Predicted_Price_INR"],

        alpha=0.35,

        s=12

    )

    maximum = max(

        best_oof["Actual_Price_INR"].max(),

        best_oof["Predicted_Price_INR"].max()

    )

    ax.plot(

        [0, maximum],

        [0, maximum],

        color="red",

        linestyle="--"

    )

    ax.set_xlabel("Actual price (INR)")

    ax.set_ylabel("Predicted price (INR)")

    ax.set_title(best_id + " - OOF Predictions")

    save_figure(fig, "08_actual_vs_predicted.png")

    # Figure 9: Residual analysis

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(

        best_oof["Predicted_Price_INR"],

        best_oof["Residual_INR"],

        alpha=0.35,

        s=12

    )

    ax.axhline(0, color="red", linestyle="--")

    ax.set_xlabel("Predicted price (INR)")

    ax.set_ylabel("Actual minus predicted (INR)")

    ax.set_title(best_id + " - Residual Analysis")

    save_figure(fig, "09_residual_analysis.png")

    # Figure 10: Price segment analysis

    segment = segments.loc[

        segments["Model_ID"] == best_id

    ].set_index("Segment").reindex([

        "Below 2 Lakh",

        "2-5 Lakh",

        "5-10 Lakh",

        "10-20 Lakh",

        "20 Lakh and Above"

    ])

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(

        segment.index,

        segment["MAE_INR"]

    )

    ax.tick_params(axis="x", rotation=20)

    ax.set_ylabel("MAE (INR)")

    ax.set_title(best_id + " - Price Segment Errors")

    save_figure(fig, "10_price_segment_errors.png")

    # Figure 11: Gain-based feature importance

    top = importance.loc[

        importance["Model_ID"] == best_id

    ].nlargest(20, "Mean_Importance")

    fig, ax = plt.subplots(figsize=(11, 9))

    ax.barh(

        top["Encoded_Feature"],

        top["Mean_Importance"]

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean normalized gain")

    ax.set_title(best_id + " - Top 20 Features")

    save_figure(fig, "11_feature_importance.png")

    # Figure 12: Training time

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Mean_Fit_Time_Seconds"]

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean fit time (seconds)")

    ax.set_title("XGBoost Training Time")

    save_figure(fig, "12_training_time.png")

    # Figure 13: Best model learning curve

    curve = learning.loc[

        learning["Model_ID"] == best_id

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

    ax.set_ylabel("MAE (INR)")

    ax.set_title(best_id + " - Learning Curve")

    ax.legend()

    save_figure(fig, "13_best_learning_curve.png")

    # Figure 14: All learning curves

    fig, ax = plt.subplots(figsize=(12, 7))

    for model_id, group in learning.groupby("Model_ID"):

        group = group.sort_values("Boosting_Stage")

        ax.plot(

            group["Boosting_Stage"],

            group["Mean_Validation_MAE_INR"],

            label=model_id

        )

    ax.set_xlabel("Boosting stage")

    ax.set_ylabel("Mean validation MAE (INR)")

    ax.set_title("XGBoost Stage-wise Comparison")

    ax.legend(fontsize=8)

    save_figure(fig, "14_all_learning_curves.png")

    # Figure 15: Combined model ranking

    fig, ax = plt.subplots(figsize=(12, 11))

    ax.barh(

        ranking["Model_ID"],

        ranking["Mean_MAE_INR"]

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean CV MAE (INR)")

    ax.set_title("Combined Ensemble Model Ranking")

    save_figure(fig, "15_combined_model_ranking.png")


# ==========================================================
# 12. EXPERIMENT VALIDATION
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

    ranking,

    ridge_paired,

    ridge_folds,

    rf_paired,

    rf_folds,

    gb_paired,

    gb_folds,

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

        "Original source fingerprints verified",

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

        "Expected trees trained",

        folds["Trees"].sum() == 6000

    )

    record(

        "Expected OOF predictions",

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

        "Price segment coverage",

        segments.groupby("Model_ID")["Records"]

        .sum().eq(len(dataset)).all()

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

            1.0,

            atol=1e-6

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

        learning["Boosting_Stage"] == N_ESTIMATORS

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

            stage_check["MAE_INR"],

            rtol=1e-6,

            atol=0.1

        )

    )

    record("Paired Ridge comparisons", len(ridge_paired) == 6)

    record("Paired Ridge fold comparisons", len(ridge_folds) == 30)

    record("Paired RF comparisons", len(rf_paired) == 6)

    record("Paired RF fold comparisons", len(rf_folds) == 30)

    record("Paired GB comparisons", len(gb_paired) == 6)

    record("Paired GB fold comparisons", len(gb_folds) == 30)

    record(

        "Benchmark metric comparisons",

        len(benchmark_comparison) == 60

    )

    record(

        "Combined model ranking",

        len(ranking) == 19

        and ranking["Model_ID"].is_unique

    )

    record(

        "Dataset unchanged",

        dataset.equals(original)

    )

    report = pd.DataFrame(tests)

    report.to_csv(

        REPORT_DIR / "xgboost_validation.csv",

        index=False

    )

    assert report["Passed"].all(), (

        "XGBoost validation failed."

    )

    return report


# ==========================================================
# 13. MAIN EXECUTION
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

    print("PHASE 6.3: XGBOOST REGRESSION")

    print("=" * 75)

    print("XGBoost version:", xgboost.__version__)

    test_dense_conversion()

    integrity = framework.verify_source_manifest()

    fingerprints_before = capture_source_fingerprints()

    ridge_benchmark = framework.load_benchmark()

    rf_summary, rf_best, rf_predictions = (

        load_algorithm_results(

            RF_REPORT_DIR,

            "random_forest"

        )

    )

    gb_summary, gb_best, gb_predictions = (

        load_algorithm_results(

            GB_REPORT_DIR,

            "gradient_boosting"

        )

    )

    dataset = load_training_data()

    original = dataset.copy(deep=True)

    print("\nTraining records:", len(dataset))

    print("\nXGBoost parameters:")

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
    # Model performance summaries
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

        ("GB", gb_best)

    ]:

        summary[

            f"MAE_Improvement_vs_{label}_Percentage"

        ] = (

            (

                reference["Mean_MAE_INR"]

                - summary["Mean_MAE_INR"]

            )

            / reference["Mean_MAE_INR"] * 100

        )

        summary[f"Beats_{label}_Benchmark"] = (

            summary["Mean_MAE_INR"]

            < reference["Mean_MAE_INR"]

        )

    target_comparison = framework.compare_target_modes(

        summary,

        folds

    )

    segments = framework.analyze_price_segments(oof)

    ridge_paired, ridge_folds = (

        framework.compare_with_baseline(

            oof,

            ridge_benchmark

        )

    )

    ridge_folds = ridge_folds.rename(columns={

        "Random_Forest_MAE_INR": "XGBoost_MAE_INR"

    })

    rf_paired, rf_folds = compare_with_reference(

        oof,

        rf_best,

        rf_predictions

    )

    gb_paired, gb_folds = compare_with_reference(

        oof,

        gb_best,

        gb_predictions

    )

    importance = summarize_importance(raw_importance)

    learning_summary, stage_diagnostics = (

        summarize_learning_curves(learning)

    )

    benchmark_comparison = (

        framework.create_benchmark_comparison(

            summary

        )

    )

    benchmark_comparison = benchmark_comparison.rename(

        columns={

            "Random_Forest_Value": "XGBoost_Value"

        }

    )

    ranking = create_combined_ranking(

        summary,

        rf_summary,

        gb_summary

    )

    fingerprints_after = capture_source_fingerprints()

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

        ranking,

        ridge_paired,

        ridge_folds,

        rf_paired,

        rf_folds,

        gb_paired,

        gb_folds,

        integrity,

        fingerprints_before,

        fingerprints_after,

        benchmark_comparison

    )

    # ------------------------------------------------------
    # Save all research reports
    # ------------------------------------------------------

    reports = {

        "xgboost_fold_results.csv":
            folds,

        "xgboost_oof_predictions.csv":
            oof,

        "xgboost_model_comparison.csv":
            summary,

        "xgboost_target_comparison.csv":
            target_comparison,

        "xgboost_price_segment_analysis.csv":
            segments,

        "xgboost_ridge_comparison.csv":
            ridge_paired,

        "xgboost_ridge_fold_comparison.csv":
            ridge_folds,

        "xgboost_rf_comparison.csv":
            rf_paired,

        "xgboost_rf_fold_comparison.csv":
            rf_folds,

        "xgboost_gb_comparison.csv":
            gb_paired,

        "xgboost_gb_fold_comparison.csv":
            gb_folds,

        "xgboost_fold_feature_importance.csv":
            raw_importance,

        "xgboost_feature_importance.csv":
            importance,

        "xgboost_learning_curves.csv":
            learning,

        "xgboost_learning_summary.csv":
            learning_summary,

        "xgboost_stage_diagnostics.csv":
            stage_diagnostics,

        "xgboost_benchmark_comparison.csv":
            benchmark_comparison,

        "xgboost_training_warnings.csv":
            warning_report,

        "xgboost_source_fingerprints.csv":
            fingerprints_before,

        "combined_ensemble_comparison.csv":
            ranking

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

        ranking,

        rf_best,

        gb_best

    )

    best = summary.iloc[0]

    best_stage = stage_diagnostics.loc[

        stage_diagnostics["Model_ID"]

        == best["Model_ID"]

    ].iloc[0]

    best_metrics = benchmark_comparison.loc[

        benchmark_comparison["Model_ID"]

        == best["Model_ID"]

    ]

    # ------------------------------------------------------
    # Save reproducible experiment settings
    # ------------------------------------------------------

    settings = {

        "experiment": EXPERIMENT_ID,

        "algorithm": MODEL_NAME,

        "xgboost_version": xgboost.__version__,

        "feature_configurations":
            FEATURE_CONFIGURATIONS,

        "target_modes": TARGET_MODES,

        "cv_folds": CV_FOLDS,

        "parameters": MODEL_PARAMETERS,

        "primary_metric": "MAE_INR",

        "dense_input": True,

        "input_dtype": "float32",

        "importance_type": "gain",

        "early_stopping_applied": False,

        "stage_analysis_is_diagnostic_only": True,

        "reserved_test_accessed": False,

        "final_model_selected": False

    }

    with (

        REPORT_DIR / "xgboost_settings.json"

    ).open("w", encoding="utf-8") as file:

        json.dump(settings, file, indent=4)

    # ------------------------------------------------------
    # Final experiment summary
    # ------------------------------------------------------

    summary_values = {

        "Experiment": EXPERIMENT_ID,

        "Algorithm": MODEL_NAME,

        "XGBoost Version": xgboost.__version__,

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

        "Best XGBoost Model": best["Model_ID"],

        "Best Feature Configuration":
            best["Feature_Configuration"],

        "Best Target Mode": best["Target_Mode"],

        "Best Mean MAE INR": best["Mean_MAE_INR"],

        "Best Mean RMSE INR": best["Mean_RMSE_INR"],

        "Best Mean R2": best["Mean_R2"],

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

        "Beats Ridge Benchmark":
            bool(best["Beats_Ridge_Benchmark"]),

        "Beats Random Forest Benchmark":
            bool(best["Beats_RF_Benchmark"]),

        "Beats Gradient Boosting Benchmark":
            bool(best["Beats_GB_Benchmark"]),

        "Ridge Benchmark Metrics Improved":

            int(best_metrics["Status"].eq("Improved").sum()),

        "Ridge Benchmark Metrics Equal":

            int(best_metrics["Status"].eq("Equal").sum()),

        "Ridge Benchmark Metrics Worse":

            int(best_metrics["Status"].eq("Worse").sum()),

        "Diagnostic Best Boosting Stage":

            int(best_stage["Diagnostic_Best_Stage"]),

        "Diagnostic Minimum MAE INR":

            best_stage["Diagnostic_Minimum_MAE_INR"],

        "Evaluated Final Boosting Stage":
            N_ESTIMATORS,

        "Combined Models Compared":
            len(ranking),

        "Current Overall MAE Leader":
            ranking.iloc[0]["Model_ID"],

        "Training Warnings": len(warning_report),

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

        REPORT_DIR / "xgboost_experiment_summary.csv",

        index=False

    )

    print("\nXGBOOST MODEL COMPARISON")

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

        ranking.round(4).to_string(index=False)

    )

    print("\nEXPERIMENT SUMMARY")

    print(

        experiment_summary.to_string(index=False)

    )

    print("\nReports saved to:", REPORT_DIR)

    print("\n" + "=" * 75)

    print("PHASE 6.3 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print("\nNEXT PHASE:")

    print("PHASE 6.4: LIGHTGBM REGRESSION")


if __name__ == "__main__":

    main()
