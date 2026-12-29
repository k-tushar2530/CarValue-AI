
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 6.1: RANDOM FOREST REGRESSION
# EXPERIMENT E04
# Level: MSc Data Science
# ==========================================================

import time
import hashlib
import warnings
import json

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


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

EXPERIMENT_ID = "E04"

MODEL_NAME = "Random_Forest"

FEATURE_CONFIGURATIONS = ["F2", "F5", "F6"]

TARGET_MODES = ["raw", "log"]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "random_forest"
)

FIGURE_DIR = REPORT_DIR / "figures"

BENCHMARK_DIR = (
    PROJECT_ROOT / "reports" / "baseline_research"
)

DPI = 300


# ==========================================================
# 2. REPRODUCIBILITY VERIFICATION
# ==========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify_source_manifest():

    manifest = pd.read_csv(
        BENCHMARK_DIR / "research_source_manifest.csv"
    )

    records = []

    for _, row in manifest.iterrows():

        path = PROJECT_ROOT / row["Relative_Path"]

        exists = path.is_file()

        current_hash = (
            sha256_file(path) if exists else ""
        )

        passed = (
            exists
            and current_hash == row["SHA256"]
        )

        records.append({

            "Source": row["Source"],

            "Relative_Path": row["Relative_Path"],

            "Expected_SHA256": row["SHA256"],

            "Current_SHA256": current_hash,

            "Passed": passed

        })

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "source_integrity_validation.csv",
        index=False
    )

    assert report["Passed"].all(), (
        "Research source integrity validation failed."
    )

    return report


# ==========================================================
# 3. LOAD BASELINE BENCHMARK
# ==========================================================

def load_benchmark():

    path = (
        BENCHMARK_DIR
        / "baseline_benchmark_settings.json"
    )

    with path.open("r", encoding="utf-8") as file:

        benchmark = json.load(file)

    assert benchmark["model_id"] == "Ridge_F6_log"

    assert benchmark["final_model_selected"] is False

    return benchmark


# ==========================================================
# 4. EVALUATE RANDOM FOREST CONFIGURATION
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

    print("\n" + "-" * 70)

    print("Evaluating:", model_id)

    print("-" * 70)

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

        predictions = fitted_pipeline.predict(X_val)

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

        feature_names = (

            fitted_pipeline
            .named_steps["preprocessor"]
            .get_feature_names_out()

        )

        # Retrieve the fitted Random Forest.
        # Log target models use TransformedTargetRegressor.

        fitted_model = (
            fitted_pipeline.named_steps["model"]
        )

        if target_mode == "log":

            forest = fitted_model.regressor_

        else:

            forest = fitted_model

        assert len(forest.estimators_) == 200

        importances = forest.feature_importances_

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

            "Trees": len(forest.estimators_),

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

        "Absolute_Error_INR":
            absolute_error,

        "Percentage_Error":
            absolute_error / actual * 100

    })

    return (

        pd.DataFrame(fold_records),

        oof_report,

        pd.DataFrame(importance_records),

        warning_records

    )


# ==========================================================
# 5. PRICE SEGMENT CLASSIFICATION
# ==========================================================

PRICE_SEGMENTS = [

    "Below 2 Lakh",

    "2-5 Lakh",

    "5-10 Lakh",

    "10-20 Lakh",

    "20 Lakh and Above"

]


def assign_price_segments(prices):

    return pd.cut(

        prices,

        bins=[

            0,

            200000,

            500000,

            1000000,

            2000000,

            np.inf

        ],

        labels=PRICE_SEGMENTS,

        right=False,

        include_lowest=True

    )


# ==========================================================
# 6. MODEL PERFORMANCE SUMMARY
# ==========================================================

def summarize_models(
    folds,
    oof,
    benchmark
):

    records = []

    baseline_mae = benchmark["mean_cv_mae_inr"]

    for model_id, group in folds.groupby("Model_ID"):

        predictions = oof.loc[
            oof["Model_ID"] == model_id
        ].copy()

        actual = predictions["Actual_Price_INR"]

        predicted = predictions["Predicted_Price_INR"]

        percentage_error = (
            predictions["Percentage_Error"]
        )

        metrics = calculate_metrics(
            actual,
            predicted
        )

        premium = predictions.loc[
            actual >= 2000000
        ]

        mean_mae = group["MAE_INR"].mean()

        records.append({

            "Model_ID": model_id,

            "Model": MODEL_NAME,

            "Feature_Configuration":
                group["Feature_Configuration"].iloc[0],

            "Target_Mode":
                group["Target_Mode"].iloc[0],

            "CV_Folds": len(group),

            "Mean_MAE_INR": mean_mae,

            "SD_MAE_INR":
                group["MAE_INR"].std(),

            "Mean_RMSE_INR":
                group["RMSE_INR"].mean(),

            "SD_RMSE_INR":
                group["RMSE_INR"].std(),

            "Mean_R2":
                group["R2"].mean(),

            "SD_R2":
                group["R2"].std(),

            "OOF_MAE_INR":
                metrics["MAE_INR"],

            "OOF_RMSE_INR":
                metrics["RMSE_INR"],

            "OOF_R2":
                metrics["R2"],

            "OOF_MAPE_Percentage":
                percentage_error.mean(),

            "Mean_Error_INR":
                (predicted - actual).mean(),

            "Median_Absolute_Error_INR":
                predictions["Absolute_Error_INR"].median(),

            "Within_10_Percent":
                (percentage_error <= 10).mean() * 100,

            "Within_20_Percent":
                (percentage_error <= 20).mean() * 100,

            "Within_30_Percent":
                (percentage_error <= 30).mean() * 100,

            "Severe_Error_Percentage":
                (percentage_error > 50).mean() * 100,

            "Premium_Records": len(premium),

            "Premium_MAE_INR":
                premium["Absolute_Error_INR"].mean(),

            "Premium_Mean_Error_INR": (

                premium["Predicted_Price_INR"]
                - premium["Actual_Price_INR"]

            ).mean(),

            "Negative_Predictions":
                int((predicted < 0).sum()),

            "Zero_Predictions":
                int((predicted == 0).sum()),

            "Mean_Training_MAE_INR":
                group["Training_MAE_INR"].mean(),

            "Mean_Training_R2":
                group["Training_R2"].mean(),

            "Mean_MAE_Gap_INR":
                group["MAE_Generalization_Gap_INR"].mean(),

            "Mean_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].mean(),

            "Total_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].sum(),

            "Training_Warnings":
                group["Training_Warnings"].sum(),

            "MAE_Improvement_vs_Benchmark_Percentage": (

                (baseline_mae - mean_mae)
                / baseline_mae * 100

            ),

            "Beats_Baseline_Benchmark":
                mean_mae < baseline_mae

        })

    summary = pd.DataFrame(records)

    summary = summary.sort_values(

        ["Mean_MAE_INR", "Mean_RMSE_INR"]

    ).reset_index(drop=True)

    summary.insert(

        0,

        "Rank",

        np.arange(1, len(summary) + 1)

    )

    return summary


# ==========================================================
# 7. RAW VERSUS LOG TARGET COMPARISON
# ==========================================================

def compare_target_modes(summary, folds):

    records = []

    for configuration in FEATURE_CONFIGURATIONS:

        group = summary.loc[

            summary["Feature_Configuration"]
            == configuration

        ]

        raw = group.loc[
            group["Target_Mode"] == "raw"
        ].iloc[0]

        log = group.loc[
            group["Target_Mode"] == "log"
        ].iloc[0]

        raw_folds = folds.loc[

            (folds["Feature_Configuration"] == configuration)

            & (folds["Target_Mode"] == "raw")

        ].sort_values("Fold")

        log_folds = folds.loc[

            (folds["Feature_Configuration"] == configuration)

            & (folds["Target_Mode"] == "log")

        ].sort_values("Fold")

        differences = (

            raw_folds["MAE_INR"].to_numpy()

            - log_folds["MAE_INR"].to_numpy()

        )

        records.append({

            "Feature_Configuration": configuration,

            "Raw_MAE_INR":
                raw["Mean_MAE_INR"],

            "Log_MAE_INR":
                log["Mean_MAE_INR"],

            "MAE_Improvement_Percentage": (

                (raw["Mean_MAE_INR"] - log["Mean_MAE_INR"])

                / raw["Mean_MAE_INR"] * 100

            ),

            "Raw_R2": raw["Mean_R2"],

            "Log_R2": log["Mean_R2"],

            "Raw_MAPE":
                raw["OOF_MAPE_Percentage"],

            "Log_MAPE":
                log["OOF_MAPE_Percentage"],

            "Raw_Premium_MAE_INR":
                raw["Premium_MAE_INR"],

            "Log_Premium_MAE_INR":
                log["Premium_MAE_INR"],

            "Folds_Improved":
                int((differences > 0).sum()),

            "Preferred_Target": (

                "log"

                if log["Mean_MAE_INR"] < raw["Mean_MAE_INR"]

                else "raw"

            )

        })

    return pd.DataFrame(records)


# ==========================================================
# 8. PRICE SEGMENT ERROR ANALYSIS
# ==========================================================

def analyze_price_segments(oof):

    data = oof.copy()

    data["Segment"] = assign_price_segments(
        data["Actual_Price_INR"]
    )

    records = []

    for (model_id, segment), group in data.groupby(

        ["Model_ID", "Segment"],

        observed=True

    ):

        actual = group["Actual_Price_INR"]

        predicted = group["Predicted_Price_INR"]

        records.append({

            "Model_ID": model_id,

            "Segment": str(segment),

            "Records": len(group),

            "MAE_INR":
                group["Absolute_Error_INR"].mean(),

            "RMSE_INR":
                np.sqrt(
                    np.mean((actual - predicted) ** 2)
                ),

            "MAPE_Percentage":
                group["Percentage_Error"].mean(),

            "Mean_Error_INR":
                (predicted - actual).mean(),

            "Within_20_Percent": (

                (group["Percentage_Error"] <= 20)
                .mean() * 100

            ),

            "Severe_Error_Percentage": (

                (group["Percentage_Error"] > 50)
                .mean() * 100

            )

        })

    return pd.DataFrame(records)


# ==========================================================
# 9. PAIRED COMPARISON AGAINST RIDGE BENCHMARK
# ==========================================================

def compare_with_baseline(oof, benchmark):

    path = (

        PROJECT_ROOT

        / "reports"

        / "target_transformation"

        / "target_oof_predictions.csv"

    )

    # The file name may differ in an earlier implementation.
    # Locate a compatible OOF prediction report if needed.

    if not path.is_file():

        candidates = sorted(

            path.parent.glob("*oof*.csv")

        )

        if len(candidates) != 1:

            raise FileNotFoundError(

                "Could not uniquely locate E03 OOF report."

            )

        path = candidates[0]

    baseline = pd.read_csv(path)

    if "Model_ID" not in baseline.columns:

        baseline["Model_ID"] = (

            baseline["Model"].astype(str)

            + "_"

            + baseline["Feature_Configuration"].astype(str)

            + "_"

            + baseline["Target_Mode"].astype(str)

        )

    baseline = baseline.loc[

        baseline["Model_ID"] == benchmark["model_id"]

    ].copy()

    assert len(baseline) == 5540

    assert baseline["Training_Row_Index"].is_unique

    baseline = baseline[[

        "Training_Row_Index",

        "Fold",

        "Actual_Price_INR",

        "Predicted_Price_INR"

    ]]

    baseline = baseline.rename(columns={

        "Fold": "Baseline_Fold",

        "Actual_Price_INR": "Baseline_Actual",

        "Predicted_Price_INR": "Baseline_Predicted"

    })

    baseline_mae = np.mean(

        np.abs(

            baseline["Baseline_Actual"]

            - baseline["Baseline_Predicted"]

        )

    )

    assert np.isclose(

        baseline_mae,

        benchmark["mean_cv_mae_inr"],

        rtol=1e-7

    )

    comparisons = []

    fold_comparisons = []

    for model_id, group in oof.groupby("Model_ID"):

        merged = group.merge(

            baseline,

            on="Training_Row_Index",

            validate="one_to_one"

        )

        assert len(merged) == len(baseline)

        assert np.array_equal(

            merged["Fold"],

            merged["Baseline_Fold"]

        )

        assert np.allclose(

            merged["Actual_Price_INR"],

            merged["Baseline_Actual"],

            rtol=0,

            atol=1e-8

        )

        merged["Baseline_AE"] = np.abs(

            merged["Baseline_Actual"]

            - merged["Baseline_Predicted"]

        )

        merged["AE_Reduction"] = (

            merged["Baseline_AE"]

            - merged["Absolute_Error_INR"]

        )

        fold_improvements = []

        for fold, fold_data in merged.groupby("Fold"):

            reduction = (
                fold_data["AE_Reduction"].mean()
            )

            fold_improvements.append(reduction)

            fold_comparisons.append({

                "Model_ID": model_id,

                "Fold": fold,

                "Baseline_MAE_INR":
                    fold_data["Baseline_AE"].mean(),

                "Random_Forest_MAE_INR":
                    fold_data["Absolute_Error_INR"].mean(),

                "MAE_Reduction_INR": reduction,

                "Improved": reduction > 0

            })

        premium = merged.loc[

            merged["Actual_Price_INR"] >= 2000000

        ]

        comparisons.append({

            "Model_ID": model_id,

            "Reference_Model": benchmark["model_id"],

            "Mean_AE_Reduction_INR":
                merged["AE_Reduction"].mean(),

            "Vehicles_Improved_Percentage": (

                (merged["AE_Reduction"] > 0)
                .mean() * 100

            ),

            "Folds_Improved":

                int(
                    (np.array(fold_improvements) > 0).sum()
                ),

            "Premium_MAE_Reduction_INR":
                premium["AE_Reduction"].mean()

        })

    return (

        pd.DataFrame(comparisons),

        pd.DataFrame(fold_comparisons)

    )


# ==========================================================
# 10. FEATURE IMPORTANCE ANALYSIS
# ==========================================================

def summarize_feature_importance(importances):

    records = []

    for model_id, group in importances.groupby("Model_ID"):

        # Some encoded categories may be absent in a fold.
        # Assign zero importance to absent encoded columns.

        matrix = group.pivot_table(

            index="Encoded_Feature",

            columns="Fold",

            values="Importance",

            aggfunc="sum",

            fill_value=0

        ).reindex(

            columns=range(1, CV_FOLDS + 1),

            fill_value=0

        )

        for feature, row in matrix.iterrows():

            records.append({

                "Model_ID": model_id,

                "Encoded_Feature": feature,

                "Mean_Importance": row.mean(),

                "SD_Importance": row.std(),

                "Importance_Type":
                    "Mean decrease in impurity"

            })

    report = pd.DataFrame(records)

    return report.sort_values(

        ["Model_ID", "Mean_Importance"],

        ascending=[True, False]

    )


# ==========================================================
# 11. BENCHMARK METRIC COMPARISON
# ==========================================================

def create_benchmark_comparison(summary):

    targets = pd.read_csv(

        BENCHMARK_DIR

        / "advanced_model_benchmark_targets.csv"

    )

    metric_mapping = {

        "Mean_CV_MAE_INR":
            "Mean_MAE_INR",

        "Mean_CV_RMSE_INR":
            "Mean_RMSE_INR",

        "Mean_CV_R2":
            "Mean_R2",

        "OOF_RMSE_INR":
            "OOF_RMSE_INR",

        "OOF_MAPE_Percentage":
            "OOF_MAPE_Percentage",

        "Absolute_Mean_Bias_INR":
            "Mean_Error_INR",

        "Within_20_Percent":
            "Within_20_Percent",

        "Severe_Error_Percentage":
            "Severe_Error_Percentage",

        "Premium_Segment_MAE_INR":
            "Premium_MAE_INR",

        "Negative_Predictions":
            "Negative_Predictions"

    }

    records = []

    for _, model in summary.iterrows():

        for _, target in targets.iterrows():

            metric = target["Metric"]

            baseline = float(
                target["Current_Benchmark"]
            )

            current = float(
                model[metric_mapping[metric]]
            )

            if metric == "Absolute_Mean_Bias_INR":

                current = abs(current)

            direction = target["Desired_Direction"]

            if direction == "Lower":

                improvement = baseline - current

            elif direction == "Higher":

                improvement = current - baseline

            else:

                improvement = baseline - current

            if np.isclose(
                current,
                baseline,
                rtol=1e-8,
                atol=1e-8
            ):

                status = "Equal"

            elif improvement > 0:

                status = "Improved"

            else:

                status = "Worse"

            records.append({

                "Model_ID": model["Model_ID"],

                "Metric": metric,

                "Baseline_Value": baseline,

                "Random_Forest_Value": current,

                "Desired_Direction": direction,

                "Improvement": improvement,

                "Status": status

            })

    return pd.DataFrame(records)


# ==========================================================
# 12. RESEARCH FIGURES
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

    benchmark

):

    ordered = summary.sort_values(
        "Mean_MAE_INR"
    )

    # Figure 1: MAE comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Mean_MAE_INR"],

        xerr=ordered["SD_MAE_INR"],

        capsize=4

    )

    ax.axvline(

        benchmark["mean_cv_mae_inr"],

        linestyle="--",

        color="red",

        label="Ridge F6 Log benchmark"

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean CV MAE (INR)")

    ax.set_title("Random Forest MAE Comparison")

    ax.legend()

    save_figure(fig, "01_mae_comparison.png")

    # Figure 2: RMSE comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Mean_RMSE_INR"]

    )

    ax.axvline(

        benchmark["mean_cv_rmse_inr"],

        linestyle="--",

        color="red",

        label="Baseline benchmark"

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean CV RMSE (INR)")

    ax.set_title("Random Forest RMSE Comparison")

    ax.legend()

    save_figure(fig, "02_rmse_comparison.png")

    # Figure 3: R-squared comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Mean_R2"]

    )

    ax.axvline(

        benchmark["mean_cv_r2"],

        linestyle="--",

        color="red",

        label="Baseline benchmark"

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean CV R-squared")

    ax.set_title("Random Forest R-squared Comparison")

    ax.legend()

    save_figure(fig, "03_r2_comparison.png")

    # Figure 4: Raw versus log MAE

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

    ax.set_title("Raw versus Log Target Performance")

    save_figure(fig, "04_raw_vs_log_target.png")

    # Figure 5: Cross-validation stability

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

    ax.set_title("Random Forest CV Stability")

    ax.legend(fontsize=8)

    save_figure(fig, "05_cv_stability.png")

    # Figure 6: Training versus validation

    fig, ax = plt.subplots(figsize=(12, 6))

    positions = np.arange(len(ordered))

    width = 0.35

    ax.bar(

        positions - width / 2,

        ordered["Mean_Training_MAE_INR"],

        width,

        label="Training MAE"

    )

    ax.bar(

        positions + width / 2,

        ordered["Mean_MAE_INR"],

        width,

        label="Validation MAE"

    )

    ax.set_xticks(positions)

    ax.set_xticklabels(

        ordered["Model_ID"],

        rotation=30,

        ha="right"

    )

    ax.set_ylabel("MAE (INR)")

    ax.set_title("Random Forest Generalization Gap")

    ax.legend()

    save_figure(fig, "06_generalization_gap.png")

    # Figure 7: Premium segment comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Premium_MAE_INR"]

    )

    targets = pd.read_csv(

        BENCHMARK_DIR

        / "advanced_model_benchmark_targets.csv"

    )

    premium_benchmark = targets.loc[

        targets["Metric"] == "Premium_Segment_MAE_INR",

        "Current_Benchmark"

    ].iloc[0]

    ax.axvline(

        premium_benchmark,

        linestyle="--",

        color="red",

        label="Baseline benchmark"

    )

    ax.invert_yaxis()

    ax.set_xlabel("Premium segment MAE (INR)")

    ax.set_title("Vehicles Priced 20 Lakh and Above")

    ax.legend()

    save_figure(fig, "07_premium_segment_mae.png")

    # Best Random Forest configuration

    best_id = ordered.iloc[0]["Model_ID"]

    best = oof.loc[
        oof["Model_ID"] == best_id
    ]

    # Figure 8: Actual versus predicted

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

    save_figure(fig, "08_best_actual_vs_predicted.png")

    # Figure 9: Residual analysis

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(

        best["Predicted_Price_INR"],

        best["Residual_INR"],

        alpha=0.35,

        s=12

    )

    ax.axhline(0, linestyle="--", color="red")

    ax.set_xlabel("Predicted price (INR)")

    ax.set_ylabel("Actual minus predicted (INR)")

    ax.set_title(best_id + " - Residual Analysis")

    save_figure(fig, "09_best_residual_analysis.png")

    # Figure 10: Segment error analysis

    segment = segments.loc[

        segments["Model_ID"] == best_id

    ].set_index("Segment").reindex(PRICE_SEGMENTS)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(

        segment.index,

        segment["MAE_INR"]

    )

    ax.tick_params(axis="x", rotation=20)

    ax.set_ylabel("MAE (INR)")

    ax.set_title(best_id + " - Price Segment Errors")

    save_figure(fig, "10_price_segment_errors.png")

    # Figure 11: Feature importance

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

    ax.set_title(best_id + " - Top 20 Encoded Features")

    save_figure(fig, "11_feature_importance.png")

    # Figure 12: Training time

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        ordered["Model_ID"],

        ordered["Mean_Fit_Time_Seconds"]

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean fold training time (seconds)")

    ax.set_title("Random Forest Computational Performance")

    save_figure(fig, "12_training_time.png")


# ==========================================================
# 13. VALIDATION TESTS
# ==========================================================

def validate_results(

    dataset,

    original,

    folds,

    oof,

    summary,

    segments,

    paired,

    paired_folds,

    importance,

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

    record(

        "Positive predictions",

        (oof["Predicted_Price_INR"] > 0).all()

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

        "Paired benchmark comparisons",

        len(paired) == 6

    )

    record(

        "Paired fold comparisons",

        len(paired_folds) == 30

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

        "Dataset unchanged",

        dataset.equals(original)

    )

    report = pd.DataFrame(tests)

    report.to_csv(

        REPORT_DIR / "random_forest_validation.csv",

        index=False

    )

    assert report["Passed"].all(), (

        "Random Forest experiment validation failed."

    )

    return report


# ==========================================================
# 14. MAIN EXECUTION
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

    print("=" * 75)

    print("INTELLIGENT USED CAR PRICE PREDICTION")

    print("PHASE 6.1: RANDOM FOREST REGRESSION")

    print("=" * 75)

    integrity = verify_source_manifest()

    benchmark = load_benchmark()

    dataset = load_training_data()

    original = dataset.copy(deep=True)

    model_definition = get_ensemble_models()[
        MODEL_NAME
    ]

    print("\nRandom Forest Parameters:")

    print(

        model_definition["estimator"].get_params()

    )

    fold_frames = []

    oof_frames = []

    importance_frames = []

    all_warnings = []

    for configuration in FEATURE_CONFIGURATIONS:

        for target_mode in TARGET_MODES:

            folds, oof, importance, warning_records = (

                evaluate_configuration(

                    dataset,

                    model_definition,

                    configuration,

                    target_mode

                )

            )

            fold_frames.append(folds)

            oof_frames.append(oof)

            importance_frames.append(importance)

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

    warning_report = pd.DataFrame(

        all_warnings,

        columns=[

            "Model_ID",

            "Fold",

            "Warning_Category",

            "Warning_Message"

        ]

    )

    summary = summarize_models(

        folds,

        oof,

        benchmark

    )

    target_comparison = compare_target_modes(

        summary,

        folds

    )

    segments = analyze_price_segments(oof)

    paired, paired_folds = compare_with_baseline(

        oof,

        benchmark

    )

    importance = summarize_feature_importance(

        raw_importance

    )

    benchmark_comparison = create_benchmark_comparison(

        summary

    )

    validation = validate_results(

        dataset,

        original,

        folds,

        oof,

        summary,

        segments,

        paired,

        paired_folds,

        importance,

        integrity,

        benchmark_comparison

    )

    reports = {

        "random_forest_fold_results.csv":
            folds,

        "random_forest_oof_predictions.csv":
            oof,

        "random_forest_model_comparison.csv":
            summary,

        "random_forest_target_comparison.csv":
            target_comparison,

        "random_forest_price_segment_analysis.csv":
            segments,

        "random_forest_paired_comparison.csv":
            paired,

        "random_forest_paired_fold_comparison.csv":
            paired_folds,

        "random_forest_fold_feature_importance.csv":
            raw_importance,

        "random_forest_feature_importance.csv":
            importance,

        "random_forest_benchmark_comparison.csv":
            benchmark_comparison,

        "random_forest_training_warnings.csv":
            warning_report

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

        benchmark

    )

    best = summary.iloc[0]

    best_metrics = benchmark_comparison.loc[

        benchmark_comparison["Model_ID"]

        == best["Model_ID"]

    ]

    # Save experimental settings, not a production model.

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

        "benchmark_model": benchmark["model_id"],

        "final_model_selected": False,

        "reserved_test_accessed": False

    }

    with (

        REPORT_DIR / "random_forest_settings.json"

    ).open("w", encoding="utf-8") as file:

        json.dump(

            settings,

            file,

            indent=4

        )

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

        "Source Fingerprints Verified":
            int(integrity["Passed"].sum()),

        "Validation Tests Passed":
            int(validation["Passed"].sum()),

        "Best Random Forest Model":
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

        "MAE Improvement vs Baseline Percentage":
            best["MAE_Improvement_vs_Benchmark_Percentage"],

        "Beats Baseline Benchmark":
            bool(best["Beats_Baseline_Benchmark"]),

        "Benchmark Metrics Improved":
            int(
                best_metrics["Status"].eq("Improved").sum()
            ),

        "Benchmark Metrics Equal":
            int(
                best_metrics["Status"].eq("Equal").sum()
            ),

        "Benchmark Metrics Worse":
            int(
                best_metrics["Status"].eq("Worse").sum()
            ),

        "Training Warnings": len(warning_report),

        "Research Figures Generated":
            len(list(FIGURE_DIR.glob("*.png"))),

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

        REPORT_DIR / "random_forest_experiment_summary.csv",

        index=False

    )

    print("\nRANDOM FOREST MODEL COMPARISON")

    print(

        summary[[

            "Rank",

            "Model_ID",

            "Mean_MAE_INR",

            "Mean_RMSE_INR",

            "Mean_R2",

            "MAE_Improvement_vs_Benchmark_Percentage"

        ]].round(4).to_string(index=False)

    )

    print("\nEXPERIMENT SUMMARY")

    print(

        experiment_summary.to_string(index=False)

    )

    print("\nReports saved to:", REPORT_DIR)

    print("\n" + "=" * 75)

    print("PHASE 6.1 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print("\nNEXT PHASE:")

    print("PHASE 6.2: GRADIENT BOOSTING REGRESSION")


if __name__ == "__main__":

    main()
