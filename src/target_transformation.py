
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 5.3: TARGET TRANSFORMATION STUDY
# Experiment: E03
# Level: MSc Data Science
# ==========================================================

import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import baseline_training as baseline
import feature_ablation as ablation

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy
)

from experiment_config import (
    PROJECT_ROOT,
    CV_FOLDS,
    get_baseline_models
)


# ==========================================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================================

EXPERIMENT_ID = "E03"

MODEL_CONFIGURATIONS = {
    "Ridge": ["F1", "F5", "F6"],
    "Decision_Tree": ["F1", "F2", "F5"]
}

TARGET_MODES = ["raw", "log"]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "target_transformation"
)

FIGURE_DIR = REPORT_DIR / "figures"

DPI = 300


# ==========================================================
# 2. MODEL EVALUATION
# ==========================================================

def evaluate_target_mode(
    model,
    model_definition,
    configuration,
    target_mode,
    X,
    y,
    splits
):

    original_settings = {
        "EXPERIMENT_ID": baseline.EXPERIMENT_ID,
        "FEATURE_CONFIGURATION":
            baseline.FEATURE_CONFIGURATION,
        "TARGET_MODE": baseline.TARGET_MODE
    }

    try:

        baseline.EXPERIMENT_ID = EXPERIMENT_ID
        baseline.FEATURE_CONFIGURATION = configuration
        baseline.TARGET_MODE = target_mode

        folds, oof, warning_records = (
            baseline.evaluate_model(
                model,
                model_definition,
                X,
                y,
                splits
            )
        )

    finally:

        for key, value in original_settings.items():
            setattr(baseline, key, value)

    oof.insert(0, "Experiment", EXPERIMENT_ID)

    oof["Feature_Configuration"] = configuration
    oof["Target_Mode"] = target_mode

    for warning in warning_records:

        warning["Feature_Configuration"] = configuration
        warning["Target_Mode"] = target_mode

    assert np.isfinite(
        oof["Predicted_Price_INR"]
    ).all()

    if target_mode == "log":

        assert (
            oof["Predicted_Price_INR"] > 0
        ).all(), (
            "Log-target model generated "
            "nonpositive predictions."
        )

    return folds, oof, warning_records


# ==========================================================
# 3. SUMMARIZE MODEL PERFORMANCE
# ==========================================================

def summarize_results(fold_results, oof_results):

    records = []

    grouped = fold_results.groupby([
        "Model",
        "Feature_Configuration",
        "Target_Mode"
    ])

    for (model, configuration, mode), group in grouped:

        oof = oof_results.loc[
            (oof_results["Model"] == model)
            & (
                oof_results["Feature_Configuration"]
                == configuration
            )
            & (oof_results["Target_Mode"] == mode)
        ]

        metrics = baseline.calculate_metrics(
            oof["Actual_Price_INR"],
            oof["Predicted_Price_INR"]
        )

        records.append({

            "Model": model,

            "Feature_Configuration": configuration,

            "Target_Mode": mode,

            "CV_Folds": len(group),

            "Mean_MAE_INR":
                group["MAE_INR"].mean(),

            "SD_MAE_INR":
                group["MAE_INR"].std(ddof=1),

            "Mean_RMSE_INR":
                group["RMSE_INR"].mean(),

            "SD_RMSE_INR":
                group["RMSE_INR"].std(ddof=1),

            "Mean_R2":
                group["R2"].mean(),

            "SD_R2":
                group["R2"].std(ddof=1),

            "OOF_MAE_INR":
                metrics["MAE_INR"],

            "OOF_RMSE_INR":
                metrics["RMSE_INR"],

            "OOF_R2":
                metrics["R2"],

            "OOF_MAPE_Percentage":
                metrics["MAPE_Percentage"],

            "OOF_Median_AE_INR":
                metrics["Median_AE_INR"],

            "OOF_Mean_Error_INR":
                metrics["Mean_Error_INR"],

            "Mean_Training_MAE_INR":
                group["Training_MAE_INR"].mean(),

            "Mean_MAE_Gap_INR":
                group[
                    "MAE_Generalization_Gap_INR"
                ].mean(),

            "Negative_Predictions":
                metrics["Negative_Predictions"],

            "Zero_Predictions":
                metrics["Zero_Predictions"],

            "Nonpositive_Predictions": (
                metrics["Negative_Predictions"]
                + metrics["Zero_Predictions"]
            ),

            "Negative_Prediction_Percentage": (
                metrics["Negative_Predictions"]
                / len(oof) * 100
            ),

            "Mean_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].mean(),

            "Convergence_Warnings":
                group["Convergence_Warnings"].sum()

        })

    summary = pd.DataFrame(records)

    summary = summary.sort_values([
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Model",
        "Feature_Configuration",
        "Target_Mode"
    ]).reset_index(drop=True)

    summary.insert(
        0,
        "Overall_Rank",
        np.arange(1, len(summary) + 1)
    )

    return summary


# ==========================================================
# 4. PAIRED RAW VS LOG COMPARISON
# ==========================================================

def compare_target_modes(summary, fold_results):

    comparisons = []
    paired_records = []

    for model, configurations in (
        MODEL_CONFIGURATIONS.items()
    ):

        for configuration in configurations:

            subset = summary.loc[
                (summary["Model"] == model)
                & (
                    summary["Feature_Configuration"]
                    == configuration
                )
            ].set_index("Target_Mode")

            raw = subset.loc["raw"]
            log = subset.loc["log"]

            folds = fold_results.loc[
                (fold_results["Model"] == model)
                & (
                    fold_results["Feature_Configuration"]
                    == configuration
                )
            ]

            raw_folds = (
                folds.loc[folds["Target_Mode"] == "raw"]
                .set_index("Fold")
                .sort_index()
            )

            log_folds = (
                folds.loc[folds["Target_Mode"] == "log"]
                .set_index("Fold")
                .sort_index()
            )

            assert raw_folds.index.equals(
                log_folds.index
            )

            differences = (
                raw_folds["MAE_INR"]
                - log_folds["MAE_INR"]
            )

            for fold, difference in differences.items():

                paired_records.append({

                    "Model": model,

                    "Feature_Configuration":
                        configuration,

                    "Fold": fold,

                    "Raw_MAE_INR":
                        raw_folds.loc[fold, "MAE_INR"],

                    "Log_MAE_INR":
                        log_folds.loc[fold, "MAE_INR"],

                    "MAE_Reduction_INR":
                        difference

                })

            mae_reduction = (
                raw["Mean_MAE_INR"]
                - log["Mean_MAE_INR"]
            )

            comparisons.append({

                "Model": model,

                "Feature_Configuration":
                    configuration,

                "Raw_MAE_INR":
                    raw["Mean_MAE_INR"],

                "Log_MAE_INR":
                    log["Mean_MAE_INR"],

                "MAE_Reduction_INR":
                    mae_reduction,

                "MAE_Improvement_Percentage": (
                    mae_reduction
                    / raw["Mean_MAE_INR"] * 100
                ),

                "Raw_RMSE_INR":
                    raw["Mean_RMSE_INR"],

                "Log_RMSE_INR":
                    log["Mean_RMSE_INR"],

                "RMSE_Improvement_Percentage": (
                    (
                        raw["Mean_RMSE_INR"]
                        - log["Mean_RMSE_INR"]
                    )
                    / raw["Mean_RMSE_INR"] * 100
                ),

                "Raw_R2":
                    raw["Mean_R2"],

                "Log_R2":
                    log["Mean_R2"],

                "R2_Change": (
                    log["Mean_R2"]
                    - raw["Mean_R2"]
                ),

                "Raw_Negative_Predictions":
                    int(raw["Negative_Predictions"]),

                "Log_Negative_Predictions":
                    int(log["Negative_Predictions"]),

                "Negative_Predictions_Eliminated": (
                    int(raw["Negative_Predictions"])
                    - int(log["Negative_Predictions"])
                ),

                "Raw_Mean_Error_INR":
                    raw["OOF_Mean_Error_INR"],

                "Log_Mean_Error_INR":
                    log["OOF_Mean_Error_INR"],

                "Raw_MAPE_Percentage":
                    raw["OOF_MAPE_Percentage"],

                "Log_MAPE_Percentage":
                    log["OOF_MAPE_Percentage"],

                "SD_Paired_MAE_Difference":
                    differences.std(ddof=1),

                "Folds_Improved":
                    int((differences > 0).sum()),

                "Folds_Worsened":
                    int((differences < 0).sum()),

                "Folds_Unchanged":
                    int((differences == 0).sum()),

                "Total_Folds": len(differences),

                "Preferred_Target_by_MAE": (
                    "log" if mae_reduction > 0
                    else "raw" if mae_reduction < 0
                    else "tie"
                )

            })

    return (
        pd.DataFrame(comparisons),
        pd.DataFrame(paired_records)
    )


# ==========================================================
# 5. VERIFY RAW TARGET REPRODUCIBILITY
# ==========================================================

def verify_raw_reproducibility(summary):

    previous = pd.read_csv(
        PROJECT_ROOT
        / "reports"
        / "ablation"
        / "ablation_model_comparison.csv"
    )

    records = []

    raw_results = summary.loc[
        summary["Target_Mode"] == "raw"
    ]

    for _, current in raw_results.iterrows():

        model = current["Model"]
        configuration = current["Feature_Configuration"]

        reference = previous.loc[
            (previous["Model"] == model)
            & (
                previous["Feature_Configuration"]
                == configuration
            )
        ]

        assert len(reference) == 1

        reference = reference.iloc[0]

        for metric in [
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2"
        ]:

            old = float(reference[metric])
            new = float(current[metric])

            passed = np.isclose(
                old,
                new,
                rtol=1e-7,
                atol=1e-8
            )

            records.append({

                "Model": model,

                "Feature_Configuration":
                    configuration,

                "Metric": metric,

                "Previous_E02_Value": old,

                "Current_E03_Value": new,

                "Absolute_Difference":
                    abs(old - new),

                "Passed": bool(passed)

            })

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "target_reproducibility_tests.csv",
        index=False
    )

    assert report["Passed"].all(), (
        "Raw target results differ from E02."
    )

    return report


# ==========================================================
# 6. TARGET DISTRIBUTION ANALYSIS
# ==========================================================

def analyze_target_distribution(dataset):

    raw = dataset["selling_price"].astype(float)

    assert (raw > 0).all()

    log = np.log(raw)

    assert np.isfinite(log).all()

    records = []

    for name, values in [
        ("Raw_Price", raw),
        ("Natural_Log_Price", log)
    ]:

        values = pd.Series(values)

        records.append({

            "Target": name,

            "Records": len(values),

            "Mean": values.mean(),

            "Median": values.median(),

            "Standard_Deviation": values.std(),

            "Minimum": values.min(),

            "Maximum": values.max(),

            "Skewness": values.skew(),

            "Excess_Kurtosis": values.kurt()

        })

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "target_distribution_analysis.csv",
        index=False
    )

    return raw, log, report


# ==========================================================
# 7. FIGURE SAVING UTILITY
# ==========================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 8. GENERATE RESEARCH FIGURES
# ==========================================================

def create_figures(
    raw_target,
    log_target,
    comparisons,
    oof_results
):

    # Figure 1: Raw price distribution

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(raw_target, bins=60)

    ax.set_xlabel("Selling price (INR)")
    ax.set_ylabel("Frequency")
    ax.set_title("Original Selling Price Distribution")
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "01_raw_target_distribution.png")

    # Figure 2: Log price distribution

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(log_target, bins=60)

    ax.set_xlabel("Natural logarithm of selling price")
    ax.set_ylabel("Frequency")
    ax.set_title("Logarithmic Selling Price Distribution")
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "02_log_target_distribution.png")

    data = comparisons.copy()

    labels = (
        data["Model"].str.replace("_", " ")
        + " - "
        + data["Feature_Configuration"]
    )

    positions = np.arange(len(data))
    width = 0.35

    # Figures 3-7: Raw vs log comparisons

    metric_settings = [

        (
            "Raw_MAE_INR",
            "Log_MAE_INR",
            "MAE (INR)",
            "03_raw_vs_log_mae.png"
        ),

        (
            "Raw_RMSE_INR",
            "Log_RMSE_INR",
            "RMSE (INR)",
            "04_raw_vs_log_rmse.png"
        ),

        (
            "Raw_R2",
            "Log_R2",
            "Mean R-squared",
            "05_raw_vs_log_r2.png"
        ),

        (
            "Raw_Negative_Predictions",
            "Log_Negative_Predictions",
            "Negative predictions",
            "06_negative_prediction_comparison.png"
        ),

        (
            "Raw_MAPE_Percentage",
            "Log_MAPE_Percentage",
            "MAPE (%)",
            "07_raw_vs_log_mape.png"
        )

    ]

    for raw_col, log_col, ylabel, filename in (
        metric_settings
    ):

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(
            positions - width / 2,
            data[raw_col],
            width,
            label="Raw target"
        )

        ax.bar(
            positions + width / 2,
            data[log_col],
            width,
            label="Log target"
        )

        ax.set_xticks(positions)

        ax.set_xticklabels(
            labels,
            rotation=25,
            ha="right"
        )

        ax.set_ylabel(ylabel)
        ax.set_title(f"Target Transformation: {ylabel}")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        save_figure(fig, filename)

    # Figure 8: MAE improvement

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        labels,
        data["MAE_Improvement_Percentage"]
    )

    ax.axvline(0, linestyle="--")
    ax.set_xlabel("MAE improvement from log target (%)")
    ax.set_title("Effect of Logarithmic Target Transformation")
    ax.grid(axis="x", alpha=0.25)

    save_figure(fig, "08_log_target_improvement.png")

    # Figure 9: Prediction bias

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        positions - width / 2,
        data["Raw_Mean_Error_INR"],
        width,
        label="Raw target"
    )

    ax.bar(
        positions + width / 2,
        data["Log_Mean_Error_INR"],
        width,
        label="Log target"
    )

    ax.axhline(0, linestyle="--")
    ax.set_xticks(positions)

    ax.set_xticklabels(
        labels,
        rotation=25,
        ha="right"
    )

    ax.set_ylabel("Mean predicted minus actual price (INR)")
    ax.set_title("Prediction Bias: Raw versus Log Target")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, "09_prediction_bias.png")

    # Figures 10-15: Residual comparisons

    number = 10

    for model, configurations in (
        MODEL_CONFIGURATIONS.items()
    ):

        for configuration in configurations:

            subset = oof_results.loc[
                (oof_results["Model"] == model)
                & (
                    oof_results["Feature_Configuration"]
                    == configuration
                )
            ]

            raw_residuals = subset.loc[
                subset["Target_Mode"] == "raw",
                "Residual_INR"
            ]

            log_residuals = subset.loc[
                subset["Target_Mode"] == "log",
                "Residual_INR"
            ]

            combined = np.concatenate([
                raw_residuals.to_numpy(),
                log_residuals.to_numpy()
            ])

            bins = np.histogram_bin_edges(
                combined,
                bins=60
            )

            fig, ax = plt.subplots(figsize=(11, 6))

            ax.hist(
                raw_residuals,
                bins=bins,
                alpha=0.55,
                label="Raw target"
            )

            ax.hist(
                log_residuals,
                bins=bins,
                alpha=0.55,
                label="Log target"
            )

            ax.axvline(0, linestyle="--")
            ax.set_xlabel("Actual minus predicted price (INR)")
            ax.set_ylabel("Frequency")

            ax.set_title(
                f"Residual Comparison: "
                f"{model} - {configuration}"
            )

            ax.legend()

            save_figure(
                fig,
                f"{number:02d}_{model}_{configuration}_residuals.png"
            )

            number += 1


# ==========================================================
# 9. VALIDATE EXPERIMENT INTEGRITY
# ==========================================================

def validate_results(
    dataset,
    fold_results,
    oof_results,
    summary
):

    combinations = sum(
        len(configurations)
        for configurations in MODEL_CONFIGURATIONS.values()
    ) * len(TARGET_MODES)

    assert len(summary) == combinations

    assert len(fold_results) == (
        combinations * CV_FOLDS
    )

    assert len(oof_results) == (
        combinations * len(dataset)
    )

    assert not fold_results.duplicated(
        subset=[
            "Model",
            "Feature_Configuration",
            "Target_Mode",
            "Fold"
        ]
    ).any()

    assert not oof_results.duplicated(
        subset=[
            "Model",
            "Feature_Configuration",
            "Target_Mode",
            "Training_Row_Index"
        ]
    ).any()

    assert np.isfinite(
        oof_results["Predicted_Price_INR"]
    ).all()

    assert np.allclose(
        summary["Mean_MAE_INR"],
        summary["OOF_MAE_INR"]
    )

    for _, group in oof_results.groupby([
        "Model",
        "Feature_Configuration",
        "Target_Mode"
    ]):

        ordered = group.sort_values(
            "Training_Row_Index"
        )

        assert len(ordered) == len(dataset)

        assert np.array_equal(
            ordered["Training_Row_Index"],
            np.arange(len(dataset))
        )

        assert np.array_equal(
            ordered["Actual_Price_INR"],
            dataset["selling_price"].to_numpy()
        )

    fold_alignment = oof_results.groupby(
        "Training_Row_Index"
    )["Fold"].nunique()

    assert (fold_alignment == 1).all()

    log_predictions = oof_results.loc[
        oof_results["Target_Mode"] == "log",
        "Predicted_Price_INR"
    ]

    assert (log_predictions > 0).all()

    print("\nAll target transformation checks passed.")


# ==========================================================
# 10. MAIN EXECUTION
# ==========================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    start = time.perf_counter()

    print("=" * 75)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 5.3: TARGET TRANSFORMATION")
    print("EXPERIMENT E03")
    print("=" * 75)

    # A. Load training dataset only

    dataset = load_training_data()

    original_dataset = dataset.copy(deep=True)

    X_reference, y_reference = prepare_xy(
        dataset,
        "F1"
    )

    assert (y_reference > 0).all()

    splits = baseline.get_verified_cv_splits(
        X_reference,
        y_reference
    )

    registry = get_baseline_models()

    raw_target, log_target, distribution = (
        analyze_target_distribution(dataset)
    )

    print("\nTraining dataset:", dataset.shape)
    print("Reserved test dataset not loaded.")

    print("\nTARGET DISTRIBUTION ANALYSIS")

    print(
        distribution.round(4).to_string(index=False)
    )

    all_folds = []
    all_oof = []
    all_warnings = []

    # B. Train raw and logarithmic models

    total = sum(
        len(configurations)
        for configurations in MODEL_CONFIGURATIONS.values()
    ) * len(TARGET_MODES)

    completed = 0

    for model, configurations in (
        MODEL_CONFIGURATIONS.items()
    ):

        for configuration in configurations:

            X, y = prepare_xy(
                dataset,
                configuration
            )

            pd.testing.assert_series_equal(
                y,
                y_reference
            )

            for mode in TARGET_MODES:

                completed += 1

                print("\n" + "#" * 75)

                print(
                    f"EXPERIMENT {completed}/{total}: "
                    f"{model} | {configuration} | {mode}"
                )

                print("#" * 75)

                folds, oof, warning_records = (
                    evaluate_target_mode(
                        model,
                        registry[model],
                        configuration,
                        mode,
                        X,
                        y,
                        splits
                    )
                )

                all_folds.append(folds)
                all_oof.append(oof)
                all_warnings.extend(warning_records)

    # C. Aggregate results

    fold_results = pd.concat(
        all_folds,
        ignore_index=True
    )

    oof_results = pd.concat(
        all_oof,
        ignore_index=True
    )

    summary = summarize_results(
        fold_results,
        oof_results
    )

    comparisons, paired_results = (
        compare_target_modes(
            summary,
            fold_results
        )
    )

    # D. Validate experiment

    validate_results(
        dataset,
        fold_results,
        oof_results,
        summary
    )

    reproducibility = (
        verify_raw_reproducibility(summary)
    )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    print("Raw target reproducibility passed.")

    # E. Save reports

    reports = {

        "target_fold_results.csv":
            fold_results,

        "target_oof_predictions.csv":
            oof_results,

        "target_model_comparison.csv":
            summary,

        "raw_vs_log_comparison.csv":
            comparisons,

        "target_paired_fold_differences.csv":
            paired_results

    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False
        )

    warning_report = pd.DataFrame(
        all_warnings,
        columns=[
            "Model",
            "Feature_Configuration",
            "Target_Mode",
            "Fold",
            "Warning_Category",
            "Warning_Message"
        ]
    )

    warning_report.to_csv(
        REPORT_DIR / "target_training_warnings.csv",
        index=False
    )

    best_per_model = (
        summary.groupby("Model", sort=False)
        .head(1)
        .copy()
    )

    best_per_model.to_csv(
        REPORT_DIR / "best_target_per_model.csv",
        index=False
    )

    # F. Generate research figures

    print("\nGenerating target transformation figures...")

    create_figures(
        raw_target,
        log_target,
        comparisons,
        oof_results
    )

    # G. Display performance ranking

    display_columns = [
        "Overall_Rank",
        "Model",
        "Feature_Configuration",
        "Target_Mode",
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Mean_R2",
        "Negative_Predictions"
    ]

    print("\n" + "=" * 75)
    print("TARGET TRANSFORMATION PERFORMANCE RANKING")
    print("=" * 75)

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nRAW VS LOG TARGET COMPARISON")

    print(
        comparisons[[
            "Model",
            "Feature_Configuration",
            "Raw_MAE_INR",
            "Log_MAE_INR",
            "MAE_Improvement_Percentage",
            "Folds_Improved",
            "Preferred_Target_by_MAE"
        ]].round(4).to_string(index=False)
    )

    # H. Experiment summary

    best = summary.iloc[0]

    raw_predictions = oof_results.loc[
        oof_results["Target_Mode"] == "raw",
        "Predicted_Price_INR"
    ]

    log_predictions = oof_results.loc[
        oof_results["Target_Mode"] == "log",
        "Predicted_Price_INR"
    ]

    elapsed = time.perf_counter() - start

    summary_values = {

        "Experiment": EXPERIMENT_ID,

        "Training Records": len(dataset),

        "Models Evaluated":
            len(MODEL_CONFIGURATIONS),

        "Target Modes": len(TARGET_MODES),

        "Model Feature Target Combinations":
            len(summary),

        "Total Model Fits":
            len(fold_results),

        "Total OOF Predictions":
            len(oof_results),

        "Raw vs Log Comparisons":
            len(comparisons),

        "Paired Fold Comparisons":
            len(paired_results),

        "Reproducibility Tests Passed":
            int(reproducibility["Passed"].sum()),

        "Raw Target Skewness":
            raw_target.skew(),

        "Log Target Skewness":
            log_target.skew(),

        "Raw Negative Predictions":
            int((raw_predictions < 0).sum()),

        "Log Negative Predictions":
            int((log_predictions < 0).sum()),

        "Log Nonpositive Predictions":
            int((log_predictions <= 0).sum()),

        "Comparisons Improved by Log Target":
            int(
                (
                    comparisons["MAE_Improvement_Percentage"]
                    > 0
                ).sum()
            ),

        "Best Model":
            best["Model"],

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

        "Best Negative Predictions":
            best["Negative_Predictions"],

        "Convergence Warnings":
            int(summary["Convergence_Warnings"].sum()),

        "Expected Figures Generated": 15,

        "Dataset Modified": False,

        "Reserved Test Dataset Accessed": False,

        "Production Model Saved": False,

        "Total Runtime Seconds": elapsed

    }

    experiment_summary = pd.DataFrame(
        list(summary_values.items()),
        columns=["Metric", "Value"]
    )

    experiment_summary.to_csv(
        REPORT_DIR / "target_experiment_summary.csv",
        index=False
    )

    print("\nTARGET TRANSFORMATION EXPERIMENT SUMMARY")

    print(
        experiment_summary.to_string(index=False)
    )

    print("\nReports saved to:", REPORT_DIR)
    print("Figures saved to:", FIGURE_DIR)

    print("\nOriginal training dataset preserved.")
    print("Reserved test dataset not accessed.")
    print("No production model saved.")

    print("\n" + "=" * 75)
    print("PHASE 5.3 COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nNEXT PHASE:")
    print("RESIDUAL AND PREDICTION ERROR ANALYSIS")


if __name__ == "__main__":

    main()
