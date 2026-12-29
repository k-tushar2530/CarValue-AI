
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 5.2: FEATURE CONFIGURATION ABLATION STUDY
# Experiment: E02
# Level: MSc Data Science
# ==========================================================

import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import baseline_training as baseline

from preprocessing_pipeline import (
    FEATURE_CONFIGURATIONS,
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

EXPERIMENT_ID = "E02"
TARGET_MODE = "raw"

SELECTED_MODELS = [
    "Ridge",
    "Decision_Tree"
]

CONFIGURATIONS = [
    "F1", "F2", "F3",
    "F4", "F5", "F6"
]

REPORT_DIR = PROJECT_ROOT / "reports" / "ablation"
FIGURE_DIR = REPORT_DIR / "figures"

DPI = 300

COMPARISONS = [
    ("F1", "F2", "Torque specifications"),
    ("F1", "F3", "Vehicle model information"),
    ("F1", "F4", "Numerical transformations"),
    ("F1", "F5", "Combined feature engineering"),
    ("F5", "F6", "Full vehicle name information")
]


# ==========================================================
# 2. REUSE BASELINE EVALUATION FUNCTIONS
# ==========================================================

def evaluate_configuration(
    model_name,
    model_definition,
    configuration,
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
        baseline.TARGET_MODE = TARGET_MODE

        fold_report, oof_report, warning_records = (
            baseline.evaluate_model(
                model_name,
                model_definition,
                X,
                y,
                splits
            )
        )

    finally:

        for key, value in original_settings.items():
            setattr(baseline, key, value)

    oof_report.insert(0, "Experiment", EXPERIMENT_ID)

    oof_report["Feature_Configuration"] = configuration
    oof_report["Target_Mode"] = TARGET_MODE

    for warning in warning_records:
        warning["Feature_Configuration"] = configuration

    return fold_report, oof_report, warning_records


# ==========================================================
# 3. SUMMARIZE ABLATION PERFORMANCE
# ==========================================================

def summarize_ablation(fold_results, oof_results):

    records = []

    grouped = fold_results.groupby([
        "Model",
        "Feature_Configuration"
    ])

    for (model, configuration), group in grouped:

        oof = oof_results.loc[
            (oof_results["Model"] == model)
            & (
                oof_results["Feature_Configuration"]
                == configuration
            )
        ]

        metrics = baseline.calculate_metrics(
            oof["Actual_Price_INR"],
            oof["Predicted_Price_INR"]
        )

        records.append({

            "Model": model,

            "Feature_Configuration": configuration,

            "Description":
                FEATURE_CONFIGURATIONS[
                    configuration
                ]["description"],

            "CV_Folds": len(group),

            "Mean_Encoded_Features":
                group["Encoded_Features"].mean(),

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

            "Negative_Prediction_Percentage":
                metrics["Negative_Predictions"]
                / len(oof) * 100,

            "Zero_Predictions":
                metrics["Zero_Predictions"],

            "Mean_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].mean(),

            "Convergence_Warnings":
                group["Convergence_Warnings"].sum()

        })

    summary = pd.DataFrame(records)

    # Compare each configuration against the
    # corresponding model's F1 baseline.

    f1_mae = (
        summary.loc[
            summary["Feature_Configuration"] == "F1"
        ]
        .set_index("Model")["Mean_MAE_INR"]
    )

    summary["F1_Baseline_MAE_INR"] = (
        summary["Model"].map(f1_mae)
    )

    summary["MAE_Reduction_vs_F1_INR"] = (
        summary["F1_Baseline_MAE_INR"]
        - summary["Mean_MAE_INR"]
    )

    summary["MAE_Improvement_vs_F1_Percentage"] = (
        summary["MAE_Reduction_vs_F1_INR"]
        / summary["F1_Baseline_MAE_INR"]
    ) * 100

    summary = summary.sort_values([
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Model",
        "Feature_Configuration"
    ]).reset_index(drop=True)

    summary.insert(
        0,
        "Overall_Rank",
        np.arange(1, len(summary) + 1)
    )

    summary["Within_Model_Rank"] = (
        summary.groupby("Model").cumcount() + 1
    )

    return summary


# ==========================================================
# 4. PAIRED FEATURE CONTRIBUTION ANALYSIS
# ==========================================================

def analyze_feature_contributions(fold_results):

    comparison_records = []
    paired_records = []

    for model in SELECTED_MODELS:

        model_data = fold_results.loc[
            fold_results["Model"] == model
        ]

        for source, destination, contribution in COMPARISONS:

            source_data = (
                model_data.loc[
                    model_data["Feature_Configuration"]
                    == source
                ]
                .set_index("Fold")
                .sort_index()
            )

            destination_data = (
                model_data.loc[
                    model_data["Feature_Configuration"]
                    == destination
                ]
                .set_index("Fold")
                .sort_index()
            )

            assert source_data.index.equals(
                destination_data.index
            )

            differences = (
                source_data["MAE_INR"]
                - destination_data["MAE_INR"]
            )

            source_mae = source_data["MAE_INR"].mean()

            destination_mae = (
                destination_data["MAE_INR"].mean()
            )

            for fold, difference in differences.items():

                paired_records.append({

                    "Model": model,

                    "Comparison":
                        f"{source}_to_{destination}",

                    "Contribution": contribution,

                    "Fold": fold,

                    "Source_MAE_INR":
                        source_data.loc[fold, "MAE_INR"],

                    "Destination_MAE_INR":
                        destination_data.loc[
                            fold, "MAE_INR"
                        ],

                    "MAE_Reduction_INR": difference

                })

            comparison_records.append({

                "Model": model,

                "Source_Configuration": source,

                "Destination_Configuration":
                    destination,

                "Contribution": contribution,

                "Source_MAE_INR": source_mae,

                "Destination_MAE_INR":
                    destination_mae,

                "Mean_MAE_Reduction_INR":
                    differences.mean(),

                "SD_Paired_MAE_Difference":
                    differences.std(ddof=1),

                "MAE_Improvement_Percentage": (
                    (source_mae - destination_mae)
                    / source_mae
                ) * 100,

                "Mean_RMSE_Reduction_INR": (
                    source_data["RMSE_INR"].mean()
                    - destination_data["RMSE_INR"].mean()
                ),

                "Mean_R2_Change": (
                    destination_data["R2"].mean()
                    - source_data["R2"].mean()
                ),

                "Folds_Improved":
                    int((differences > 0).sum()),

                "Folds_Worsened":
                    int((differences < 0).sum()),

                "Folds_Unchanged":
                    int((differences == 0).sum()),

                "Total_Folds": len(differences)

            })

    return (
        pd.DataFrame(comparison_records),
        pd.DataFrame(paired_records)
    )


# ==========================================================
# 5. BASELINE REPRODUCIBILITY CHECK
# ==========================================================

def verify_f1_reproducibility(summary):

    previous = pd.read_csv(
        PROJECT_ROOT
        / "reports"
        / "baseline"
        / "baseline_model_comparison.csv"
    )

    records = []

    for model in SELECTED_MODELS:

        previous_row = previous.loc[
            previous["Model"] == model
        ].iloc[0]

        current_row = summary.loc[
            (summary["Model"] == model)
            & (summary["Feature_Configuration"] == "F1")
        ].iloc[0]

        for metric in [
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2"
        ]:

            old = float(previous_row[metric])
            new = float(current_row[metric])

            passed = np.isclose(
                old,
                new,
                rtol=1e-7,
                atol=1e-8
            )

            records.append({

                "Model": model,

                "Metric": metric,

                "Previous_E01_Value": old,

                "Current_E02_Value": new,

                "Absolute_Difference": abs(old - new),

                "Passed": bool(passed)

            })

    report = pd.DataFrame(records)

    report.to_csv(
        REPORT_DIR / "ablation_reproducibility_tests.csv",
        index=False
    )

    assert report["Passed"].all(), (
        "F1 results differ from E01. "
        "Check dataset ordering, model settings "
        "and software versions."
    )

    return report


# ==========================================================
# 6. FIGURE SAVING UTILITY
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
# 7. GENERATE RESEARCH FIGURES
# ==========================================================

def create_figures(
    summary,
    contributions,
    fold_results
):

    positions = np.arange(len(CONFIGURATIONS))
    width = 0.35

    metric_settings = [

        (
            "Mean_MAE_INR",
            "SD_MAE_INR",
            "Mean MAE (INR)",
            "01_ablation_mae.png"
        ),

        (
            "Mean_RMSE_INR",
            "SD_RMSE_INR",
            "Mean RMSE (INR)",
            "02_ablation_rmse.png"
        ),

        (
            "Mean_R2",
            "SD_R2",
            "Mean R-squared",
            "03_ablation_r2.png"
        )

    ]

    # ------------------------------------------------------
    # FIGURES 1-3: PERFORMANCE COMPARISON
    # ------------------------------------------------------

    for metric, deviation, label, filename in metric_settings:

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, model in enumerate(SELECTED_MODELS):

            data = (
                summary.loc[summary["Model"] == model]
                .set_index("Feature_Configuration")
                .reindex(CONFIGURATIONS)
            )

            ax.bar(
                positions + (i - 0.5) * width,
                data[metric],
                width,
                yerr=data[deviation],
                capsize=3,
                label=model.replace("_", " ")
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(CONFIGURATIONS)
        ax.set_ylabel(label)
        ax.set_xlabel("Feature configuration")
        ax.set_title(f"Feature Ablation: {label}")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        save_figure(fig, filename)

    # ------------------------------------------------------
    # FIGURE 4: IMPROVEMENT OVER F1
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 6))

    for model in SELECTED_MODELS:

        data = (
            summary.loc[summary["Model"] == model]
            .set_index("Feature_Configuration")
            .reindex(CONFIGURATIONS)
        )

        ax.plot(
            CONFIGURATIONS,
            data["MAE_Improvement_vs_F1_Percentage"],
            marker="o",
            label=model.replace("_", " ")
        )

    ax.axhline(0, linestyle="--")
    ax.set_ylabel("MAE improvement over F1 (%)")
    ax.set_xlabel("Feature configuration")
    ax.set_title("Feature Engineering Improvement")
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "04_improvement_over_f1.png")

    # ------------------------------------------------------
    # FIGURE 5: NEGATIVE PRICE PREDICTIONS
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, model in enumerate(SELECTED_MODELS):

        data = (
            summary.loc[summary["Model"] == model]
            .set_index("Feature_Configuration")
            .reindex(CONFIGURATIONS)
        )

        ax.bar(
            positions + (i - 0.5) * width,
            data["Negative_Prediction_Percentage"],
            width,
            label=model.replace("_", " ")
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(CONFIGURATIONS)
    ax.set_ylabel("Negative predictions (%)")
    ax.set_title("Economic Validity Across Feature Sets")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, "05_negative_predictions.png")

    # ------------------------------------------------------
    # FIGURE 6: GENERALIZATION GAP
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 6))

    for model in SELECTED_MODELS:

        data = (
            summary.loc[summary["Model"] == model]
            .set_index("Feature_Configuration")
            .reindex(CONFIGURATIONS)
        )

        ax.plot(
            CONFIGURATIONS,
            data["Mean_MAE_Gap_INR"],
            marker="o",
            label=model.replace("_", " ")
        )

    ax.set_ylabel("Validation minus training MAE (INR)")
    ax.set_xlabel("Feature configuration")
    ax.set_title("Generalization Gap Across Feature Sets")
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "06_generalization_gap.png")

    # ------------------------------------------------------
    # FIGURE 7: FEATURE CONTRIBUTION COMPARISON
    # ------------------------------------------------------

    data = contributions.copy()

    data["Label"] = (
        data["Model"].str.replace("_", " ")
        + ": "
        + data["Source_Configuration"]
        + " to "
        + data["Destination_Configuration"]
    )

    data = data.sort_values("MAE_Improvement_Percentage")

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        data["Label"],
        data["MAE_Improvement_Percentage"]
    )

    ax.axvline(0, linestyle="--")
    ax.set_xlabel("MAE improvement (%)")
    ax.set_title("Controlled Feature Contribution Analysis")
    ax.grid(axis="x", alpha=0.25)

    save_figure(fig, "07_feature_contributions.png")

    # ------------------------------------------------------
    # FIGURE 8: COMPLEXITY VERSUS PERFORMANCE
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 7))

    for model in SELECTED_MODELS:

        data = summary.loc[summary["Model"] == model]

        ax.scatter(
            data["Mean_Encoded_Features"],
            data["Mean_MAE_INR"],
            s=75,
            label=model.replace("_", " ")
        )

        for _, row in data.iterrows():

            ax.annotate(
                row["Feature_Configuration"],
                (
                    row["Mean_Encoded_Features"],
                    row["Mean_MAE_INR"]
                ),
                xytext=(5, 5),
                textcoords="offset points"
            )

    ax.set_xlabel("Mean encoded feature count")
    ax.set_ylabel("Mean MAE (INR)")
    ax.set_title("Feature Complexity versus Prediction Error")
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "08_complexity_vs_performance.png")

    # ------------------------------------------------------
    # FIGURES 9-10: FOLD STABILITY
    # ------------------------------------------------------

    for number, model in enumerate(
        SELECTED_MODELS,
        start=9
    ):

        fig, ax = plt.subplots(figsize=(12, 7))

        model_data = fold_results.loc[
            fold_results["Model"] == model
        ]

        for configuration in CONFIGURATIONS:

            data = model_data.loc[
                model_data["Feature_Configuration"]
                == configuration
            ].sort_values("Fold")

            ax.plot(
                data["Fold"],
                data["MAE_INR"],
                marker="o",
                label=configuration
            )

        ax.set_xticks(range(1, CV_FOLDS + 1))
        ax.set_xlabel("Cross-validation fold")
        ax.set_ylabel("MAE (INR)")

        ax.set_title(
            "Fold Stability: "
            + model.replace("_", " ")
        )

        ax.legend()
        ax.grid(alpha=0.25)

        save_figure(
            fig,
            f"{number:02d}_{model}_stability.png"
        )


# ==========================================================
# 8. VALIDATE EXPERIMENT INTEGRITY
# ==========================================================

def validate_results(
    dataset,
    fold_results,
    oof_results,
    summary
):

    combinations = (
        len(SELECTED_MODELS)
        * len(CONFIGURATIONS)
    )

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
            "Fold"
        ]
    ).any()

    assert not oof_results.duplicated(
        subset=[
            "Model",
            "Feature_Configuration",
            "Training_Row_Index"
        ]
    ).any()

    assert np.isfinite(
        oof_results["Predicted_Price_INR"]
    ).all()

    assert np.isfinite(
        summary[
            ["Mean_MAE_INR", "Mean_RMSE_INR", "Mean_R2"]
        ]
    ).all().all()

    assert np.allclose(
        summary["Mean_MAE_INR"],
        summary["OOF_MAE_INR"]
    )

    for _, group in oof_results.groupby([
        "Model",
        "Feature_Configuration"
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

    # Every configuration must use identical
    # validation fold assignments.

    fold_alignment = oof_results.groupby(
        "Training_Row_Index"
    )["Fold"].nunique()

    assert (fold_alignment == 1).all()

    print("\nAll ablation integrity checks passed.")


# ==========================================================
# 9. MAIN EXECUTION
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
    print("PHASE 5.2: FEATURE ABLATION STUDY")
    print("EXPERIMENT E02")
    print("=" * 75)

    # ------------------------------------------------------
    # A. LOAD TRAINING DATASET
    # ------------------------------------------------------

    dataset = load_training_data()

    original_dataset = dataset.copy(deep=True)

    X_reference, y_reference = prepare_xy(
        dataset,
        "F1"
    )

    splits = baseline.get_verified_cv_splits(
        X_reference,
        y_reference
    )

    registry = get_baseline_models()

    all_folds = []
    all_oof = []
    all_warnings = []

    print("\nTraining dataset:", dataset.shape)
    print("Reserved test dataset not loaded.")
    print("Cross-validation splits verified.")

    total = (
        len(SELECTED_MODELS)
        * len(CONFIGURATIONS)
    )

    completed = 0

    # ------------------------------------------------------
    # B. EXECUTE ALL MODEL-FEATURE COMBINATIONS
    # ------------------------------------------------------

    for configuration in CONFIGURATIONS:

        X, y = prepare_xy(
            dataset,
            configuration
        )

        pd.testing.assert_series_equal(
            y,
            y_reference
        )

        for model in SELECTED_MODELS:

            completed += 1

            print("\n" + "#" * 75)

            print(
                f"EXPERIMENT {completed}/{total}: "
                f"{model} | {configuration}"
            )

            print("Input features:", X.shape[1])
            print("#" * 75)

            folds, oof, warning_records = (
                evaluate_configuration(
                    model,
                    registry[model],
                    configuration,
                    X,
                    y,
                    splits
                )
            )

            all_folds.append(folds)
            all_oof.append(oof)
            all_warnings.extend(warning_records)

    # ------------------------------------------------------
    # C. AGGREGATE RESULTS
    # ------------------------------------------------------

    fold_results = pd.concat(
        all_folds,
        ignore_index=True
    )

    oof_results = pd.concat(
        all_oof,
        ignore_index=True
    )

    summary = summarize_ablation(
        fold_results,
        oof_results
    )

    contributions, paired_results = (
        analyze_feature_contributions(fold_results)
    )

    # ------------------------------------------------------
    # D. VALIDATE INTEGRITY AND REPRODUCIBILITY
    # ------------------------------------------------------

    validate_results(
        dataset,
        fold_results,
        oof_results,
        summary
    )

    reproducibility = verify_f1_reproducibility(
        summary
    )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    print("F1 baseline reproducibility passed.")

    # ------------------------------------------------------
    # E. SAVE RESEARCH REPORTS
    # ------------------------------------------------------

    reports = {

        "ablation_fold_results.csv":
            fold_results,

        "ablation_oof_predictions.csv":
            oof_results,

        "ablation_model_comparison.csv":
            summary,

        "feature_contribution_analysis.csv":
            contributions,

        "paired_fold_differences.csv":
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
            "Fold",
            "Warning_Category",
            "Warning_Message"
        ]
    )

    warning_report.to_csv(
        REPORT_DIR / "ablation_training_warnings.csv",
        index=False
    )

    best_per_model = summary.loc[
        summary["Within_Model_Rank"] == 1
    ].copy()

    best_per_model.to_csv(
        REPORT_DIR / "best_configuration_per_model.csv",
        index=False
    )

    # ------------------------------------------------------
    # F. GENERATE FIGURES
    # ------------------------------------------------------

    print("\nGenerating ablation figures...")

    create_figures(
        summary,
        contributions,
        fold_results
    )

    # ------------------------------------------------------
    # G. DISPLAY MODEL PERFORMANCE RANKING
    # ------------------------------------------------------

    display_columns = [

        "Overall_Rank",

        "Model",

        "Feature_Configuration",

        "Mean_MAE_INR",

        "Mean_RMSE_INR",

        "Mean_R2",

        "MAE_Improvement_vs_F1_Percentage",

        "Negative_Predictions"

    ]

    print("\n" + "=" * 75)
    print("FEATURE ABLATION PERFORMANCE RANKING")
    print("=" * 75)

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBEST CONFIGURATION PER MODEL")

    print(
        best_per_model[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nFEATURE CONTRIBUTION ANALYSIS")

    print(
        contributions[[
            "Model",
            "Source_Configuration",
            "Destination_Configuration",
            "MAE_Improvement_Percentage",
            "Folds_Improved"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # ------------------------------------------------------
    # H. EXPERIMENT SUMMARY
    # ------------------------------------------------------

    best = summary.iloc[0]

    elapsed = time.perf_counter() - start

    experiment_summary = pd.DataFrame({

        "Metric": [

            "Experiment",

            "Training Records",

            "Models Evaluated",

            "Feature Configurations",

            "Model Feature Combinations",

            "Total Model Fits",

            "Total OOF Predictions",

            "Feature Contribution Comparisons",

            "Paired Fold Comparisons",

            "Reproducibility Tests Passed",

            "Best Model",

            "Best Feature Configuration",

            "Best Mean MAE INR",

            "Best Mean RMSE INR",

            "Best Mean R2",

            "Best MAE Improvement vs F1 Percentage",

            "Best Negative Predictions",

            "Convergence Warnings",

            "Expected Figures Generated",

            "Dataset Modified",

            "Reserved Test Dataset Accessed",

            "Production Model Saved",

            "Total Runtime Seconds"

        ],

        "Value": [

            EXPERIMENT_ID,

            len(dataset),

            len(SELECTED_MODELS),

            len(CONFIGURATIONS),

            len(summary),

            len(fold_results),

            len(oof_results),

            len(contributions),

            len(paired_results),

            int(reproducibility["Passed"].sum()),

            best["Model"],

            best["Feature_Configuration"],

            best["Mean_MAE_INR"],

            best["Mean_RMSE_INR"],

            best["Mean_R2"],

            best["MAE_Improvement_vs_F1_Percentage"],

            best["Negative_Predictions"],

            int(summary["Convergence_Warnings"].sum()),

            10,

            False,

            False,

            False,

            elapsed

        ]

    })

    experiment_summary.to_csv(
        REPORT_DIR / "ablation_experiment_summary.csv",
        index=False
    )

    print("\nABLATION EXPERIMENT SUMMARY")

    print(
        experiment_summary.to_string(index=False)
    )

    print("\nReports saved to:", REPORT_DIR)
    print("Figures saved to:", FIGURE_DIR)

    print("\nOriginal dataset preserved.")
    print("Reserved test dataset not accessed.")
    print("No production model saved.")

    print("\n" + "=" * 75)
    print("PHASE 5.2 COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nNEXT PHASE:")
    print("RAW VS LOGARITHMIC TARGET COMPARISON")


if __name__ == "__main__":

    main()
