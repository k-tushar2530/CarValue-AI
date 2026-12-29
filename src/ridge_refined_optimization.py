
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 7.1B.1:
Fine-Grained Ridge Regularization Optimization

Experiment: E05-Ridge-Refined
MSc Data Science Research Project

Reuses the verified Phase 7.1B implementation.
"""

import hashlib
import json
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

import ridge_optimization as ridge

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
)

from experiment_config import (
    PROJECT_ROOT,
    CV_FOLDS,
    RANDOM_STATE,
)

from baseline_training import (
    get_verified_cv_splits,
    calculate_metrics,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

EXPERIMENT_ID = "E05-Ridge-Refined"

MODEL_ID = "Ridge_F6_log_refined"

PREVIOUS_MODEL_ID = "Ridge_F6_log_tuned"

RF_MODEL_ID = "Random_Forest_F6_log_tuned"

FEATURE_CONFIGURATION = "F6"

TARGET_MODE = "log"

ALPHA_VALUES = [
    0.001,
    0.01,
    0.03,
    0.1,
    0.3,
    1.0,
    3.0,
]

INNER_FOLDS = 3

PREVIOUS_ALPHA = 0.1

ORIGINAL_ALPHA = 10.0

DPI = 300

PREVIOUS_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "ridge"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "ridge_refined"
)

FIGURE_DIR = REPORT_DIR / "figures"


def save_csv(dataframe, filename):

    dataframe.to_csv(
        REPORT_DIR / filename,
        index=False,
    )


# ============================================================
# 2. SOURCE INTEGRITY
# ============================================================

def capture_previous_sources():

    paths = [
        PREVIOUS_DIR
        / "optimized_model_summary.csv",

        PREVIOUS_DIR
        / "optimized_oof_predictions.csv",

        PREVIOUS_DIR
        / "optimized_fold_results.csv",

        PREVIOUS_DIR
        / "alpha_performance_summary.csv",

        PREVIOUS_DIR
        / "hyperparameter_search_results.csv",

        PREVIOUS_DIR
        / "best_parameters_by_fold.csv",

        PREVIOUS_DIR
        / "coefficient_stability.csv",

        PREVIOUS_DIR
        / "exploratory_ensemble_analysis.csv",

        PREVIOUS_DIR
        / "optimization_validation.csv",

        PREVIOUS_DIR
        / "optimization_settings.json",

        PREVIOUS_DIR
        / "optimization_source_manifest.csv",

        PROJECT_ROOT
        / "src"
        / "ridge_optimization.py",

        PROJECT_ROOT
        / "src"
        / "ridge_refined_optimization.py",
    ]

    records = []

    for path in paths:

        assert path.exists(), (
            f"Missing source file: {path}"
        )

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "SHA256": ridge.sha256_file(path),
        })

    return pd.DataFrame(records)


def verify_previous_experiment():

    validation = pd.read_csv(
        PREVIOUS_DIR
        / "optimization_validation.csv"
    )

    passed = (
        validation["Passed"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    assert len(validation) == 35

    assert passed.all(), (
        "Previous Ridge validation failed."
    )

    manifest = pd.read_csv(
        PREVIOUS_DIR
        / "optimization_source_manifest.csv"
    )

    records = []

    for row in manifest.itertuples(index=False):

        path = PROJECT_ROOT / row.Relative_Path

        current = (
            ridge.sha256_file(path)
            if path.exists()
            else "MISSING"
        )

        records.append({
            "Relative_Path": row.Relative_Path,
            "Expected_SHA256": row.SHA256,
            "Current_SHA256": current,
            "Passed": current == row.SHA256,
        })

    result = pd.DataFrame(records)

    save_csv(
        result,
        "previous_ridge_source_integrity.csv",
    )

    assert result["Passed"].all(), (
        "Previous Ridge source integrity failed."
    )

    return result


# ============================================================
# 3. LOAD PREVIOUS BENCHMARK
# ============================================================

def load_previous_benchmark():

    summary = pd.read_csv(
        PREVIOUS_DIR
        / "optimized_model_summary.csv"
    ).iloc[0]

    predictions = pd.read_csv(
        PREVIOUS_DIR
        / "optimized_oof_predictions.csv"
    ).sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    previous_blend = pd.read_csv(
        PREVIOUS_DIR
        / "exploratory_ensemble_analysis.csv"
    ).iloc[0]

    assert summary["Model_ID"] == (
        PREVIOUS_MODEL_ID
    )

    assert len(predictions) == 5540

    assert predictions[
        "Training_Row_Index"
    ].is_unique

    assert np.isclose(
        predictions["Absolute_Error_INR"].mean(),
        summary["Mean_MAE_INR"],
    )

    return (
        summary,
        predictions,
        previous_blend,
    )


# ============================================================
# 4. REUSE VERIFIED NESTED OPTIMIZATION
# ============================================================

def run_refined_search(
    X,
    y,
    outer_splits,
):

    # Temporarily update the existing module's
    # experiment settings.
    #
    # The original Python file is not modified.

    overrides = {
        "EXPERIMENT_ID": EXPERIMENT_ID,
        "MODEL_ID": MODEL_ID,
        "FEATURE_CONFIGURATION":
            FEATURE_CONFIGURATION,
        "TARGET_MODE": TARGET_MODE,
        "ALPHA_VALUES": ALPHA_VALUES,
        "BASELINE_ALPHA": PREVIOUS_ALPHA,
        "INNER_FOLDS": INNER_FOLDS,
        "REPORT_DIR": REPORT_DIR,
        "FIGURE_DIR": FIGURE_DIR,
    }

    original_settings = {
        key: getattr(ridge, key)
        for key in overrides
    }

    try:

        for key, value in overrides.items():

            setattr(ridge, key, value)

        results = ridge.run_nested_optimization(
            X,
            y,
            outer_splits,
        )

    finally:

        for key, value in (
            original_settings.items()
        ):

            setattr(ridge, key, value)

    return results


# ============================================================
# 5. SUMMARIZE REFINED PERFORMANCE
# ============================================================

def summarize_refined_model(
    folds,
    predictions,
):

    summary = ridge.summarize_performance(
        folds,
        predictions,
    )

    summary["Model_ID"] = MODEL_ID

    return summary


# ============================================================
# 6. REGULARIZATION ANALYSIS
# ============================================================

def analyze_refined_alphas(
    search_results,
    best_parameters,
):

    old_alpha = ridge.BASELINE_ALPHA

    try:

        ridge.BASELINE_ALPHA = PREVIOUS_ALPHA

        (
            alpha_summary,
            selection,
            inner_comparison,
        ) = ridge.analyze_alpha_stability(
            search_results,
            best_parameters,
        )

    finally:

        ridge.BASELINE_ALPHA = old_alpha

    alpha_summary[
        "Is_Previous_Leading_Alpha"
    ] = (
        alpha_summary["Alpha"]
        == PREVIOUS_ALPHA
    )

    alpha_summary[
        "Is_Lower_Search_Boundary"
    ] = (
        alpha_summary["Alpha"]
        == min(ALPHA_VALUES)
    )

    alpha_summary[
        "Is_Upper_Search_Boundary"
    ] = (
        alpha_summary["Alpha"]
        == max(ALPHA_VALUES)
    )

    return (
        alpha_summary,
        selection,
        inner_comparison,
    )


# ============================================================
# 7. REPRODUCIBILITY OF SHARED ALPHA VALUES
# ============================================================

def verify_shared_alpha_results(
    search_results,
):

    previous = pd.read_csv(
        PREVIOUS_DIR
        / "hyperparameter_search_results.csv"
    )

    shared_alphas = sorted(
        set(previous["Alpha"])
        .intersection(ALPHA_VALUES)
    )

    assert shared_alphas == [0.1, 1.0]

    columns = [
        "Outer_Fold",
        "Alpha",
        "Mean_Inner_MAE_INR",
        "Mean_Inner_RMSE_INR",
        "Mean_Inner_R2",
        "Inner_Fold_1_MAE",
        "Inner_Fold_2_MAE",
        "Inner_Fold_3_MAE",
    ]

    comparison = previous[
        previous["Alpha"].isin(shared_alphas)
    ][columns].merge(

        search_results[
            search_results["Alpha"]
            .isin(shared_alphas)
        ][columns],

        on=["Outer_Fold", "Alpha"],

        suffixes=("_Previous", "_Refined"),

        validate="one_to_one",
    )

    assert len(comparison) == (
        CV_FOLDS * len(shared_alphas)
    )

    metrics = columns[2:]

    for metric in metrics:

        comparison[
            f"{metric}_Difference"
        ] = (
            comparison[f"{metric}_Refined"]
            - comparison[f"{metric}_Previous"]
        )

        comparison[
            f"{metric}_Passed"
        ] = np.isclose(
            comparison[f"{metric}_Refined"],
            comparison[f"{metric}_Previous"],
            rtol=1e-8,
            atol=1e-8,
        )

    passed_columns = [
        f"{metric}_Passed"
        for metric in metrics
    ]

    comparison["Passed"] = (
        comparison[passed_columns]
        .all(axis=1)
    )

    save_csv(
        comparison,
        "shared_alpha_reproducibility.csv",
    )

    assert comparison["Passed"].all(), (
        "Shared alpha reproducibility failed."
    )

    return comparison


# ============================================================
# 8. BENCHMARK COMPARISON
# ============================================================

def create_model_comparison(
    original,
    previous,
    refined,
    rf,
):

    records = []

    for name, summary in [
        ("Ridge_F6_log", original),
        (PREVIOUS_MODEL_ID, previous),
        (MODEL_ID, refined),
        (RF_MODEL_ID, rf),
    ]:

        records.append({
            "Model_ID": name,

            "Mean_MAE_INR":
                summary["Mean_MAE_INR"],

            "Mean_RMSE_INR":
                summary["Mean_RMSE_INR"],

            "Mean_R2":
                summary["Mean_R2"],

            "OOF_MAPE_Percentage":
                summary["OOF_MAPE_Percentage"],

            "Absolute_Mean_Bias_INR":
                summary["Absolute_Mean_Bias_INR"],

            "Premium_MAE_INR":
                summary["Premium_MAE_INR"],

            "Within_20_Percent":
                summary["Within_20_Percent"],

            "Severe_Error_Percentage":
                summary["Severe_Error_Percentage"],

            "Negative_Predictions":
                summary["Negative_Predictions"],
        })

    result = pd.DataFrame(records)

    result = result.sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    result.insert(
        0,
        "Rank",
        np.arange(1, len(result) + 1),
    )

    result["MAE_Improvement_vs_Original_Ridge"] = (
        (
            original["Mean_MAE_INR"]
            - result["Mean_MAE_INR"]
        )
        / original["Mean_MAE_INR"]
        * 100
    )

    return result


# ============================================================
# 9. COEFFICIENT STABILITY COMPARISON
# ============================================================

def compare_coefficient_stability(
    refined_coefficients,
):

    previous = pd.read_csv(
        PREVIOUS_DIR
        / "coefficient_stability.csv"
    )

    previous = previous[
        previous["Folds_Present"] == CV_FOLDS
    ]

    refined = refined_coefficients[
        refined_coefficients["Folds_Present"]
        == CV_FOLDS
    ]

    columns = [
        "Encoded_Feature",
        "Mean_Coefficient",
        "SD_Coefficient",
        "Mean_Absolute_Coefficient",
        "Sign_Consistency_Percentage",
    ]

    result = previous[columns].merge(
        refined[columns],

        on="Encoded_Feature",

        suffixes=("_Previous", "_Refined"),

        validate="one_to_one",
    )

    result["Coefficient_Change"] = (
        result["Mean_Coefficient_Refined"]
        - result["Mean_Coefficient_Previous"]
    )

    result["Absolute_Coefficient_Change"] = (
        result["Coefficient_Change"].abs()
    )

    result["Mean_Sign_Changed"] = (
        np.sign(
            result["Mean_Coefficient_Previous"]
        )
        != np.sign(
            result["Mean_Coefficient_Refined"]
        )
    )

    result["SD_Change"] = (
        result["SD_Coefficient_Refined"]
        - result["SD_Coefficient_Previous"]
    )

    return result.sort_values(
        "Absolute_Coefficient_Change",
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# 10. EXPLORATORY HYBRID COMPARISON
# ============================================================

def evaluate_refined_blend(
    predictions,
    rf_predictions,
    previous_blend,
):

    old_model_id = ridge.MODEL_ID

    try:

        ridge.MODEL_ID = MODEL_ID

        refined_blend = (
            ridge.analyze_ensemble_diversity(
                predictions,
                rf_predictions,
            )
        )

    finally:

        ridge.MODEL_ID = old_model_id

    refined = refined_blend.iloc[0]

    records = []

    for name, result in [
        (
            "Optimized_Ridge_RF_Equal_Weight",
            previous_blend,
        ),
        (
            "Refined_Ridge_RF_Equal_Weight",
            refined,
        ),
    ]:

        records.append({
            "Ensemble": name,

            "Ridge_Model":
                result["Ridge_Model"],

            "Random_Forest_Model":
                result["Random_Forest_Model"],

            "Ridge_Weight":
                result["Ridge_Weight"],

            "Random_Forest_Weight":
                result["Random_Forest_Weight"],

            "Residual_Correlation":
                result["Residual_Correlation"],

            "MAE_INR":
                result["Blend_MAE_INR"],

            "Pooled_RMSE_INR":
                result["Blend_RMSE_INR"],

            "Pooled_R2":
                result["Blend_R2"],

            "MAPE_Percentage":
                result["Blend_MAPE_Percentage"],

            "Mean_Error_INR":
                result["Blend_Mean_Error_INR"],

            "Premium_MAE_INR":
                result["Blend_Premium_MAE_INR"],

            "Exploratory_Only": True,

            "Weights_Optimized": False,
        })

    comparison = pd.DataFrame(records)

    comparison[
        "MAE_Improvement_vs_Previous_Blend"
    ] = (
        (
            previous_blend["Blend_MAE_INR"]
            - comparison["MAE_INR"]
        )
        / previous_blend["Blend_MAE_INR"]
        * 100
    )

    return refined_blend, comparison


# ============================================================
# 11. SEARCH BOUNDARY DIAGNOSTICS
# ============================================================

def analyze_search_boundaries(
    alpha_summary,
    best_parameters,
):

    best_alpha = float(
        alpha_summary.iloc[0]["Alpha"]
    )

    lower_count = int(
        best_parameters["Selected_Alpha"]
        .eq(min(ALPHA_VALUES)).sum()
    )

    upper_count = int(
        best_parameters["Selected_Alpha"]
        .eq(max(ALPHA_VALUES)).sum()
    )

    boundary = (
        best_alpha == min(ALPHA_VALUES)
        or best_alpha == max(ALPHA_VALUES)
    )

    return pd.DataFrame([{
        "Best_Aggregated_Alpha": best_alpha,

        "Minimum_Tested_Alpha":
            min(ALPHA_VALUES),

        "Maximum_Tested_Alpha":
            max(ALPHA_VALUES),

        "Best_Alpha_At_Boundary":
            boundary,

        "Lower_Boundary_Folds":
            lower_count,

        "Upper_Boundary_Folds":
            upper_count,

        "Interior_Selection_Folds":
            CV_FOLDS - lower_count - upper_count,

        "Global_Optimum_Established":
            False,

        "Final_Alpha_Frozen":
            False,
    }])


# ============================================================
# 12. RESEARCH VISUALIZATIONS
# ============================================================

def create_figures(
    alpha_summary,
    search_results,
    best_parameters,
    model_comparison,
    paired_folds,
    coefficients,
    coefficient_comparison,
    segments,
    blend_comparison,
    predictions,
    previous_predictions,
):

    sns.set_theme(style="whitegrid")

    generated = []

    def save(fig, filename):

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / filename,
            dpi=DPI,
            bbox_inches="tight",
        )

        plt.close(fig)

        generated.append(filename)

    # --------------------------------------------------------
    # Figure 1: refined alpha performance
    # --------------------------------------------------------

    ordered = alpha_summary.sort_values("Alpha")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(
        ordered["Alpha"],
        ordered["Mean_Inner_MAE_INR"],
        yerr=ordered["SD_Inner_MAE_INR"],
        marker="o",
        capsize=4,
    )

    ax.axvline(
        PREVIOUS_ALPHA,
        linestyle="--",
        label="Previous leading alpha",
    )

    ax.set_xscale("log")

    ax.set_xlabel("Alpha (log scale)")

    ax.set_ylabel("Mean Inner MAE (INR)")

    ax.set_title(
        "Fine-Grained Ridge Regularization"
    )

    ax.legend()

    save(fig, "01_refined_alpha_performance.png")

    # --------------------------------------------------------
    # Figure 2: combined alpha search
    # --------------------------------------------------------

    previous = pd.read_csv(
        PREVIOUS_DIR
        / "alpha_performance_summary.csv"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        previous.sort_values("Alpha")["Alpha"],
        previous.sort_values("Alpha")[
            "Mean_Inner_MAE_INR"
        ],
        marker="o",
        label="Original search",
    )

    ax.plot(
        ordered["Alpha"],
        ordered["Mean_Inner_MAE_INR"],
        marker="s",
        label="Refined search",
    )

    ax.set_xscale("log")

    ax.set_xlabel("Alpha (log scale)")

    ax.set_ylabel("Mean Inner MAE (INR)")

    ax.set_title(
        "Original and Refined Alpha Search"
    )

    ax.legend()

    save(fig, "02_combined_alpha_search.png")

    # --------------------------------------------------------
    # Figure 3: training and validation performance
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        ordered["Alpha"],
        ordered["Mean_Training_MAE_INR"],
        marker="o",
        label="Inner training",
    )

    ax.plot(
        ordered["Alpha"],
        ordered["Mean_Inner_MAE_INR"],
        marker="o",
        label="Inner validation",
    )

    ax.set_xscale("log")

    ax.set_xlabel("Alpha")

    ax.set_ylabel("MAE (INR)")

    ax.set_title(
        "Regularization and Generalization"
    )

    ax.legend()

    save(fig, "03_refined_generalization.png")

    # --------------------------------------------------------
    # Figure 4: inner search heatmap
    # --------------------------------------------------------

    matrix = search_results.pivot(
        index="Alpha",
        columns="Outer_Fold",
        values="Mean_Inner_MAE_INR",
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        matrix / 1000,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        ax=ax,
    )

    ax.set_title(
        "Refined Inner MAE (Thousands of INR)"
    )

    save(fig, "04_refined_search_heatmap.png")

    # --------------------------------------------------------
    # Figure 5: alpha selection frequency
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=ordered,
        x="Alpha",
        y="Times_Selected",
        ax=ax,
    )

    ax.set_ylim(0, CV_FOLDS + 0.5)

    ax.set_title(
        "Refined Alpha Selection Frequency"
    )

    save(fig, "05_alpha_selection_frequency.png")

    # --------------------------------------------------------
    # Figure 6: individual model comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=model_comparison,
        x="Mean_MAE_INR",
        y="Model_ID",
        ax=ax,
    )

    ax.set_title(
        "Original, Optimized and Refined Models"
    )

    save(fig, "06_model_mae_comparison.png")

    # --------------------------------------------------------
    # Figure 7: paired fold comparison
    # --------------------------------------------------------

    previous_folds = paired_folds[
        paired_folds["Reference_Model"]
        == PREVIOUS_MODEL_ID
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    previous_folds.set_index("Fold")[[
        "Reference_MAE_INR",
        "Tuned_MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_ylabel("MAE (INR)")

    ax.set_title(
        "Optimized versus Refined Ridge"
    )

    save(fig, "07_paired_fold_comparison.png")

    # --------------------------------------------------------
    # Figure 8: coefficient norm
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=best_parameters,
        x="Outer_Fold",
        y="Coefficient_L2_Norm",
        ax=ax,
    )

    ax.set_title(
        "Refined Ridge Coefficient L2 Norm"
    )

    save(fig, "08_coefficient_norm.png")

    # --------------------------------------------------------
    # Figure 9: coefficient stability
    # --------------------------------------------------------

    stable = coefficients[
        coefficients["Folds_Present"] == CV_FOLDS
    ].head(20)

    fig, ax = plt.subplots(figsize=(12, 9))

    stable.sort_values(
        "Mean_Coefficient"
    ).plot.barh(
        x="Encoded_Feature",
        y="Mean_Coefficient",
        xerr="SD_Coefficient",
        legend=False,
        ax=ax,
    )

    ax.axvline(0, linestyle="--")

    ax.set_title(
        "Refined Ridge Stable Coefficients"
    )

    save(fig, "09_refined_coefficients.png")

    # --------------------------------------------------------
    # Figure 10: coefficient changes
    # --------------------------------------------------------

    top_changes = coefficient_comparison.head(15)

    fig, ax = plt.subplots(figsize=(12, 9))

    top_changes.set_index("Encoded_Feature")[[
        "Mean_Coefficient_Previous",
        "Mean_Coefficient_Refined",
    ]].plot.barh(ax=ax)

    ax.set_title(
        "Largest Changes in Mean Coefficients"
    )

    save(fig, "10_coefficient_changes.png")

    # --------------------------------------------------------
    # Figure 11: price segment comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(14, 7))

    sns.barplot(
        data=segments,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID",
        order=ridge.PRICE_LABELS,
        ax=ax,
    )

    ax.tick_params(axis="x", rotation=20)

    ax.set_title(
        "Price Segment Performance Comparison"
    )

    save(fig, "11_price_segment_comparison.png")

    # --------------------------------------------------------
    # Figure 12: residual distribution
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.histplot(
        previous_predictions["Residual_INR"],
        bins=70,
        element="step",
        fill=False,
        label="Optimized Ridge",
        ax=ax,
    )

    sns.histplot(
        predictions["Residual_INR"],
        bins=70,
        element="step",
        fill=False,
        label="Refined Ridge",
        ax=ax,
    )

    ax.axvline(0, linestyle="--")

    ax.legend()

    ax.set_title(
        "Optimized and Refined Ridge Residuals"
    )

    save(fig, "12_residual_comparison.png")

    # --------------------------------------------------------
    # Figure 13: actual versus predicted
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        predictions["Actual_Price_INR"],
        predictions["Predicted_Price_INR"],
        alpha=0.35,
        s=12,
    )

    maximum = max(
        predictions["Actual_Price_INR"].max(),
        predictions["Predicted_Price_INR"].max(),
    )

    ax.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
    )

    ax.set_xlabel("Actual Price (INR)")

    ax.set_ylabel("Predicted Price (INR)")

    ax.set_title(
        "Refined Ridge Actual versus Predicted"
    )

    save(fig, "13_actual_vs_predicted.png")

    # --------------------------------------------------------
    # Figure 14: exploratory ensemble comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=blend_comparison,
        x="MAE_INR",
        y="Ensemble",
        ax=ax,
    )

    ax.set_title(
        "Fixed Equal-Weight Ensemble Comparison"
    )

    save(fig, "14_exploratory_blend_comparison.png")

    # --------------------------------------------------------
    # Figure 15: prediction reliability
    # --------------------------------------------------------

    thresholds = np.arange(0, 101, 5)

    fig, ax = plt.subplots(figsize=(10, 6))

    for data, label in [
        (previous_predictions, "Optimized Ridge"),
        (predictions, "Refined Ridge"),
    ]:

        reliability = [
            data["Percentage_Error"]
            .le(threshold).mean() * 100

            for threshold in thresholds
        ]

        ax.plot(
            thresholds,
            reliability,
            marker="o",
            label=label,
        )

    ax.set_xlabel(
        "Absolute Percentage Error Threshold"
    )

    ax.set_ylabel(
        "Vehicles Within Threshold (%)"
    )

    ax.set_title(
        "Prediction Reliability Comparison"
    )

    ax.legend()

    save(fig, "15_prediction_reliability.png")

    return generated


# ============================================================
# 13. FINAL VALIDATION
# ============================================================

def validate_results(
    dataset,
    original_dataset,
    y,
    outer_splits,
    folds,
    predictions,
    search_results,
    best_parameters,
    split_audit,
    coefficients,
    coefficient_summary,
    alpha_summary,
    reproducibility,
    paired_folds,
    segments,
    model_comparison,
    blend_comparison,
    integrity,
    previous_integrity,
    fingerprints_before,
    fingerprints_after,
    inner_comparison,
    boundary,
):

    checks = []

    def check(name, passed):

        checks.append({
            "Test": name,
            "Passed": bool(passed),
        })

    check(
        "Training record count",
        len(dataset) == 5540,
    )

    check(
        "Previous ensemble source integrity",
        integrity["Passed"].all(),
    )

    check(
        "Previous Ridge source integrity",
        previous_integrity["Passed"].all(),
    )

    check(
        "Previous reports and scripts unchanged",
        fingerprints_before.equals(
            fingerprints_after
        ),
    )

    check(
        "Training dataset unchanged",
        dataset.equals(original_dataset),
    )

    check(
        "Expected outer folds",
        len(folds) == CV_FOLDS,
    )

    check(
        "Expected inner split audits",
        len(split_audit)
        == CV_FOLDS * INNER_FOLDS,
    )

    check(
        "No inner or outer overlap",
        split_audit["Passed"].all(),
    )

    check(
        "Expected search candidates",
        set(alpha_summary["Alpha"])
        == set(ALPHA_VALUES),
    )

    check(
        "Expected search result records",
        len(search_results)
        == CV_FOLDS * len(ALPHA_VALUES),
    )

    check(
        "Complete candidate coverage per fold",
        all(
            set(group["Alpha"])
            == set(ALPHA_VALUES)

            for _, group in
            search_results.groupby("Outer_Fold")
        ),
    )

    check(
        "One selected candidate per fold",
        search_results.groupby("Outer_Fold")[
            "Selected"
        ].sum().eq(1).all(),
    )

    check(
        "Previous alpha retained per fold",
        search_results.groupby("Outer_Fold")[
            "Is_Original_Benchmark"
        ].sum().eq(1).all(),
    )

    check(
        "Complete selected parameters",
        len(best_parameters) == CV_FOLDS,
    )

    check(
        "Selected alpha values valid",
        best_parameters["Selected_Alpha"]
        .isin(ALPHA_VALUES).all(),
    )

    check(
        "Complete OOF predictions",
        len(predictions) == len(dataset),
    )

    check(
        "Unique OOF row positions",
        predictions["Training_Row_Index"]
        .is_unique,
    )

    check(
        "Complete row alignment",
        np.array_equal(
            predictions["Training_Row_Index"],
            np.arange(len(dataset)),
        ),
    )

    check(
        "Actual prices match training data",
        np.array_equal(
            predictions["Actual_Price_INR"],
            y.to_numpy(),
        ),
    )

    expected_folds = np.zeros(
        len(dataset),
        dtype=int,
    )

    for fold, (_, val_idx) in enumerate(
        outer_splits,
        start=1,
    ):

        expected_folds[val_idx] = fold

    check(
        "Original fold assignments retained",
        np.array_equal(
            predictions["Fold"],
            expected_folds,
        ),
    )

    check(
        "Finite predictions",
        np.isfinite(
            predictions["Predicted_Price_INR"]
        ).all(),
    )

    check(
        "Positive predictions",
        predictions["Predicted_Price_INR"]
        .gt(0).all(),
    )

    check(
        "Residual reconstruction",
        np.allclose(
            predictions["Residual_INR"],
            predictions["Actual_Price_INR"]
            - predictions["Predicted_Price_INR"],
        ),
    )

    check(
        "Absolute error reconstruction",
        np.allclose(
            predictions["Absolute_Error_INR"],
            predictions["Residual_INR"].abs(),
        ),
    )

    check(
        "Mean and pooled MAE agreement",
        np.isclose(
            folds["MAE_INR"].mean(),
            predictions["Absolute_Error_INR"]
            .mean(),
        ),
    )

    check(
        "Shared alpha comparison count",
        len(reproducibility) == 10,
    )

    check(
        "Shared alpha reproducibility",
        reproducibility["Passed"].all(),
    )

    check(
        "Paired fold comparison coverage",
        len(paired_folds) == CV_FOLDS * 3,
    )

    check(
        "Price segment coverage",
        segments["Model_ID"].nunique() == 4
        and segments.groupby("Model_ID")[
            "Records"
        ].sum().eq(len(dataset)).all(),
    )

    check(
        "Finite coefficients",
        np.isfinite(
            coefficients["Coefficient"]
        ).all(),
    )

    check(
        "Unique fold-feature coefficients",
        not coefficients.duplicated(
            ["Outer_Fold", "Encoded_Feature"]
        ).any(),
    )

    check(
        "Coefficient counts match fold features",
        np.array_equal(
            coefficients.groupby("Outer_Fold")
            .size().sort_index().to_numpy(),

            folds.sort_values("Outer_Fold")[
                "Encoded_Features"
            ].to_numpy(),
        ),
    )

    check(
        "Coefficient stability coverage",
        coefficient_summary["Folds_Present"]
        .between(1, CV_FOLDS).all(),
    )

    check(
        "Alpha selection frequency complete",
        alpha_summary["Times_Selected"].sum()
        == CV_FOLDS,
    )

    check(
        "Selected inner MAE not worse than alpha 0.1",
        inner_comparison["Inner_MAE_Reduction_INR"]
        .ge(-1e-5).all(),
    )

    check(
        "Four individual models compared",
        len(model_comparison) == 4
        and model_comparison["Model_ID"].is_unique,
    )

    check(
        "Two exploratory ensembles compared",
        len(blend_comparison) == 2,
    )

    check(
        "Fixed equal ensemble weights",
        np.allclose(
            blend_comparison["Ridge_Weight"],
            0.5,
        )
        and np.allclose(
            blend_comparison[
                "Random_Forest_Weight"
            ],
            0.5,
        ),
    )

    check(
        "Ensemble weights not optimized",
        not blend_comparison[
            "Weights_Optimized"
        ].any(),
    )

    check(
        "Finite ensemble metrics",
        np.isfinite(
            blend_comparison[[
                "MAE_INR",
                "Pooled_RMSE_INR",
                "Pooled_R2",
                "MAPE_Percentage",
            ]].to_numpy(dtype=float)
        ).all(),
    )

    check(
        "Search boundary audit complete",
        len(boundary) == 1
        and not boundary[
            "Final_Alpha_Frozen"
        ].any(),
    )

    result = pd.DataFrame(checks)

    save_csv(
        result,
        "refined_optimization_validation.csv",
    )

    assert result["Passed"].all(), (
        "Refined optimization validation failed."
    )

    return result


# ============================================================
# 14. RESEARCH REPORT
# ============================================================

def generate_research_report(
    refined,
    previous,
    original,
    rf,
    alpha_summary,
    best_parameters,
    blend_comparison,
    boundary,
    validation,
):

    improvement = (
        previous["Mean_MAE_INR"]
        - refined["Mean_MAE_INR"]
    ) / previous["Mean_MAE_INR"] * 100

    best_alpha = alpha_summary.iloc[0]["Alpha"]

    lines = [
        "# Fine-Grained Ridge Optimization",
        "",
        "## Phase 7.1B.1",
        "",
        "## Methodology",
        "",
        "- Feature configuration: F6",
        "- Target: natural logarithm",
        "- Outer folds: 5",
        "- Inner folds: 3",
        "- Alpha candidates: "
        "0.001, 0.01, 0.03, 0.1, 0.3, 1, 3",
        "- Total model fits: 110",
        "- Primary metric: MAE in INR",
        "",
        "## Results",
        "",
        f"- Original Ridge MAE: INR "
        f"{original['Mean_MAE_INR']:,.2f}",
        f"- Previous optimized Ridge MAE: INR "
        f"{previous['Mean_MAE_INR']:,.2f}",
        f"- Refined Ridge MAE: INR "
        f"{refined['Mean_MAE_INR']:,.2f}",
        f"- Improvement over previous: "
        f"{improvement:.4f}%",
        f"- Refined RMSE: INR "
        f"{refined['Mean_RMSE_INR']:,.2f}",
        f"- Refined mean R2: "
        f"{refined['Mean_R2']:.6f}",
        f"- Optimized Random Forest MAE: INR "
        f"{rf['Mean_MAE_INR']:,.2f}",
        "",
        "## Regularization",
        "",
        f"- Best aggregated alpha: {best_alpha}",
        f"- Best alpha at search boundary: "
        f"{boundary.iloc[0]['Best_Alpha_At_Boundary']}",
        "",
    ]

    for row in best_parameters.itertuples(
        index=False
    ):

        lines.append(
            f"- Fold {row.Outer_Fold}: "
            f"alpha={row.Selected_Alpha}, "
            f"MAE=INR {row.Outer_MAE_INR:,.2f}"
        )

    lines.extend([
        "",
        "## Exploratory Ensemble Comparison",
        "",
    ])

    for row in blend_comparison.itertuples(
        index=False
    ):

        lines.append(
            f"- {row.Ensemble}: "
            f"MAE=INR {row.MAE_INR:,.2f}"
        )

    lines.extend([
        "",
        "## Validation",
        "",
        f"- Tests passed: "
        f"{validation['Passed'].sum()}"
        f"/{len(validation)}",
        "",
        "## Limitations",
        "",
        "- Refined search was motivated by earlier "
        "cross-validation results.",
        "- Reusing outer folds can introduce "
        "adaptive model-selection bias.",
        "- Very small alpha values may produce "
        "unstable coefficients.",
        "- Coefficient comparisons are descriptive.",
        "- Equal-weight blends are exploratory.",
        "- No final model or alpha was frozen.",
        "- Reserved test evaluation was not performed.",
    ])

    (
        REPORT_DIR
        / "RIDGE_REFINED_RESEARCH_REPORT.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 15. MAIN EXPERIMENT
# ============================================================

def main():

    start = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.1B.1: REFINED RIDGE OPTIMIZATION"
    )

    print("=" * 75)

    # Redirect the reused integrity report
    # to the new experiment directory.

    old_report_dir = ridge.REPORT_DIR

    try:

        ridge.REPORT_DIR = REPORT_DIR

        integrity = (
            ridge.verify_previous_manifest()
        )

    finally:

        ridge.REPORT_DIR = old_report_dir

    previous_integrity = (
        verify_previous_experiment()
    )

    fingerprints_before = (
        capture_previous_sources()
    )

    save_csv(
        fingerprints_before,
        "refined_source_manifest.csv",
    )

    (
        original,
        original_predictions,
        rf_summary,
        rf_predictions,
    ) = ridge.load_benchmarks()

    (
        previous,
        previous_predictions,
        previous_blend,
    ) = load_previous_benchmark()

    dataset = load_training_data()

    original_dataset = dataset.copy(deep=True)

    X, y = prepare_xy(
        dataset,
        FEATURE_CONFIGURATION,
    )

    outer_splits = get_verified_cv_splits(
        X,
        y,
    )

    print(
        f"Training records: {len(dataset):,}"
    )

    print(
        f"Alpha candidates: {ALPHA_VALUES}"
    )

    print(
        f"Previous optimized Ridge MAE: "
        f"INR {previous['Mean_MAE_INR']:,.2f}"
    )

    (
        folds,
        predictions,
        search_results,
        best_parameters,
        split_audit,
        coefficients,
        training_warnings,
    ) = run_refined_search(
        X,
        y,
        outer_splits,
    )

    refined = summarize_refined_model(
        folds,
        predictions,
    )

    (
        alpha_summary,
        selection,
        inner_comparison,
    ) = analyze_refined_alphas(
        search_results,
        best_parameters,
    )

    reproducibility = (
        verify_shared_alpha_results(
            search_results
        )
    )

    coefficient_summary = (
        ridge.summarize_coefficients(
            coefficients
        )
    )

    coefficient_comparison = (
        compare_coefficient_stability(
            coefficient_summary
        )
    )

    model_comparison = (
        create_model_comparison(
            original,
            previous,
            refined,
            rf_summary,
        )
    )

    paired_frames = []

    paired_fold_frames = []

    for name, reference_predictions in [
        ("Ridge_F6_log", original_predictions),
        (PREVIOUS_MODEL_ID, previous_predictions),
        (RF_MODEL_ID, rf_predictions),
    ]:

        paired, paired_folds = (
            ridge.compare_predictions(
                predictions,
                reference_predictions,
                name,
            )
        )

        paired_frames.append(paired)

        paired_fold_frames.append(
            paired_folds
        )

    paired_predictions = pd.concat(
        paired_frames,
        ignore_index=True,
    )

    paired_folds = pd.concat(
        paired_fold_frames,
        ignore_index=True,
    )

    previous_comparison = (
        ridge.compare_metrics(
            refined,
            previous,
            PREVIOUS_MODEL_ID,
        )
    )

    original_comparison = (
        ridge.compare_metrics(
            refined,
            original,
            "Ridge_F6_log",
        )
    )

    rf_comparison = (
        ridge.compare_metrics(
            refined,
            rf_summary,
            RF_MODEL_ID,
        )
    )

    segments = ridge.analyze_price_segments([
        original_predictions,
        previous_predictions,
        predictions,
        rf_predictions,
    ])

    (
        refined_blend,
        blend_comparison,
    ) = evaluate_refined_blend(
        predictions,
        rf_predictions,
        previous_blend,
    )

    boundary = analyze_search_boundaries(
        alpha_summary,
        best_parameters,
    )

    fingerprints_after = (
        capture_previous_sources()
    )

    validation = validate_results(
        dataset,
        original_dataset,
        y,
        outer_splits,
        folds,
        predictions,
        search_results,
        best_parameters,
        split_audit,
        coefficients,
        coefficient_summary,
        alpha_summary,
        reproducibility,
        paired_folds,
        segments,
        model_comparison,
        blend_comparison,
        integrity,
        previous_integrity,
        fingerprints_before,
        fingerprints_after,
        inner_comparison,
        boundary,
    )

    improvement = (
        previous["Mean_MAE_INR"]
        - refined["Mean_MAE_INR"]
    ) / previous["Mean_MAE_INR"] * 100

    original_improvement = (
        original["Mean_MAE_INR"]
        - refined["Mean_MAE_INR"]
    ) / original["Mean_MAE_INR"] * 100

    refined[
        "MAE_Improvement_vs_Previous_Percentage"
    ] = improvement

    refined[
        "MAE_Improvement_vs_Original_Percentage"
    ] = original_improvement

    refined["Beats_Previous_Optimized_Ridge"] = (
        improvement > 0
    )

    reports = {
        "refined_model_summary.csv":
            pd.DataFrame([refined]),

        "refined_fold_results.csv":
            folds,

        "refined_oof_predictions.csv":
            predictions,

        "refined_search_results.csv":
            search_results,

        "refined_best_parameters.csv":
            best_parameters,

        "refined_alpha_summary.csv":
            alpha_summary,

        "refined_alpha_selection.csv":
            selection,

        "refined_inner_comparison.csv":
            inner_comparison,

        "refined_split_validation.csv":
            split_audit,

        "refined_training_warnings.csv":
            training_warnings,

        "refined_fold_coefficients.csv":
            coefficients,

        "refined_coefficient_stability.csv":
            coefficient_summary,

        "coefficient_change_analysis.csv":
            coefficient_comparison,

        "individual_model_comparison.csv":
            model_comparison,

        "previous_ridge_metric_comparison.csv":
            previous_comparison,

        "original_ridge_metric_comparison.csv":
            original_comparison,

        "random_forest_metric_comparison.csv":
            rf_comparison,

        "paired_prediction_comparison.csv":
            paired_predictions,

        "paired_fold_comparison.csv":
            paired_folds,

        "price_segment_comparison.csv":
            segments,

        "refined_ensemble_analysis.csv":
            refined_blend,

        "ensemble_comparison.csv":
            blend_comparison,

        "search_boundary_diagnostics.csv":
            boundary,
    }

    for filename, dataframe in reports.items():

        save_csv(dataframe, filename)

    figures = create_figures(
        alpha_summary,
        search_results,
        best_parameters,
        model_comparison,
        paired_folds,
        coefficient_summary,
        coefficient_comparison,
        segments,
        blend_comparison,
        predictions,
        previous_predictions,
    )

    generate_research_report(
        refined,
        previous,
        original,
        rf_summary,
        alpha_summary,
        best_parameters,
        blend_comparison,
        boundary,
        validation,
    )

    settings = {
        "experiment": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "feature_configuration":
            FEATURE_CONFIGURATION,
        "target_mode": TARGET_MODE,
        "alpha_values": ALPHA_VALUES,
        "previous_leading_alpha":
            PREVIOUS_ALPHA,
        "original_alpha": ORIGINAL_ALPHA,
        "solver": "lsqr",
        "outer_folds": CV_FOLDS,
        "inner_folds": INNER_FOLDS,
        "random_state": RANDOM_STATE,
        "primary_metric": "MAE_INR",
        "adaptive_refinement": True,
        "final_alpha_frozen": False,
        "final_model_selected": False,
        "final_ensemble_selected": False,
        "reserved_test_dataset_accessed": False,
        "production_model_saved": False,
    }

    with open(
        REPORT_DIR / "refined_settings.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            settings,
            file,
            indent=4,
        )

    previous_folds = paired_folds[
        paired_folds["Reference_Model"]
        == PREVIOUS_MODEL_ID
    ]

    previous_paired = paired_predictions[
        paired_predictions["Reference_Model"]
        == PREVIOUS_MODEL_ID
    ]

    runtime = time.perf_counter() - start

    summary_records = [
        ("Experiment", EXPERIMENT_ID),
        ("Model", MODEL_ID),
        ("Training Records", len(dataset)),
        ("Feature Configuration",
         FEATURE_CONFIGURATION),
        ("Target Mode", TARGET_MODE),
        ("Search Candidates", len(ALPHA_VALUES)),
        ("Outer Folds", CV_FOLDS),
        ("Inner Folds", INNER_FOLDS),
        ("Inner Model Fits",
         CV_FOLDS * INNER_FOLDS * len(ALPHA_VALUES)),
        ("Outer Refits", CV_FOLDS),
        ("Total Model Fits",
         CV_FOLDS * (
             INNER_FOLDS * len(ALPHA_VALUES) + 1
         )),
        ("Search Result Records",
         len(search_results)),
        ("OOF Predictions", len(predictions)),
        ("Shared Alpha Reproducibility Checks",
         int(reproducibility["Passed"].sum())),
        ("Previous Ensemble Fingerprints",
         len(integrity)),
        ("Previous Ridge Fingerprints",
         len(previous_integrity)),
        ("Current Source Fingerprints",
         len(fingerprints_before)),
        ("Best Aggregated Alpha",
         alpha_summary.iloc[0]["Alpha"]),
        ("Best Alpha At Boundary",
         boundary.iloc[0]["Best_Alpha_At_Boundary"]),
        ("Original Ridge MAE INR",
         original["Mean_MAE_INR"]),
        ("Previous Optimized Ridge MAE INR",
         previous["Mean_MAE_INR"]),
        ("Refined Ridge MAE INR",
         refined["Mean_MAE_INR"]),
        ("Refined Ridge RMSE INR",
         refined["Mean_RMSE_INR"]),
        ("Refined Ridge Mean R2",
         refined["Mean_R2"]),
        ("Refined Ridge MAPE Percentage",
         refined["OOF_MAPE_Percentage"]),
        ("Refined Premium MAE INR",
         refined["Premium_MAE_INR"]),
        ("Refined Mean Error INR",
         refined["Mean_Error_INR"]),
        ("Refined Within 20 Percent",
         refined["Within_20_Percent"]),
        ("Refined Severe Error Percentage",
         refined["Severe_Error_Percentage"]),
        ("Refined Negative Predictions",
         refined["Negative_Predictions"]),
        ("Refined Training MAE INR",
         refined["Mean_Training_MAE_INR"]),
        ("Refined Generalization Gap INR",
         refined["Mean_MAE_Gap_INR"]),
        ("Improvement vs Previous Percentage",
         improvement),
        ("Improvement vs Original Percentage",
         original_improvement),
        ("Beats Previous Optimized Ridge",
         improvement > 0),
        ("Outer Folds Improved",
         int(previous_folds["Improved"].sum())),
        ("Vehicles Improved Percentage",
         previous_paired["AE_Reduction_INR"]
         .gt(1e-5).mean() * 100),
        ("Benchmark Metrics Improved",
         int(previous_comparison["Status"]
             .eq("Improved").sum())),
        ("Benchmark Metrics Equal",
         int(previous_comparison["Status"]
             .eq("Equal").sum())),
        ("Benchmark Metrics Worse",
         int(previous_comparison["Status"]
             .eq("Worse").sum())),
        ("Coefficient Records",
         len(coefficients)),
        ("Unique Encoded Features",
         len(coefficient_summary)),
        ("Previous Blend MAE INR",
         previous_blend["Blend_MAE_INR"]),
        ("Refined Blend MAE INR",
         refined_blend.iloc[0]["Blend_MAE_INR"]),
        ("Refined Blend Improvement Percentage",
         blend_comparison.iloc[1][
             "MAE_Improvement_vs_Previous_Blend"
         ]),
        ("Validation Tests Passed",
         int(validation["Passed"].sum())),
        ("Training Warnings",
         len(training_warnings)),
        ("Research Figures Generated",
         len(figures)),
        ("Dataset Modified", False),
        ("Previous Reports Modified", False),
        ("Reserved Test Dataset Accessed", False),
        ("Final Alpha Frozen", False),
        ("Final Model Selected", False),
        ("Final Ensemble Selected", False),
        ("Production Model Saved", False),
        ("Total Runtime Seconds", runtime),
    ]

    summary = pd.DataFrame(
        summary_records,
        columns=["Metric", "Value"],
    )

    save_csv(
        summary,
        "refined_experiment_summary.csv",
    )

    print("\nREFINED ALPHA PERFORMANCE")

    print(
        alpha_summary.to_string(index=False)
    )

    print("\nSELECTED PARAMETERS")

    print(
        best_parameters.to_string(index=False)
    )

    print("\nINDIVIDUAL MODEL COMPARISON")

    print(
        model_comparison.to_string(index=False)
    )

    print("\nEXPLORATORY ENSEMBLE COMPARISON")

    print(
        blend_comparison.to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")

    print(
        summary.to_string(index=False)
    )

    print("\nReports saved to:", REPORT_DIR)

    print("\nFigures saved to:", FIGURE_DIR)

    print(
        "\nPHASE 7.1B.1 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
