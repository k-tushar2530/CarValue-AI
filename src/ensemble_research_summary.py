
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 6.6: Comprehensive Model Comparison
and Ensemble Research Summary

MSc Data Science Research Project
"""

import hashlib
import itertools
import json
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing_pipeline import load_training_data

from experiment_config import (
    PROJECT_ROOT,
    CV_FOLDS,
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits,
)


# ============================================================
# 1. EXPERIMENT SETTINGS
# ============================================================

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "ensemble_research"
)

FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_MODELS = 58
EXPECTED_RECORDS = 5540

BASELINE_ID = "Linear_Regression_F1_raw"
RIDGE_ID = "Ridge_F6_log"
CURRENT_BENCHMARK = "Random_Forest_F6_log"

PREMIUM_THRESHOLD = 2000000

DPI = 300

SOURCE_REPORTS = [
    (
        "E01",
        "baseline/baseline_oof_predictions.csv",
    ),
    (
        "E02",
        "ablation/ablation_oof_predictions.csv",
    ),
    (
        "E03",
        "target_transformation/target_oof_predictions.csv",
    ),
    (
        "E04_RF",
        "random_forest/random_forest_oof_predictions.csv",
    ),
    (
        "E04_GB",
        "gradient_boosting/gradient_boosting_oof_predictions.csv",
    ),
    (
        "E04_XGB",
        "xgboost/xgboost_oof_predictions.csv",
    ),
    (
        "E04_LGB",
        "lightgbm/lightgbm_oof_predictions.csv",
    ),
    (
        "E04_CB",
        "catboost/catboost_oof_predictions.csv",
    ),
    (
        "E04_NATIVE",
        "catboost_native/native_oof_predictions.csv",
    ),
]

PRICE_BINS = [
    0,
    200000,
    500000,
    1000000,
    2000000,
    np.inf,
]

PRICE_LABELS = [
    "Below 2 Lakh",
    "2-5 Lakh",
    "5-10 Lakh",
    "10-20 Lakh",
    "20 Lakh and Above",
]


def save_csv(dataframe, filename):

    dataframe.to_csv(
        REPORT_DIR / filename,
        index=False,
    )


# ============================================================
# 2. SOURCE INTEGRITY
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def create_source_manifest():

    paths = [
        PROJECT_ROOT / "reports" / relative_path
        for _, relative_path in SOURCE_REPORTS
    ]

    paths.extend([
        PROJECT_ROOT / "reports"
        / "catboost_native"
        / "combined_model_ranking.csv",

        PROJECT_ROOT / "reports"
        / "experiments"
        / "cv_fold_assignments.csv",

        PROJECT_ROOT / "data" / "processed"
        / "train_physics_validated_features.csv",

        PROJECT_ROOT / "reports"
        / "baseline_research"
        / "research_source_manifest.csv",

        PROJECT_ROOT / "src"
        / "ensemble_research_summary.py",

        PROJECT_ROOT / "src"
        / "baseline_training.py",

        PROJECT_ROOT / "src"
        / "preprocessing_pipeline.py",

        PROJECT_ROOT / "src"
        / "experiment_config.py",
    ])

    records = []

    for path in paths:

        assert path.exists(), (
            f"Required source missing: {path}"
        )

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "File_Size_Bytes": path.stat().st_size,
            "SHA256": sha256_file(path),
        })

    manifest = pd.DataFrame(records)

    save_csv(
        manifest,
        "ensemble_source_manifest.csv",
    )

    return manifest


def verify_original_manifest():

    manifest_path = (
        PROJECT_ROOT / "reports"
        / "baseline_research"
        / "research_source_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    records = []

    for row in manifest.itertuples(index=False):

        path = PROJECT_ROOT / row.Relative_Path

        current_hash = (
            sha256_file(path)
            if path.exists()
            else "MISSING"
        )

        records.append({
            "Relative_Path": row.Relative_Path,
            "Expected_SHA256": row.SHA256,
            "Current_SHA256": current_hash,
            "Passed": current_hash == row.SHA256,
        })

    result = pd.DataFrame(records)

    save_csv(
        result,
        "original_source_integrity.csv",
    )

    assert result["Passed"].all(), (
        "Original source integrity verification failed."
    )

    return result


def verify_current_manifest(manifest):

    return all(
        sha256_file(
            PROJECT_ROOT / row.Relative_Path
        ) == row.SHA256

        for row in manifest.itertuples(index=False)
    )


# ============================================================
# 3. NORMALIZE EXISTING OOF REPORTS
# ============================================================

def normalize_oof_report(
    dataframe,
    source_name,
):

    result = dataframe.copy()

    if source_name == "E01":

        result["Feature_Configuration"] = "F1"
        result["Target_Mode"] = "raw"

    elif source_name == "E02":

        result["Target_Mode"] = "raw"

    if "Model_ID" not in result.columns:

        result["Model_ID"] = (
            result["Model"].astype(str)
            + "_"
            + result["Feature_Configuration"].astype(str)
            + "_"
            + result["Target_Mode"].astype(str)
        )

    # Recover configuration metadata from the
    # standardized model identifier.

    metadata = result["Model_ID"].str.rsplit(
        "_",
        n=2,
        expand=True,
    )

    assert metadata.shape[1] == 3

    result["Algorithm"] = metadata[0]

    result["Feature_Configuration"] = metadata[1]

    result["Target_Mode"] = metadata[2]

    result["Source"] = source_name

    required = [
        "Training_Row_Index",
        "Model_ID",
        "Algorithm",
        "Feature_Configuration",
        "Target_Mode",
        "Fold",
        "Actual_Price_INR",
        "Predicted_Price_INR",
        "Source",
    ]

    assert set(required).issubset(result.columns)

    result = result[required].copy()

    result["Training_Row_Index"] = pd.to_numeric(
        result["Training_Row_Index"],
        errors="raise",
    ).astype(int)

    result["Fold"] = pd.to_numeric(
        result["Fold"],
        errors="raise",
    ).astype(int)

    for column in [
        "Actual_Price_INR",
        "Predicted_Price_INR",
    ]:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

    assert np.isfinite(
        result[
            [
                "Actual_Price_INR",
                "Predicted_Price_INR",
            ]
        ].to_numpy()
    ).all()

    assert (result["Actual_Price_INR"] > 0).all()

    assert not result.duplicated([
        "Model_ID",
        "Training_Row_Index",
    ]).any()

    result["Residual_INR"] = (
        result["Actual_Price_INR"]
        - result["Predicted_Price_INR"]
    )

    result["Absolute_Error_INR"] = (
        result["Residual_INR"].abs()
    )

    result["Percentage_Error"] = (
        result["Absolute_Error_INR"]
        / result["Actual_Price_INR"]
        * 100
    )

    return result


# ============================================================
# 4. CONSOLIDATE AND VERIFY DUPLICATE EXPERIMENTS
# ============================================================

def consolidate_predictions():

    frames = []
    inventory = []

    for source_name, relative_path in SOURCE_REPORTS:

        path = (
            PROJECT_ROOT / "reports" / relative_path
        )

        data = normalize_oof_report(
            pd.read_csv(path),
            source_name,
        )

        inventory.append({
            "Source": source_name,
            "Relative_Path": relative_path,
            "Configurations":
                data["Model_ID"].nunique(),
            "OOF_Records": len(data),
        })

        frames.append(data)

        print(
            f"{source_name}: "
            f"{data['Model_ID'].nunique()} models | "
            f"{len(data):,} predictions"
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    unique_frames = []
    duplicate_audit = []

    for model_id, group in combined.groupby(
        "Model_ID",
        sort=False,
    ):

        sources = list(group["Source"].unique())

        reference = group[
            group["Source"] == sources[0]
        ].sort_values(
            "Training_Row_Index"
        ).reset_index(drop=True)

        assert len(reference) == EXPECTED_RECORDS

        for source in sources[1:]:

            comparison = group[
                group["Source"] == source
            ].sort_values(
                "Training_Row_Index"
            ).reset_index(drop=True)

            assert len(comparison) == len(reference)

            same_rows = np.array_equal(
                reference["Training_Row_Index"],
                comparison["Training_Row_Index"],
            )

            same_folds = np.array_equal(
                reference["Fold"],
                comparison["Fold"],
            )

            same_actual = np.array_equal(
                reference["Actual_Price_INR"],
                comparison["Actual_Price_INR"],
            )

            same_predictions = np.allclose(
                reference["Predicted_Price_INR"],
                comparison["Predicted_Price_INR"],
                rtol=1e-9,
                atol=1e-5,
            )

            max_difference = np.max(
                np.abs(
                    reference["Predicted_Price_INR"]
                    - comparison["Predicted_Price_INR"]
                )
            )

            passed = (
                same_rows
                and same_folds
                and same_actual
                and same_predictions
            )

            duplicate_audit.append({
                "Model_ID": model_id,
                "Reference_Source": sources[0],
                "Repeated_Source": source,
                "Maximum_Prediction_Difference_INR":
                    max_difference,
                "Passed": passed,
            })

            assert passed, (
                f"Repeated experiment mismatch: "
                f"{model_id}"
            )

        unique_frames.append(reference)

    unique = pd.concat(
        unique_frames,
        ignore_index=True,
    )

    inventory = pd.DataFrame(inventory)

    duplicate_audit = pd.DataFrame(
        duplicate_audit
    )

    save_csv(
        inventory,
        "experiment_source_inventory.csv",
    )

    save_csv(
        duplicate_audit,
        "duplicate_experiment_validation.csv",
    )

    assert unique["Model_ID"].nunique() == (
        EXPECTED_MODELS
    )

    assert len(unique) == (
        EXPECTED_MODELS * EXPECTED_RECORDS
    )

    return unique, inventory, duplicate_audit


# ============================================================
# 5. VERIFY IDENTICAL DATA AND CROSS-VALIDATION FOLDS
# ============================================================

def verify_prediction_alignment(
    predictions,
    dataset,
):

    y = dataset["selling_price"].to_numpy(
        dtype=float
    )

    splits = get_verified_cv_splits(
        dataset,
        dataset["selling_price"],
    )

    expected_folds = np.zeros(
        len(dataset),
        dtype=int,
    )

    for fold, (_, val_idx) in enumerate(
        splits,
        start=1,
    ):

        expected_folds[val_idx] = fold

    records = []

    for model_id, group in predictions.groupby(
        "Model_ID"
    ):

        group = group.sort_values(
            "Training_Row_Index"
        )

        complete_rows = np.array_equal(
            group["Training_Row_Index"],
            np.arange(len(dataset)),
        )

        correct_actual = np.array_equal(
            group["Actual_Price_INR"],
            y,
        )

        correct_folds = np.array_equal(
            group["Fold"],
            expected_folds,
        )

        records.append({
            "Model_ID": model_id,
            "Records": len(group),
            "Complete_Row_Coverage": complete_rows,
            "Actual_Prices_Match": correct_actual,
            "Fold_Assignments_Match": correct_folds,
            "Passed": (
                complete_rows
                and correct_actual
                and correct_folds
            ),
        })

    result = pd.DataFrame(records)

    save_csv(
        result,
        "prediction_alignment_validation.csv",
    )

    assert result["Passed"].all()

    return result


# ============================================================
# 6. RECOMPUTE ALL MODEL PERFORMANCE METRICS
# ============================================================

def recompute_metrics(predictions):

    fold_records = []
    model_records = []

    for model_id, group in predictions.groupby(
        "Model_ID"
    ):

        model_folds = []

        for fold, subset in group.groupby("Fold"):

            metrics = calculate_metrics(
                subset["Actual_Price_INR"],
                subset["Predicted_Price_INR"],
            )

            record = {
                "Model_ID": model_id,
                "Fold": fold,
                "Validation_Records": len(subset),
                **metrics,
            }

            fold_records.append(record)
            model_folds.append(record)

        fold_df = pd.DataFrame(model_folds)

        pooled = calculate_metrics(
            group["Actual_Price_INR"],
            group["Predicted_Price_INR"],
        )

        premium = group[
            group["Actual_Price_INR"]
            >= PREMIUM_THRESHOLD
        ]

        model_records.append({
            "Model_ID": model_id,

            "Algorithm":
                group["Algorithm"].iloc[0],

            "Feature_Configuration":
                group["Feature_Configuration"].iloc[0],

            "Target_Mode":
                group["Target_Mode"].iloc[0],

            "CV_Folds": len(fold_df),

            "Mean_MAE_INR":
                fold_df["MAE_INR"].mean(),

            "SD_MAE_INR":
                fold_df["MAE_INR"].std(),

            "Mean_RMSE_INR":
                fold_df["RMSE_INR"].mean(),

            "SD_RMSE_INR":
                fold_df["RMSE_INR"].std(),

            "Mean_R2":
                fold_df["R2"].mean(),

            "SD_R2":
                fold_df["R2"].std(),

            "OOF_MAE_INR":
                pooled["MAE_INR"],

            "OOF_RMSE_INR":
                pooled["RMSE_INR"],

            "OOF_R2":
                pooled["R2"],

            "OOF_MAPE_Percentage":
                pooled["MAPE_Percentage"],

            "Median_AE_INR":
                pooled["Median_AE_INR"],

            "Mean_Error_INR":
                pooled["Mean_Error_INR"],

            "Absolute_Mean_Bias_INR":
                abs(pooled["Mean_Error_INR"]),

            "Within_10_Percent":
                group["Percentage_Error"].le(10).mean()
                * 100,

            "Within_20_Percent":
                group["Percentage_Error"].le(20).mean()
                * 100,

            "Within_30_Percent":
                group["Percentage_Error"].le(30).mean()
                * 100,

            "Severe_Error_Percentage":
                group["Percentage_Error"].gt(50).mean()
                * 100,

            "Premium_Records": len(premium),

            "Premium_MAE_INR":
                premium["Absolute_Error_INR"].mean(),

            "Premium_Mean_Error_INR":
                -premium["Residual_INR"].mean(),

            "Negative_Predictions":
                pooled["Negative_Predictions"],

            "Zero_Predictions":
                pooled["Zero_Predictions"],
        })

    folds = pd.DataFrame(fold_records)

    summary = pd.DataFrame(model_records)

    summary = summary.sort_values(
        ["Mean_MAE_INR", "Mean_RMSE_INR"]
    ).reset_index(drop=True)

    summary.insert(
        0,
        "Rank",
        np.arange(1, len(summary) + 1),
    )

    baseline_mae = summary.loc[
        summary["Model_ID"] == BASELINE_ID,
        "Mean_MAE_INR",
    ].iloc[0]

    ridge_mae = summary.loc[
        summary["Model_ID"] == RIDGE_ID,
        "Mean_MAE_INR",
    ].iloc[0]

    benchmark_mae = summary.loc[
        summary["Model_ID"] == CURRENT_BENCHMARK,
        "Mean_MAE_INR",
    ].iloc[0]

    for label, reference in [
        ("Linear", baseline_mae),
        ("Ridge", ridge_mae),
        ("RF", benchmark_mae),
    ]:

        summary[
            f"MAE_Improvement_vs_{label}_Percentage"
        ] = (
            (reference - summary["Mean_MAE_INR"])
            / reference * 100
        )

    return summary, folds


# ============================================================
# 7. VERIFY PREVIOUS PROJECT LEADERBOARD
# ============================================================

def verify_previous_ranking(summary):

    previous = pd.read_csv(
        PROJECT_ROOT / "reports"
        / "catboost_native"
        / "combined_model_ranking.csv"
    )

    merged = previous.merge(
        summary,
        on="Model_ID",
        suffixes=("_Previous", "_Recomputed"),
        validate="one_to_one",
    )

    assert len(merged) == EXPECTED_MODELS

    records = []

    for metric in [
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Mean_R2",
    ]:

        previous_values = merged[
            f"{metric}_Previous"
        ]

        current_values = merged[
            f"{metric}_Recomputed"
        ]

        records.append({
            "Metric": metric,
            "Models_Compared": len(merged),
            "Maximum_Absolute_Difference":
                np.max(
                    np.abs(
                        previous_values
                        - current_values
                    )
                ),
            "Passed": np.allclose(
                previous_values,
                current_values,
                rtol=1e-8,
                atol=1e-5,
            ),
        })

    result = pd.DataFrame(records)

    save_csv(
        result,
        "previous_ranking_validation.csv",
    )

    assert result["Passed"].all()

    return result


# ============================================================
# 8. MULTI-METRIC MODEL RANKING
# ============================================================

def create_multi_metric_ranking(summary):

    result = summary.copy()

    metric_directions = {
        "Mean_MAE_INR": True,
        "Mean_RMSE_INR": True,
        "Mean_R2": False,
        "OOF_MAPE_Percentage": True,
        "Premium_MAE_INR": True,
        "Absolute_Mean_Bias_INR": True,
        "Within_20_Percent": False,
        "Severe_Error_Percentage": True,
    }

    rank_columns = []

    for metric, ascending in (
        metric_directions.items()
    ):

        rank_column = f"Rank_{metric}"

        result[rank_column] = result[
            metric
        ].rank(
            method="min",
            ascending=ascending,
        ).astype(int)

        rank_columns.append(rank_column)

    # Exploratory equal-weight ranking.
    # Primary model selection remains MAE-based.

    result["Mean_Metric_Rank"] = result[
        rank_columns
    ].mean(axis=1)

    result["Composite_Rank"] = result[
        "Mean_Metric_Rank"
    ].rank(
        method="min"
    ).astype(int)

    return result.sort_values(
        ["Composite_Rank", "Rank"]
    )


def create_pareto_analysis(summary):

    result = summary.copy()

    objectives = [
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "OOF_MAPE_Percentage",
        "Premium_MAE_INR",
    ]

    values = result[objectives].to_numpy()

    pareto_flags = []
    dominated_counts = []

    for i, candidate in enumerate(values):

        dominated_by = (
            np.all(values <= candidate, axis=1)
            & np.any(values < candidate, axis=1)
        )

        dominated_counts.append(
            int(dominated_by.sum())
        )

        pareto_flags.append(
            not dominated_by.any()
        )

    result["Pareto_Optimal"] = pareto_flags

    result["Dominating_Model_Count"] = (
        dominated_counts
    )

    return result


# ============================================================
# 9. ALGORITHM AND FEATURE CONTRIBUTION ANALYSIS
# ============================================================

def analyze_algorithms(summary):

    records = []

    for algorithm, group in summary.groupby(
        "Algorithm"
    ):

        best = group.loc[
            group["Mean_MAE_INR"].idxmin()
        ]

        records.append({
            "Algorithm": algorithm,
            "Configurations": len(group),
            "Best_Model": best["Model_ID"],
            "Best_Feature_Configuration":
                best["Feature_Configuration"],
            "Best_Target_Mode":
                best["Target_Mode"],
            "Best_MAE_INR":
                best["Mean_MAE_INR"],
            "Corresponding_RMSE_INR":
                best["Mean_RMSE_INR"],
            "Corresponding_R2":
                best["Mean_R2"],
            "Corresponding_MAPE":
                best["OOF_MAPE_Percentage"],
            "Corresponding_Premium_MAE_INR":
                best["Premium_MAE_INR"],
            "Lowest_RMSE_INR":
                group["Mean_RMSE_INR"].min(),
            "Highest_R2":
                group["Mean_R2"].max(),
        })

    result = pd.DataFrame(records)

    return result.sort_values(
        "Best_MAE_INR"
    ).reset_index(drop=True)


def analyze_target_contributions(summary):

    records = []

    for (algorithm, configuration), group in (
        summary.groupby([
            "Algorithm",
            "Feature_Configuration",
        ])
    ):

        raw = group[
            group["Target_Mode"] == "raw"
        ]

        log = group[
            group["Target_Mode"] == "log"
        ]

        if raw.empty or log.empty:

            continue

        raw = raw.iloc[0]
        log = log.iloc[0]

        improvement = (
            (
                raw["Mean_MAE_INR"]
                - log["Mean_MAE_INR"]
            )
            / raw["Mean_MAE_INR"]
            * 100
        )

        records.append({
            "Algorithm": algorithm,
            "Feature_Configuration":
                configuration,
            "Raw_Model": raw["Model_ID"],
            "Log_Model": log["Model_ID"],
            "Raw_MAE_INR": raw["Mean_MAE_INR"],
            "Log_MAE_INR": log["Mean_MAE_INR"],
            "MAE_Improvement_Percentage":
                improvement,
            "Raw_RMSE_INR": raw["Mean_RMSE_INR"],
            "Log_RMSE_INR": log["Mean_RMSE_INR"],
            "Raw_Premium_MAE_INR":
                raw["Premium_MAE_INR"],
            "Log_Premium_MAE_INR":
                log["Premium_MAE_INR"],
            "Preferred_Target":
                "log" if improvement > 0
                else "raw" if improvement < 0
                else "equal",
        })

    return pd.DataFrame(records)


def analyze_feature_contributions(summary):

    records = []

    comparisons = [
        ("F1", "F2", "Torque contribution"),
        ("F1", "F3", "Vehicle model contribution"),
        ("F1", "F4", "Advanced numerical features"),
        ("F1", "F5", "Combined advanced features"),
        ("F2", "F5", "Advanced feature package"),
        ("F5", "F6", "Full vehicle name contribution"),
    ]

    for (algorithm, target_mode), group in (
        summary.groupby([
            "Algorithm",
            "Target_Mode",
        ])
    ):

        for reference, candidate, description in (
            comparisons
        ):

            first = group[
                group["Feature_Configuration"]
                == reference
            ]

            second = group[
                group["Feature_Configuration"]
                == candidate
            ]

            if first.empty or second.empty:

                continue

            first = first.iloc[0]
            second = second.iloc[0]

            reference_mae = first["Mean_MAE_INR"]
            candidate_mae = second["Mean_MAE_INR"]

            records.append({
                "Algorithm": algorithm,
                "Target_Mode": target_mode,
                "Comparison": description,
                "Reference_Configuration":
                    reference,
                "Candidate_Configuration":
                    candidate,
                "Reference_MAE_INR":
                    reference_mae,
                "Candidate_MAE_INR":
                    candidate_mae,
                "MAE_Reduction_INR":
                    reference_mae - candidate_mae,
                "MAE_Improvement_Percentage":
                    (
                        reference_mae - candidate_mae
                    ) / reference_mae * 100,
            })

    return pd.DataFrame(records)


# ============================================================
# 10. PRICE SEGMENT ERROR ANALYSIS
# ============================================================

def analyze_price_segments(predictions):

    data = predictions.copy()

    data["Price_Segment"] = pd.cut(
        data["Actual_Price_INR"],
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False,
    )

    records = []

    for model_id, group in data.groupby(
        "Model_ID"
    ):

        total_absolute_error = (
            group["Absolute_Error_INR"].sum()
        )

        for segment, subset in group.groupby(
            "Price_Segment",
            observed=True,
        ):

            metrics = calculate_metrics(
                subset["Actual_Price_INR"],
                subset["Predicted_Price_INR"],
            )

            records.append({
                "Model_ID": model_id,
                "Price_Segment": str(segment),
                "Records": len(subset),
                "MAE_INR": metrics["MAE_INR"],
                "RMSE_INR": metrics["RMSE_INR"],
                "MAPE_Percentage":
                    metrics["MAPE_Percentage"],
                "Mean_Error_INR":
                    metrics["Mean_Error_INR"],
                "Within_20_Percent":
                    subset["Percentage_Error"]
                    .le(20).mean() * 100,
                "Severe_Error_Percentage":
                    subset["Percentage_Error"]
                    .gt(50).mean() * 100,
                "Absolute_Error_Share_Percentage":
                    (
                        subset["Absolute_Error_INR"]
                        .sum()
                        / total_absolute_error
                        * 100
                    ),
            })

    return pd.DataFrame(records)


# ============================================================
# 11. PAIRED COMPARISON WITH CURRENT BENCHMARK
# ============================================================

def compare_with_benchmark(predictions):

    reference = predictions[
        predictions["Model_ID"] == CURRENT_BENCHMARK
    ][[
        "Training_Row_Index",
        "Absolute_Error_INR",
    ]].rename(columns={
        "Absolute_Error_INR": "Reference_AE_INR",
    })

    records = []
    fold_records = []

    for model_id, group in predictions.groupby(
        "Model_ID"
    ):

        paired = group.merge(
            reference,
            on="Training_Row_Index",
            validate="one_to_one",
        )

        paired["AE_Reduction_INR"] = (
            paired["Reference_AE_INR"]
            - paired["Absolute_Error_INR"]
        )

        fold_differences = paired.groupby(
            "Fold"
        )["AE_Reduction_INR"].mean()

        records.append({
            "Model_ID": model_id,
            "Reference_Model": CURRENT_BENCHMARK,
            "Mean_AE_Reduction_INR":
                paired["AE_Reduction_INR"].mean(),
            "Vehicles_Improved_Percentage":
                paired["AE_Reduction_INR"]
                .gt(1e-5).mean() * 100,
            "Folds_Improved":
                int(fold_differences.gt(1e-5).sum()),
            "Folds_Worse":
                int(fold_differences.lt(-1e-5).sum()),
        })

        for fold, difference in (
            fold_differences.items()
        ):

            fold_records.append({
                "Model_ID": model_id,
                "Reference_Model": CURRENT_BENCHMARK,
                "Fold": fold,
                "MAE_Reduction_INR": difference,
            })

    return (
        pd.DataFrame(records),
        pd.DataFrame(fold_records),
    )


# ============================================================
# 12. MODEL SHORTLISTING
# ============================================================

def create_model_shortlist(summary):

    candidates = {}

    def add(model_id, reason):

        candidates.setdefault(
            model_id,
            [],
        ).append(reason)

    # Best configuration from each advanced family.

    advanced_algorithms = [
        "Ridge",
        "Random_Forest",
        "Gradient_Boosting",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "CatBoost_Native",
    ]

    for algorithm in advanced_algorithms:

        group = summary[
            summary["Algorithm"] == algorithm
        ]

        assert not group.empty, (
            f"Missing algorithm: {algorithm}"
        )

        best = group.loc[
            group["Mean_MAE_INR"].idxmin()
        ]

        add(
            best["Model_ID"],
            "Best family MAE",
        )

    # Include alternative performance leaders.

    for metric, reason in [
        (
            "Mean_RMSE_INR",
            "Lowest mean CV RMSE",
        ),
        (
            "OOF_MAPE_Percentage",
            "Lowest percentage error",
        ),
        (
            "Premium_MAE_INR",
            "Lowest premium vehicle MAE",
        ),
    ]:

        best = summary.loc[
            summary[metric].idxmin()
        ]

        add(best["Model_ID"], reason)

    best_r2 = summary.loc[
        summary["Mean_R2"].idxmax()
    ]

    add(
        best_r2["Model_ID"],
        "Highest mean CV R2",
    )

    records = []

    for model_id, reasons in candidates.items():

        row = summary[
            summary["Model_ID"] == model_id
        ].iloc[0]

        records.append({
            "Model_ID": model_id,
            "Algorithm": row["Algorithm"],
            "Feature_Configuration":
                row["Feature_Configuration"],
            "Target_Mode": row["Target_Mode"],
            "Mean_MAE_INR": row["Mean_MAE_INR"],
            "Mean_RMSE_INR": row["Mean_RMSE_INR"],
            "Mean_R2": row["Mean_R2"],
            "OOF_MAPE_Percentage":
                row["OOF_MAPE_Percentage"],
            "Premium_MAE_INR":
                row["Premium_MAE_INR"],
            "Selection_Reason":
                "; ".join(reasons),
            "Selection_Status":
                "Provisional",
        })

    return pd.DataFrame(records).sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)


# ============================================================
# 13. MODEL DIVERSITY AND RESIDUAL CORRELATION
# ============================================================

def analyze_model_diversity(
    predictions,
    shortlist,
):

    selected = predictions[
        predictions["Model_ID"].isin(
            shortlist["Model_ID"]
        )
    ]

    residual_matrix = selected.pivot(
        index="Training_Row_Index",
        columns="Model_ID",
        values="Residual_INR",
    )

    prediction_matrix = selected.pivot(
        index="Training_Row_Index",
        columns="Model_ID",
        values="Predicted_Price_INR",
    )

    actual = (
        selected[
            [
                "Training_Row_Index",
                "Actual_Price_INR",
            ]
        ]
        .drop_duplicates()
        .set_index("Training_Row_Index")
        .reindex(prediction_matrix.index)
        ["Actual_Price_INR"]
    )

    assert not residual_matrix.isna().any().any()
    assert not prediction_matrix.isna().any().any()

    pearson = residual_matrix.corr(
        method="pearson"
    )

    spearman = residual_matrix.corr(
        method="spearman"
    )

    prediction_correlation = prediction_matrix.corr(
        method="pearson"
    )

    records = []

    for first, second in itertools.combinations(
        prediction_matrix.columns,
        2,
    ):

        pred_first = prediction_matrix[first]
        pred_second = prediction_matrix[second]

        error_first = np.abs(
            actual - pred_first
        )

        error_second = np.abs(
            actual - pred_second
        )

        opposite_errors = (
            residual_matrix[first]
            * residual_matrix[second]
        ).lt(0)

        # Fixed equal-weight diagnostic blend.
        # No weights are optimized here.

        blended = (
            pred_first + pred_second
        ) / 2

        blend_metrics = calculate_metrics(
            actual,
            blended,
        )

        best_individual_mae = min(
            error_first.mean(),
            error_second.mean(),
        )

        records.append({
            "Model_A": first,
            "Model_B": second,
            "Residual_Pearson":
                pearson.loc[first, second],
            "Residual_Spearman":
                spearman.loc[first, second],
            "Prediction_Pearson":
                prediction_correlation.loc[
                    first,
                    second,
                ],
            "Opposite_Error_Percentage":
                opposite_errors.mean() * 100,
            "Model_A_Better_Percentage":
                error_first.lt(error_second)
                .mean() * 100,
            "Model_B_Better_Percentage":
                error_second.lt(error_first)
                .mean() * 100,
            "Best_Individual_MAE_INR":
                best_individual_mae,
            "Equal_Weight_Blend_MAE_INR":
                blend_metrics["MAE_INR"],
            "Equal_Weight_Blend_RMSE_INR":
                blend_metrics["RMSE_INR"],
            "Equal_Weight_Blend_R2":
                blend_metrics["R2"],
            "Blend_MAE_Reduction_INR":
                best_individual_mae
                - blend_metrics["MAE_INR"],
            "Blend_Improves_Both_Models":
                blend_metrics["MAE_INR"]
                < best_individual_mae,
            "Evaluation_Status":
                "Exploratory OOF diagnostic",
        })

    pairs = pd.DataFrame(records).sort_values(
        "Equal_Weight_Blend_MAE_INR"
    )

    pearson.to_csv(
        REPORT_DIR
        / "residual_pearson_correlation.csv"
    )

    spearman.to_csv(
        REPORT_DIR
        / "residual_spearman_correlation.csv"
    )

    prediction_correlation.to_csv(
        REPORT_DIR
        / "prediction_correlation.csv"
    )

    return pairs, pearson


# ============================================================
# 14. HYPERPARAMETER OPTIMIZATION PLAN
# ============================================================

def create_optimization_plan(shortlist):

    parameter_spaces = {
        "Ridge": {
            "alpha": [
                0.01, 0.1, 1, 10, 50, 100,
            ],
        },

        "Random_Forest": {
            "n_estimators": [200, 400, 600],
            "max_depth": [None, 12, 20, 30],
            "min_samples_leaf": [1, 2, 4, 6],
            "min_samples_split": [2, 5, 10],
            "max_features": [0.5, 0.75, 1.0],
        },

        "Gradient_Boosting": {
            "n_estimators": [200, 400, 600, 1000],
            "learning_rate": [0.02, 0.05, 0.1],
            "max_depth": [2, 3, 4, 5],
            "min_samples_leaf": [2, 5, 10],
            "subsample": [0.7, 0.85, 1.0],
        },

        "XGBoost": {
            "n_estimators": [200, 400, 600, 1000],
            "learning_rate": [0.02, 0.05, 0.1],
            "max_depth": [3, 4, 6, 8],
            "min_child_weight": [1, 3, 5],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_alpha": [0, 0.1, 1],
            "reg_lambda": [1, 5, 10],
        },

        "LightGBM": {
            "n_estimators": [200, 400, 600, 1000],
            "learning_rate": [0.02, 0.05, 0.1],
            "num_leaves": [15, 31, 63],
            "max_depth": [-1, 4, 6, 8],
            "min_child_samples": [5, 10, 20, 40],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": [0, 1, 5],
        },

        "CatBoost": {
            "iterations": [200, 500, 1000, 1500],
            "depth": [3, 4, 6, 8],
            "learning_rate": [0.02, 0.05, 0.1],
            "l2_leaf_reg": [1, 3, 5, 10],
        },

        "CatBoost_Native": {
            "iterations": [200, 500, 1000, 1500],
            "depth": [3, 4, 6, 8],
            "learning_rate": [0.02, 0.05, 0.1],
            "l2_leaf_reg": [1, 3, 5, 10],
        },

        "Decision_Tree": {
            "max_depth": [6, 10, 15, 20, None],
            "min_samples_leaf": [1, 2, 5, 10],
        },
    }

    records = []

    for row in shortlist.itertuples(index=False):

        parameters = parameter_spaces.get(
            row.Algorithm,
            {},
        )

        if not parameters:

            continue

        combinations = int(np.prod([
            len(values)
            for values in parameters.values()
        ]))

        budget = min(25, combinations)

        records.append({
            "Model_ID": row.Model_ID,
            "Algorithm": row.Algorithm,
            "Feature_Configuration":
                row.Feature_Configuration,
            "Target_Mode": row.Target_Mode,
            "Current_MAE_INR": row.Mean_MAE_INR,
            "Search_Strategy":
                "Randomized or exhaustive if small",
            "Search_Space_Size": combinations,
            "Proposed_Search_Iterations": budget,
            "Inner_CV_Folds": 3,
            "Outer_CV_Folds": 5,
            "Primary_Metric": "MAE_INR",
            "Parameter_Space_JSON":
                json.dumps(parameters),
            "Status": "Proposed - not executed",
        })

    return pd.DataFrame(records)


# ============================================================
# 15. RESEARCH LIMITATIONS
# ============================================================

def create_limitations():

    limitations = [
        (
            "Repeated model selection",
            "All configurations were compared using "
            "the same random cross-validation folds.",
            "Use nested CV during optimization.",
        ),
        (
            "Unseen vehicle models",
            "Random folds can contain related vehicle "
            "models in both training and validation.",
            "Evaluate GroupKFold by brand_model.",
        ),
        (
            "Premium vehicle errors",
            "High-price vehicles remain difficult "
            "to predict reliably.",
            "Compare premium errors and calibration.",
        ),
        (
            "Historical dataset",
            "Prices are historical and not current "
            "market valuations.",
            "Disclose the dataset time limitation.",
        ),
        (
            "Missing transaction dates",
            "Vehicle age uses a fixed reference year.",
            "Use actual sale dates when available.",
        ),
        (
            "Model diversity",
            "Residual correlation does not guarantee "
            "that stacking will improve performance.",
            "Evaluate stacking using nested folds.",
        ),
        (
            "Exploratory blending",
            "Blend pairs are shortlisted using "
            "existing OOF predictions.",
            "Do not treat selected blend scores "
            "as independent performance estimates.",
        ),
        (
            "Target transformation",
            "Log targets may underestimate "
            "high-value vehicles.",
            "Investigate fold-safe bias correction.",
        ),
        (
            "Physics correction",
            "Suspicious torque values were corrected "
            "using physical consistency rules.",
            "Perform controlled correction ablation.",
        ),
        (
            "Composite ranking",
            "Equal metric weights are exploratory "
            "and include correlated metrics.",
            "Keep MAE as the primary metric.",
        ),
        (
            "Source integrity",
            "New hashes verify stability during "
            "consolidation, not historical authenticity.",
            "Retain versioned experiment manifests.",
        ),
        (
            "Final evaluation",
            "The independent test set has not "
            "been used in this experiment.",
            "Freeze model choices before testing.",
        ),
    ]

    return pd.DataFrame(
        limitations,
        columns=[
            "Limitation",
            "Description",
            "Proposed_Mitigation",
        ],
    )


# ============================================================
# 16. RESEARCH FIGURES
# ============================================================

def create_figures(
    summary,
    algorithms,
    targets,
    features,
    segments,
    shortlist,
    correlation,
    pairs,
    pareto,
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

    # Figure 1: top 20 model configurations.

    fig, ax = plt.subplots(figsize=(12, 9))

    summary.head(20).sort_values(
        "Mean_MAE_INR",
        ascending=False,
    ).plot.barh(
        x="Model_ID",
        y="Mean_MAE_INR",
        legend=False,
        ax=ax,
    )

    ax.set_title("Top 20 Model Configurations")
    ax.set_xlabel("Mean CV MAE (INR)")
    ax.set_ylabel("")

    save(fig, "01_top_20_model_ranking.png")

    # Figure 2: best model from each family.

    fig, ax = plt.subplots(figsize=(11, 7))

    algorithms.sort_values(
        "Best_MAE_INR",
        ascending=False,
    ).plot.barh(
        x="Algorithm",
        y="Best_MAE_INR",
        legend=False,
        ax=ax,
    )

    ax.set_title("Best MAE by Algorithm")
    ax.set_xlabel("Mean CV MAE (INR)")

    save(fig, "02_algorithm_comparison.png")

    # Figure 3: MAE versus RMSE trade-off.

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.scatterplot(
        data=summary,
        x="Mean_MAE_INR",
        y="Mean_RMSE_INR",
        hue="Algorithm",
        ax=ax,
    )

    ax.set_title("MAE and RMSE Trade-off")

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    save(fig, "03_mae_rmse_tradeoff.png")

    # Figure 4: R2 comparison.

    fig, ax = plt.subplots(figsize=(12, 8))

    summary.nlargest(
        20,
        "Mean_R2",
    ).sort_values(
        "Mean_R2"
    ).plot.barh(
        x="Model_ID",
        y="Mean_R2",
        legend=False,
        ax=ax,
    )

    ax.set_title("Top 20 Models by Mean CV R2")

    save(fig, "04_r2_comparison.png")

    # Figure 5: MAPE comparison.

    fig, ax = plt.subplots(figsize=(12, 8))

    summary.nsmallest(
        20,
        "OOF_MAPE_Percentage",
    ).sort_values(
        "OOF_MAPE_Percentage",
        ascending=False,
    ).plot.barh(
        x="Model_ID",
        y="OOF_MAPE_Percentage",
        legend=False,
        ax=ax,
    )

    ax.set_title("Top 20 Models by MAPE")

    save(fig, "05_mape_comparison.png")

    # Figure 6: target transformation contributions.

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.barplot(
        data=targets,
        x="Algorithm",
        y="MAE_Improvement_Percentage",
        hue="Feature_Configuration",
        ax=ax,
    )

    ax.axhline(0, linestyle="--")
    ax.tick_params(axis="x", rotation=40)
    ax.set_title("Log Target Transformation Contribution")

    save(fig, "06_target_contributions.png")

    # Figure 7: full vehicle name contribution.

    name_features = features[
        features["Comparison"]
        == "Full vehicle name contribution"
    ]

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.barplot(
        data=name_features,
        x="Algorithm",
        y="MAE_Improvement_Percentage",
        hue="Target_Mode",
        ax=ax,
    )

    ax.axhline(0, linestyle="--")
    ax.tick_params(axis="x", rotation=40)
    ax.set_title("Full Vehicle Name: F5 versus F6")

    save(fig, "07_vehicle_name_contribution.png")

    # Figure 8: premium prediction performance.

    fig, ax = plt.subplots(figsize=(12, 7))

    summary.nsmallest(
        15,
        "Premium_MAE_INR",
    ).sort_values(
        "Premium_MAE_INR",
        ascending=False,
    ).plot.barh(
        x="Model_ID",
        y="Premium_MAE_INR",
        legend=False,
        ax=ax,
    )

    ax.set_title("Best Premium Vehicle Models")

    save(fig, "08_premium_vehicle_comparison.png")

    # Figure 9: price segment performance.

    selected_segments = segments[
        segments["Model_ID"].isin(
            shortlist["Model_ID"]
        )
    ]

    heatmap = selected_segments.pivot(
        index="Model_ID",
        columns="Price_Segment",
        values="MAE_INR",
    ).reindex(columns=PRICE_LABELS)

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        heatmap / 1000,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        ax=ax,
    )

    ax.set_title("Price Segment MAE (Thousands of INR)")

    save(fig, "09_price_segment_heatmap.png")

    # Figure 10: residual correlation.

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        vmin=-1,
        vmax=1,
        center=0,
        cmap="coolwarm",
        ax=ax,
    )

    ax.set_title("Shortlisted Model Residual Correlation")

    save(fig, "10_residual_correlation.png")

    # Figure 11: exploratory blend diagnostics.

    best_pairs = pairs.head(10).copy()

    best_pairs["Pair"] = (
        best_pairs["Model_A"]
        + " + "
        + best_pairs["Model_B"]
    )

    fig, ax = plt.subplots(figsize=(13, 9))

    best_pairs.set_index("Pair")[[
        "Best_Individual_MAE_INR",
        "Equal_Weight_Blend_MAE_INR",
    ]].sort_values(
        "Equal_Weight_Blend_MAE_INR",
        ascending=False,
    ).plot.barh(ax=ax)

    ax.set_title(
        "Exploratory Equal-Weight OOF Blends"
    )

    save(fig, "11_blending_diagnostics.png")

    # Figure 12: Pareto-optimal models.

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.scatterplot(
        data=pareto,
        x="Mean_MAE_INR",
        y="Premium_MAE_INR",
        hue="Pareto_Optimal",
        style="Pareto_Optimal",
        ax=ax,
    )

    ax.set_title(
        "Overall versus Premium MAE: Pareto Analysis"
    )

    save(fig, "12_pareto_analysis.png")

    # Figure 13: prediction reliability.

    fig, ax = plt.subplots(figsize=(12, 8))

    summary.nlargest(
        20,
        "Within_20_Percent",
    ).sort_values(
        "Within_20_Percent"
    ).plot.barh(
        x="Model_ID",
        y="Within_20_Percent",
        legend=False,
        ax=ax,
    )

    ax.set_title("Predictions Within 20% of Actual Price")
    ax.set_xlabel("Percentage of Vehicles")

    save(fig, "13_prediction_reliability.png")

    # Figure 14: CV stability.

    fig, ax = plt.subplots(figsize=(12, 8))

    top = summary.head(20).iloc[::-1]

    ax.barh(
        top["Model_ID"],
        top["Mean_MAE_INR"],
        xerr=top["SD_MAE_INR"],
        capsize=3,
    )

    ax.set_title("Cross-Validation MAE Stability")
    ax.set_xlabel("Mean MAE +/- Fold Standard Deviation")

    save(fig, "14_cv_stability.png")

    # Figure 15: prediction bias.

    fig, ax = plt.subplots(figsize=(12, 8))

    summary.head(20).sort_values(
        "Mean_Error_INR"
    ).plot.barh(
        x="Model_ID",
        y="Mean_Error_INR",
        legend=False,
        ax=ax,
    )

    ax.axvline(0, linestyle="--")
    ax.set_title("Prediction Bias of Top 20 MAE Models")

    save(fig, "15_prediction_bias.png")

    return generated


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

def validate_results(
    dataset,
    original,
    predictions,
    summary,
    folds,
    inventory,
    duplicates,
    alignment,
    ranking_validation,
    original_integrity,
    manifest,
    segments,
    shortlist,
    pairs,
    correlation,
    pareto,
    targets,
):

    records = []

    def check(name, passed):

        records.append({
            "Test": name,
            "Passed": bool(passed),
        })

    check(
        "Training record count",
        len(dataset) == EXPECTED_RECORDS,
    )

    check(
        "Expected source reports",
        len(inventory) == 9,
    )

    check(
        "Original source integrity",
        original_integrity["Passed"].all(),
    )

    check(
        "Current source integrity",
        verify_current_manifest(manifest),
    )

    check(
        "Expected unique model configurations",
        len(summary) == EXPECTED_MODELS,
    )

    check(
        "Expected unique OOF predictions",
        len(predictions)
        == EXPECTED_MODELS * EXPECTED_RECORDS,
    )

    check(
        "Expected model-fold combinations",
        len(folds) == EXPECTED_MODELS * CV_FOLDS,
    )

    check(
        "Unique model-row combinations",
        not predictions.duplicated([
            "Model_ID",
            "Training_Row_Index",
        ]).any(),
    )

    check(
        "Complete OOF coverage",
        predictions.groupby("Model_ID").size()
        .eq(EXPECTED_RECORDS).all(),
    )

    check(
        "Repeated experiments reproduced",
        duplicates["Passed"].all(),
    )

    check(
        "Expected repeated configurations",
        len(duplicates) == 8,
    )

    check(
        "Prediction alignment",
        alignment["Passed"].all(),
    )

    check(
        "Previous ranking metrics reproduced",
        ranking_validation["Passed"].all(),
    )

    check(
        "Finite predictions",
        np.isfinite(
            predictions["Predicted_Price_INR"]
        ).all(),
    )

    check(
        "Positive log predictions",
        predictions.loc[
            predictions["Target_Mode"] == "log",
            "Predicted_Price_INR",
        ].gt(0).all(),
    )

    check(
        "Mean CV and pooled MAE agreement",
        np.allclose(
            summary["Mean_MAE_INR"],
            summary["OOF_MAE_INR"],
        ),
    )

    check(
        "Complete price segment coverage",
        segments.groupby("Model_ID")["Records"]
        .sum().eq(EXPECTED_RECORDS).all(),
    )

    check(
        "Unique shortlist models",
        shortlist["Model_ID"].is_unique,
    )

    check(
        "Shortlist models exist",
        shortlist["Model_ID"].isin(
            summary["Model_ID"]
        ).all(),
    )

    check(
        "Expected diversity pairs",
        len(pairs)
        == len(shortlist) * (len(shortlist) - 1) // 2,
    )

    check(
        "Finite residual correlations",
        np.isfinite(
            correlation.to_numpy()
        ).all(),
    )

    check(
        "Symmetric correlation matrix",
        np.allclose(
            correlation.to_numpy(),
            correlation.to_numpy().T,
        ),
    )

    check(
        "Correlation diagonal equals one",
        np.allclose(
            np.diag(correlation),
            1,
        ),
    )

    check(
        "Pareto-optimal models identified",
        pareto["Pareto_Optimal"].any(),
    )

    check(
        "Primary MAE leader is Pareto optimal",
        pareto.loc[
            pareto["Model_ID"]
            == summary.iloc[0]["Model_ID"],
            "Pareto_Optimal",
        ].iloc[0],
    )

    check(
        "Matched target comparisons",
        len(targets) == 24,
    )

    check(
        "Dataset unchanged",
        dataset.equals(original),
    )

    result = pd.DataFrame(records)

    save_csv(
        result,
        "ensemble_research_validation.csv",
    )

    assert result["Passed"].all(), (
        "Comprehensive research validation failed. "
        "Inspect ensemble_research_validation.csv."
    )

    return result


# ============================================================
# 18. RESEARCH REPORT GENERATION
# ============================================================

def generate_research_report(
    summary,
    algorithms,
    targets,
    features,
    shortlist,
    pairs,
    pareto,
    validation,
):

    best = summary.iloc[0]

    best_rmse = summary.loc[
        summary["Mean_RMSE_INR"].idxmin()
    ]

    best_premium = summary.loc[
        summary["Premium_MAE_INR"].idxmin()
    ]

    best_blend = pairs.iloc[0]

    log_improved = int(
        targets["MAE_Improvement_Percentage"]
        .gt(0).sum()
    )

    name_comparisons = features[
        features["Comparison"]
        == "Full vehicle name contribution"
    ]

    name_improved = int(
        name_comparisons[
            "MAE_Improvement_Percentage"
        ].gt(0).sum()
    )

    lines = [
        "# Comprehensive Ensemble Research Report",
        "",
        "## Intelligent Used Car Price Prediction",
        "",
        "Phase 6.6 - MSc Data Science Research",
        "",
        "## Experimental Methodology",
        "",
        f"- Training records: {EXPECTED_RECORDS:,}",
        f"- Unique configurations: {len(summary)}",
        f"- Cross-validation folds: {CV_FOLDS}",
        "- Primary metric: MAE in INR",
        "- New model fits: 0",
        "- Independent test evaluation: Not performed",
        "",
        "## Primary Performance Findings",
        "",
        f"- Best MAE model: {best['Model_ID']}",
        f"- Mean CV MAE: INR "
        f"{best['Mean_MAE_INR']:,.2f}",
        f"- Mean CV RMSE: INR "
        f"{best['Mean_RMSE_INR']:,.2f}",
        f"- Mean CV R2: {best['Mean_R2']:.6f}",
        f"- OOF MAPE: "
        f"{best['OOF_MAPE_Percentage']:.2f}%",
        f"- Improvement over Linear Regression: "
        f"{best['MAE_Improvement_vs_Linear_Percentage']:.2f}%",
        "",
        "## Alternative Performance Leaders",
        "",
        f"- Lowest RMSE model: {best_rmse['Model_ID']}",
        f"- Lowest premium MAE model: "
        f"{best_premium['Model_ID']}",
        "",
        "## Algorithm Comparison",
        "",
        "| Algorithm | Best Model | MAE (INR) |",
        "|---|---|---:|",
    ]

    for row in algorithms.itertuples(index=False):

        lines.append(
            f"| {row.Algorithm} | "
            f"{row.Best_Model} | "
            f"{row.Best_MAE_INR:,.2f} |"
        )

    lines.extend([
        "",
        "## Research Contributions",
        "",
        f"- Log target improved "
        f"{log_improved}/{len(targets)} "
        "matched configurations.",
        f"- Full vehicle name improved "
        f"{name_improved}/{len(name_comparisons)} "
        "matched F5/F6 comparisons.",
        f"- Pareto-optimal configurations: "
        f"{int(pareto['Pareto_Optimal'].sum())}.",
        "",
        "## Model Diversity",
        "",
        f"- Provisional shortlist: "
        f"{len(shortlist)} models.",
        f"- Pairwise comparisons: {len(pairs)}.",
        f"- Best exploratory equal-weight blend: "
        f"{best_blend['Model_A']} + "
        f"{best_blend['Model_B']}.",
        f"- Exploratory blend MAE: INR "
        f"{best_blend['Equal_Weight_Blend_MAE_INR']:,.2f}.",
        "",
        "Blend results are exploratory and require "
        "independent or nested validation.",
        "",
        "## Validation",
        "",
        f"- Validation checks passed: "
        f"{int(validation['Passed'].sum())}"
        f"/{len(validation)}.",
        "",
        "## Next Research Phase",
        "",
        "Hyperparameter optimization using nested "
        "cross-validation, followed by grouped "
        "robustness testing and controlled ablation.",
        "",
        "## Conclusion",
        "",
        "The current model rankings are provisional. "
        "No final production model has been selected.",
    ])

    path = REPORT_DIR / "ENSEMBLE_RESEARCH_REPORT.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 19. MAIN EXPERIMENT
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 75)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 6.6: COMPREHENSIVE MODEL COMPARISON")
    print("=" * 75)

    original_integrity = (
        verify_original_manifest()
    )

    manifest = create_source_manifest()

    dataset = load_training_data()

    original = dataset.copy(deep=True)

    predictions, inventory, duplicates = (
        consolidate_predictions()
    )

    alignment = verify_prediction_alignment(
        predictions,
        dataset,
    )

    summary, folds = recompute_metrics(
        predictions
    )

    ranking_validation = verify_previous_ranking(
        summary
    )

    multi_metric = create_multi_metric_ranking(
        summary
    )

    pareto = create_pareto_analysis(
        summary
    )

    algorithms = analyze_algorithms(
        summary
    )

    targets = analyze_target_contributions(
        summary
    )

    features = analyze_feature_contributions(
        summary
    )

    segments = analyze_price_segments(
        predictions
    )

    paired, paired_folds = (
        compare_with_benchmark(predictions)
    )

    shortlist = create_model_shortlist(
        summary
    )

    pairs, correlation = analyze_model_diversity(
        predictions,
        shortlist,
    )

    optimization_plan = create_optimization_plan(
        shortlist
    )

    limitations = create_limitations()

    validation = validate_results(
        dataset,
        original,
        predictions,
        summary,
        folds,
        inventory,
        duplicates,
        alignment,
        ranking_validation,
        original_integrity,
        manifest,
        segments,
        shortlist,
        pairs,
        correlation,
        pareto,
        targets,
    )

    reports = {
        "complete_model_ranking.csv":
            summary,

        "complete_fold_results.csv":
            folds,

        "complete_oof_predictions.csv":
            predictions,

        "multi_metric_model_ranking.csv":
            multi_metric,

        "pareto_model_analysis.csv":
            pareto,

        "algorithm_comparison.csv":
            algorithms,

        "target_contribution_analysis.csv":
            targets,

        "feature_contribution_analysis.csv":
            features,

        "price_segment_comparison.csv":
            segments,

        "benchmark_paired_comparison.csv":
            paired,

        "benchmark_paired_fold_comparison.csv":
            paired_folds,

        "provisional_model_shortlist.csv":
            shortlist,

        "model_diversity_analysis.csv":
            pairs,

        "hyperparameter_optimization_plan.csv":
            optimization_plan,

        "research_limitations.csv":
            limitations,
    }

    for filename, dataframe in reports.items():

        save_csv(dataframe, filename)

    figures = create_figures(
        summary,
        algorithms,
        targets,
        features,
        segments,
        shortlist,
        correlation,
        pairs,
        pareto,
    )

    generate_research_report(
        summary,
        algorithms,
        targets,
        features,
        shortlist,
        pairs,
        pareto,
        validation,
    )

    best = summary.iloc[0]

    best_rmse = summary.loc[
        summary["Mean_RMSE_INR"].idxmin()
    ]

    best_r2 = summary.loc[
        summary["Mean_R2"].idxmax()
    ]

    best_premium = summary.loc[
        summary["Premium_MAE_INR"].idxmin()
    ]

    best_blend = pairs.iloc[0]

    settings = {
        "phase": "6.6",
        "primary_metric": "MAE_INR",
        "benchmark_model": best["Model_ID"],
        "benchmark_mae_inr":
            float(best["Mean_MAE_INR"]),
        "benchmark_rmse_inr":
            float(best["Mean_RMSE_INR"]),
        "benchmark_r2":
            float(best["Mean_R2"]),
        "benchmark_mape":
            float(best["OOF_MAPE_Percentage"]),
        "benchmark_premium_mae_inr":
            float(best["Premium_MAE_INR"]),
        "training_records": len(dataset),
        "unique_model_configurations":
            len(summary),
        "cv_folds": CV_FOLDS,
        "new_model_fits": 0,
        "shortlist":
            shortlist["Model_ID"].tolist(),
        "selection_status": "Provisional",
        "final_model_selected": False,
        "reserved_test_dataset_accessed": False,
        "production_model_saved": False,
    }

    with open(
        REPORT_DIR / "ensemble_benchmark_settings.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            settings,
            file,
            indent=4,
        )

    summary_records = [
        ("Phase", "6.6"),
        ("Training Records", len(dataset)),
        ("Source Reports", len(inventory)),
        ("Original Source Fingerprints",
         len(original_integrity)),
        ("Current Source Fingerprints",
         len(manifest)),
        ("Original Model Occurrences",
         inventory["Configurations"].sum()),
        ("Repeated Model Occurrences",
         len(duplicates)),
        ("Unique Model Configurations",
         len(summary)),
        ("Algorithm Families",
         len(algorithms)),
        ("Unique OOF Predictions",
         len(predictions)),
        ("Model Fold Results",
         len(folds)),
        ("Matched Target Comparisons",
         len(targets)),
        ("Log Target Configurations Improved",
         int(
             targets["MAE_Improvement_Percentage"]
             .gt(0).sum()
         )),
        ("Feature Contribution Comparisons",
         len(features)),
        ("Price Segment Comparisons",
         len(segments)),
        ("Pareto Optimal Models",
         int(pareto["Pareto_Optimal"].sum())),
        ("Shortlisted Models",
         len(shortlist)),
        ("Model Diversity Pairs",
         len(pairs)),
        ("Diagnostic Blends Improved",
         int(
             pairs["Blend_Improves_Both_Models"]
             .sum()
         )),
        ("Optimization Candidates",
         len(optimization_plan)),
        ("Best MAE Model",
         best["Model_ID"]),
        ("Best Mean MAE INR",
         best["Mean_MAE_INR"]),
        ("Corresponding Mean RMSE INR",
         best["Mean_RMSE_INR"]),
        ("Corresponding Mean R2",
         best["Mean_R2"]),
        ("Best RMSE Model",
         best_rmse["Model_ID"]),
        ("Lowest Mean RMSE INR",
         best_rmse["Mean_RMSE_INR"]),
        ("Best R2 Model",
         best_r2["Model_ID"]),
        ("Highest Mean R2",
         best_r2["Mean_R2"]),
        ("Best Premium Model",
         best_premium["Model_ID"]),
        ("Lowest Premium MAE INR",
         best_premium["Premium_MAE_INR"]),
        ("Best Diagnostic Blend Model A",
         best_blend["Model_A"]),
        ("Best Diagnostic Blend Model B",
         best_blend["Model_B"]),
        ("Best Diagnostic Blend MAE INR",
         best_blend["Equal_Weight_Blend_MAE_INR"]),
        ("MAE Improvement vs Linear Percentage",
         best["MAE_Improvement_vs_Linear_Percentage"]),
        ("Validation Tests Passed",
         int(validation["Passed"].sum())),
        ("Research Figures Generated",
         len(figures)),
        ("Research Limitations",
         len(limitations)),
        ("New Model Fits", 0),
        ("Dataset Modified", False),
        ("Reserved Test Dataset Accessed", False),
        ("Final Model Selected", False),
        ("Production Model Saved", False),
        ("Total Runtime Seconds",
         time.perf_counter() - start),
    ]

    experiment_summary = pd.DataFrame(
        summary_records,
        columns=["Metric", "Value"],
    )

    save_csv(
        experiment_summary,
        "ensemble_research_summary.csv",
    )

    print("\nTOP 20 MODEL CONFIGURATIONS")

    print(
        summary[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2",
        ]].head(20).to_string(index=False)
    )

    print("\nPROVISIONAL MODEL SHORTLIST")

    print(
        shortlist[[
            "Model_ID",
            "Mean_MAE_INR",
            "Selection_Reason",
        ]].to_string(index=False)
    )

    print("\nBEST EXPLORATORY MODEL BLENDS")

    print(
        pairs[[
            "Model_A",
            "Model_B",
            "Residual_Pearson",
            "Equal_Weight_Blend_MAE_INR",
        ]].head(10).to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")

    print(
        experiment_summary.to_string(
            index=False
        )
    )

    print("\nReports saved to:", REPORT_DIR)
    print("Figures saved to:", FIGURE_DIR)

    print("\nPHASE 6.6 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
