"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 6.5A: Standardized CatBoost Regression
Experiment: E04

MSc Data Science Research Project
"""

import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import sparse
from catboost import CatBoostRegressor
import catboost

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
    build_preprocessor,
)

from experiment_config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    CV_FOLDS,
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENT_ID = "E04"
MODEL_NAME = "CatBoost"

FEATURE_CONFIGURATIONS = ["F2", "F5", "F6"]
TARGET_MODES = ["raw", "log"]

ITERATIONS = 200

REPORT_DIR = PROJECT_ROOT / "reports" / "catboost"
FIGURE_DIR = REPORT_DIR / "figures"

BENCHMARK_DIR = PROJECT_ROOT / "reports" / "baseline_research"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300

MODEL_PARAMETERS = {
    "iterations": ITERATIONS,
    "learning_rate": 0.05,
    "depth": 3,
    "loss_function": "RMSE",
    "l2_leaf_reg": 3.0,
    "random_seed": RANDOM_STATE,
    "thread_count": 1,
    "task_type": "CPU",
    "grow_policy": "SymmetricTree",
    "boosting_type": "Plain",
    "allow_writing_files": False,
    "verbose": False,
}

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


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def save_csv(dataframe, filename):
    dataframe.to_csv(
        REPORT_DIR / filename,
        index=False,
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def verify_source_manifest():

    manifest = pd.read_csv(
        BENCHMARK_DIR / "research_source_manifest.csv"
    )

    records = []

    for row in manifest.itertuples(index=False):

        path = PROJECT_ROOT / row.Relative_Path

        current_hash = (
            sha256_file(path)
            if path.exists()
            else "MISSING"
        )

        records.append({
            "Source": row.Source,
            "Relative_Path": row.Relative_Path,
            "Expected_SHA256": row.SHA256,
            "Current_SHA256": current_hash,
            "Passed": current_hash == row.SHA256,
        })

    result = pd.DataFrame(records)

    save_csv(
        result,
        "source_integrity_validation.csv",
    )

    assert result["Passed"].all(), (
        "Source integrity verification failed."
    )

    return result


def to_dense(matrix):

    if sparse.issparse(matrix):
        matrix = matrix.toarray()

    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    assert np.isfinite(matrix).all()

    return matrix


def transform_target(y, mode):

    y = np.asarray(y, dtype=float)

    assert np.all(y > 0)

    if mode == "log":
        return np.log(y)

    return y


def inverse_target(predictions, mode):

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if mode == "log":
        predictions = np.exp(predictions)

    assert np.isfinite(predictions).all()

    return predictions


def assign_price_segments(prices):

    return pd.cut(
        prices,
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False,
    )


# ============================================================
# 3. CATBOOST CROSS-VALIDATION
# ============================================================

def evaluate_configuration(
    dataset,
    configuration,
    target_mode,
):

    model_id = (
        f"{MODEL_NAME}_{configuration}_{target_mode}"
    )

    X, y = prepare_xy(
        dataset,
        configuration=configuration,
    )

    y_array = y.to_numpy(dtype=float)

    splits = get_verified_cv_splits(X, y)

    fold_records = []
    importance_records = []
    learning_records = []
    warning_records = []

    oof_predictions = np.full(
        len(dataset),
        np.nan,
    )

    oof_folds = np.zeros(
        len(dataset),
        dtype=int,
    )

    print("\n" + "=" * 70)
    print("MODEL:", model_id)
    print("=" * 70)

    for fold, (train_idx, val_idx) in enumerate(
        splits,
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y_array[train_idx]
        y_val = y_array[val_idx]

        # Fit preprocessing exclusively on the training fold.

        preprocessor = build_preprocessor(
            configuration=configuration,
            scale=False,
        )

        X_train_encoded = to_dense(
            preprocessor.fit_transform(X_train)
        )

        X_val_encoded = to_dense(
            preprocessor.transform(X_val)
        )

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        y_train_transformed = transform_target(
            y_train,
            target_mode,
        )

        model = CatBoostRegressor(
            **MODEL_PARAMETERS
        )

        start = time.perf_counter()

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            model.fit(
                X_train_encoded,
                y_train_transformed,
                use_best_model=False,
            )

        fit_time = time.perf_counter() - start

        for warning in captured:

            warning_records.append({
                "Model_ID": model_id,
                "Fold": fold,
                "Warning_Category":
                    warning.category.__name__,
                "Warning_Message":
                    str(warning.message),
            })

        assert model.tree_count_ == ITERATIONS

        start = time.perf_counter()

        val_predictions = inverse_target(
            model.predict(X_val_encoded),
            target_mode,
        )

        prediction_time = (
            time.perf_counter() - start
        )

        train_predictions = inverse_target(
            model.predict(X_train_encoded),
            target_mode,
        )

        if target_mode == "log":
            assert np.all(val_predictions > 0)

        validation_metrics = calculate_metrics(
            y_val,
            val_predictions,
        )

        training_metrics = calculate_metrics(
            y_train,
            train_predictions,
        )

        assert np.isnan(
            oof_predictions[val_idx]
        ).all()

        oof_predictions[val_idx] = val_predictions
        oof_folds[val_idx] = fold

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
            "Trees": model.tree_count_,
            **validation_metrics,
            "Training_MAE_INR":
                training_metrics["MAE_INR"],
            "Training_R2":
                training_metrics["R2"],
            "MAE_Generalization_Gap_INR":
                validation_metrics["MAE_INR"]
                - training_metrics["MAE_INR"],
            "Fit_Time_Seconds": fit_time,
            "Prediction_Time_Seconds":
                prediction_time,
            "Training_Warnings": len(captured),
        })

        # CatBoost PredictionValuesChange importance.

        importance = np.asarray(
            model.get_feature_importance(
                type="PredictionValuesChange"
            ),
            dtype=float,
        )

        assert len(importance) == len(feature_names)
        assert np.isfinite(importance).all()
        assert importance.sum() > 0

        importance = importance / importance.sum()

        for name, value in zip(
            feature_names,
            importance,
        ):

            importance_records.append({
                "Model_ID": model_id,
                "Fold": fold,
                "Encoded_Feature": name,
                "Importance": value,
            })

        # Evaluate each boosting stage.
        # Validation data does not influence training.

        for stage, predictions in enumerate(
            model.staged_predict(
                X_val_encoded,
                eval_period=1,
            ),
            start=1,
        ):

            predictions = inverse_target(
                predictions,
                target_mode,
            )

            stage_mae = np.mean(
                np.abs(y_val - predictions)
            )

            learning_records.append({
                "Model_ID": model_id,
                "Feature_Configuration":
                    configuration,
                "Target_Mode": target_mode,
                "Fold": fold,
                "Stage": stage,
                "MAE_INR": stage_mae,
            })

        print(
            f"Fold {fold}/{CV_FOLDS} | "
            f"MAE: INR "
            f"{validation_metrics['MAE_INR']:,.2f} | "
            f"R2: {validation_metrics['R2']:.4f} | "
            f"Time: {fit_time:.2f}s"
        )

    assert np.isfinite(oof_predictions).all()
    assert np.all(oof_folds > 0)

    residuals = y_array - oof_predictions

    oof = pd.DataFrame({
        "Training_Row_Index":
            np.arange(len(dataset)),
        "Model_ID": model_id,
        "Model": MODEL_NAME,
        "Feature_Configuration": configuration,
        "Target_Mode": target_mode,
        "Fold": oof_folds,
        "Actual_Price_INR": y_array,
        "Predicted_Price_INR": oof_predictions,
        "Residual_INR": residuals,
        "Absolute_Error_INR": np.abs(residuals),
        "Percentage_Error":
            np.abs(residuals) / y_array * 100,
    })

    return (
        pd.DataFrame(fold_records),
        oof,
        pd.DataFrame(importance_records),
        pd.DataFrame(learning_records),
        warning_records,
    )


# ============================================================
# 4. LOAD PREVIOUS BENCHMARKS
# ============================================================

def load_benchmarks():

    with open(
        BENCHMARK_DIR / "baseline_benchmark_settings.json",
        encoding="utf-8",
    ) as file:

        ridge = json.load(file)

    ranking = pd.read_csv(
        PROJECT_ROOT
        / "reports"
        / "lightgbm"
        / "combined_model_ranking.csv"
    )

    benchmarks = {
        "Ridge": {
            "Model_ID": ridge["model_id"],
            "MAE": ridge["mean_cv_mae_inr"],
        }
    }

    algorithm_mapping = {
        "RF": "Random_Forest",
        "GB": "Gradient_Boosting",
        "XGB": "XGBoost",
        "LGB": "LightGBM",
    }

    for key, algorithm in algorithm_mapping.items():

        selected = (
            ranking[
                ranking["Algorithm"] == algorithm
            ]
            .sort_values("Mean_MAE_INR")
            .iloc[0]
        )

        benchmarks[key] = {
            "Model_ID": selected["Model_ID"],
            "MAE": selected["Mean_MAE_INR"],
        }

    return benchmarks, ranking


# ============================================================
# 5. MODEL PERFORMANCE SUMMARY
# ============================================================

def summarize_models(
    folds,
    oof,
    benchmarks,
):

    records = []

    for model_id, group in folds.groupby("Model_ID"):

        predictions = oof[
            oof["Model_ID"] == model_id
        ]

        actual = predictions["Actual_Price_INR"]
        predicted = predictions["Predicted_Price_INR"]
        errors = predictions["Percentage_Error"]

        pooled = calculate_metrics(
            actual,
            predicted,
        )

        premium = predictions[
            actual >= 2000000
        ]

        mae = group["MAE_INR"].mean()

        record = {
            "Model_ID": model_id,
            "Model": MODEL_NAME,
            "Feature_Configuration":
                group["Feature_Configuration"].iloc[0],
            "Target_Mode":
                group["Target_Mode"].iloc[0],
            "CV_Folds": len(group),
            "Mean_MAE_INR": mae,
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
                pooled["MAE_INR"],
            "OOF_RMSE_INR":
                pooled["RMSE_INR"],
            "OOF_R2":
                pooled["R2"],
            "OOF_MAPE_Percentage":
                pooled["MAPE_Percentage"],
            "Mean_Error_INR":
                pooled["Mean_Error_INR"],
            "Median_Absolute_Error_INR":
                pooled["Median_AE_INR"],
            "Within_10_Percent":
                (errors <= 10).mean() * 100,
            "Within_20_Percent":
                (errors <= 20).mean() * 100,
            "Within_30_Percent":
                (errors <= 30).mean() * 100,
            "Severe_Error_Percentage":
                (errors > 50).mean() * 100,
            "Premium_Records": len(premium),
            "Premium_MAE_INR":
                premium["Absolute_Error_INR"].mean(),
            "Premium_Mean_Error_INR":
                -premium["Residual_INR"].mean(),
            "Negative_Predictions":
                pooled["Negative_Predictions"],
            "Zero_Predictions":
                pooled["Zero_Predictions"],
            "Mean_Training_MAE_INR":
                group["Training_MAE_INR"].mean(),
            "Mean_Training_R2":
                group["Training_R2"].mean(),
            "Mean_MAE_Gap_INR":
                group[
                    "MAE_Generalization_Gap_INR"
                ].mean(),
            "Mean_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].mean(),
            "Total_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].sum(),
            "Training_Warnings":
                group["Training_Warnings"].sum(),
        }

        for key, benchmark in benchmarks.items():

            improvement = (
                (benchmark["MAE"] - mae)
                / benchmark["MAE"]
                * 100
            )

            record[
                f"MAE_Improvement_vs_{key}_Percentage"
            ] = improvement

            record[
                f"Beats_{key}_Benchmark"
            ] = mae < benchmark["MAE"]

        records.append(record)

    summary = (
        pd.DataFrame(records)
        .sort_values([
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
        ])
        .reset_index(drop=True)
    )

    summary.insert(
        0,
        "Rank",
        np.arange(1, len(summary) + 1),
    )

    return summary


# ============================================================
# 6. TARGET TRANSFORMATION COMPARISON
# ============================================================

def compare_target_modes(summary, folds):

    records = []

    for configuration in FEATURE_CONFIGURATIONS:

        selected = summary[
            summary["Feature_Configuration"]
            == configuration
        ]

        raw = selected[
            selected["Target_Mode"] == "raw"
        ].iloc[0]

        log = selected[
            selected["Target_Mode"] == "log"
        ].iloc[0]

        raw_folds = folds[
            folds["Model_ID"] == raw["Model_ID"]
        ].sort_values("Fold")

        log_folds = folds[
            folds["Model_ID"] == log["Model_ID"]
        ].sort_values("Fold")

        assert np.array_equal(
            raw_folds["Fold"],
            log_folds["Fold"],
        )

        improvement = (
            (
                raw["Mean_MAE_INR"]
                - log["Mean_MAE_INR"]
            )
            / raw["Mean_MAE_INR"]
            * 100
        )

        records.append({
            "Feature_Configuration": configuration,
            "Raw_MAE_INR": raw["Mean_MAE_INR"],
            "Log_MAE_INR": log["Mean_MAE_INR"],
            "MAE_Improvement_Percentage": improvement,
            "Raw_R2": raw["Mean_R2"],
            "Log_R2": log["Mean_R2"],
            "Raw_Premium_MAE_INR":
                raw["Premium_MAE_INR"],
            "Log_Premium_MAE_INR":
                log["Premium_MAE_INR"],
            "Folds_Improved": int(
                (
                    log_folds["MAE_INR"].to_numpy()
                    < raw_folds["MAE_INR"].to_numpy()
                ).sum()
            ),
            "Preferred_Target":
                "log" if improvement > 0 else "raw",
        })

    return pd.DataFrame(records)


# ============================================================
# 7. PRICE SEGMENT ANALYSIS
# ============================================================

def analyze_price_segments(oof):

    data = oof.copy()

    data["Segment"] = assign_price_segments(
        data["Actual_Price_INR"]
    )

    records = []

    for (model_id, segment), group in data.groupby(
        ["Model_ID", "Segment"],
        observed=True,
    ):

        metrics = calculate_metrics(
            group["Actual_Price_INR"],
            group["Predicted_Price_INR"],
        )

        records.append({
            "Model_ID": model_id,
            "Segment": str(segment),
            "Records": len(group),
            "MAE_INR": metrics["MAE_INR"],
            "RMSE_INR": metrics["RMSE_INR"],
            "MAPE_Percentage":
                metrics["MAPE_Percentage"],
            "Mean_Error_INR":
                metrics["Mean_Error_INR"],
            "Within_20_Percent":
                (
                    group["Percentage_Error"] <= 20
                ).mean() * 100,
            "Severe_Error_Percentage":
                (
                    group["Percentage_Error"] > 50
                ).mean() * 100,
        })

    return pd.DataFrame(records)


# ============================================================
# 8. FEATURE IMPORTANCE
# ============================================================

def summarize_importance(importances):

    records = []

    for model_id, group in importances.groupby(
        "Model_ID"
    ):

        pivot = group.pivot(
            index="Encoded_Feature",
            columns="Fold",
            values="Importance",
        )

        pivot = pivot.reindex(
            columns=range(1, CV_FOLDS + 1)
        ).fillna(0)

        result = pd.DataFrame({
            "Model_ID": model_id,
            "Encoded_Feature": pivot.index,
            "Mean_Importance":
                pivot.mean(axis=1).to_numpy(),
            "SD_Importance":
                pivot.std(axis=1).to_numpy(),
            "Importance_Type":
                "Normalized PredictionValuesChange",
        })

        records.append(result)

    return (
        pd.concat(records, ignore_index=True)
        .sort_values(
            ["Model_ID", "Mean_Importance"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )


# ============================================================
# 9. LEARNING CURVE DIAGNOSTICS
# ============================================================

def analyze_learning_curves(learning):

    aggregated = (
        learning.groupby(
            ["Model_ID", "Stage"],
            as_index=False,
        )
        .agg(
            Mean_MAE_INR=("MAE_INR", "mean"),
            SD_MAE_INR=("MAE_INR", "std"),
            Folds=("Fold", "nunique"),
        )
    )

    records = []

    for model_id, group in aggregated.groupby(
        "Model_ID"
    ):

        best = group.loc[
            group["Mean_MAE_INR"].idxmin()
        ]

        final = group[
            group["Stage"] == ITERATIONS
        ].iloc[0]

        records.append({
            "Model_ID": model_id,
            "Diagnostic_Best_Stage":
                int(best["Stage"]),
            "Diagnostic_Minimum_MAE_INR":
                best["Mean_MAE_INR"],
            "Final_Stage": ITERATIONS,
            "Final_Stage_MAE_INR":
                final["Mean_MAE_INR"],
        })

    return aggregated, pd.DataFrame(records)


# ============================================================
# 10. PAIRED BENCHMARK COMPARISONS
# ============================================================

def load_reference_predictions(
    reference_key,
    benchmark,
):

    paths = {
        "Ridge":
            "target_transformation/"
            "target_oof_predictions.csv",

        "RF":
            "random_forest/"
            "random_forest_oof_predictions.csv",

        "GB":
            "gradient_boosting/"
            "gradient_boosting_oof_predictions.csv",

        "XGB":
            "xgboost/"
            "xgboost_oof_predictions.csv",

        "LGB":
            "lightgbm/"
            "lightgbm_oof_predictions.csv",
    }

    path = (
        PROJECT_ROOT
        / "reports"
        / paths[reference_key]
    )

    reference = pd.read_csv(path)

    if "Model_ID" not in reference.columns:

        reference["Model_ID"] = (
            reference["Model"].astype(str)
            + "_"
            + reference[
                "Feature_Configuration"
            ].astype(str)
            + "_"
            + reference["Target_Mode"].astype(str)
        )

    reference = reference[
        reference["Model_ID"]
        == benchmark["Model_ID"]
    ].copy()

    assert len(reference) == 5540

    assert reference[
        "Training_Row_Index"
    ].is_unique

    assert np.isclose(
        reference["Absolute_Error_INR"].mean(),
        benchmark["MAE"],
    )

    return reference


def compare_with_reference(
    oof,
    reference,
    reference_id,
):

    records = []
    fold_records = []

    columns = [
        "Training_Row_Index",
        "Fold",
        "Actual_Price_INR",
        "Absolute_Error_INR",
    ]

    for model_id, group in oof.groupby("Model_ID"):

        merged = group[columns].merge(
            reference[columns],
            on="Training_Row_Index",
            suffixes=("_CatBoost", "_Reference"),
            validate="one_to_one",
        )

        assert len(merged) == len(group)

        assert np.array_equal(
            merged["Fold_CatBoost"],
            merged["Fold_Reference"],
        )

        assert np.allclose(
            merged["Actual_Price_INR_CatBoost"],
            merged["Actual_Price_INR_Reference"],
        )

        merged["AE_Reduction"] = (
            merged["Absolute_Error_INR_Reference"]
            - merged["Absolute_Error_INR_CatBoost"]
        )

        premium = merged[
            merged["Actual_Price_INR_CatBoost"]
            >= 2000000
        ]

        improved_folds = 0

        for fold, fold_group in merged.groupby(
            "Fold_CatBoost"
        ):

            reduction = fold_group[
                "AE_Reduction"
            ].mean()

            improved_folds += int(reduction > 0)

            fold_records.append({
                "Model_ID": model_id,
                "Reference_Model": reference_id,
                "Fold": fold,
                "Reference_MAE_INR":
                    fold_group[
                        "Absolute_Error_INR_Reference"
                    ].mean(),
                "CatBoost_MAE_INR":
                    fold_group[
                        "Absolute_Error_INR_CatBoost"
                    ].mean(),
                "MAE_Reduction_INR": reduction,
                "Improved": reduction > 0,
            })

        records.append({
            "Model_ID": model_id,
            "Reference_Model": reference_id,
            "Mean_AE_Reduction_INR":
                merged["AE_Reduction"].mean(),
            "Vehicles_Improved_Percentage":
                (
                    merged["AE_Reduction"] > 0
                ).mean() * 100,
            "Folds_Improved": improved_folds,
            "Premium_MAE_Reduction_INR":
                premium["AE_Reduction"].mean(),
        })

    return (
        pd.DataFrame(records),
        pd.DataFrame(fold_records),
    )


# ============================================================
# 11. COMBINED PROJECT LEADERBOARD
# ============================================================

def create_combined_ranking(
    previous_ranking,
    summary,
):

    columns = [
        "Model_ID",
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Mean_R2",
        "Algorithm",
    ]

    current = summary.copy()
    current["Algorithm"] = MODEL_NAME

    combined = pd.concat(
        [
            previous_ranking[columns],
            current[columns],
        ],
        ignore_index=True,
    )

    assert combined["Model_ID"].is_unique

    combined = combined.sort_values([
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
    ]).reset_index(drop=True)

    combined.insert(
        0,
        "Rank",
        np.arange(1, len(combined) + 1),
    )

    return combined


# ============================================================
# 12. RESEARCH VISUALIZATIONS
# ============================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_figures(
    summary,
    folds,
    oof,
    segments,
    importance,
    learning,
    combined,
):

    generated = []

    # Figures 1-7: performance metrics.

    metrics = [
        ("Mean_MAE_INR", "Mean CV MAE (INR)", "01_mae"),
        ("Mean_RMSE_INR", "Mean CV RMSE (INR)", "02_rmse"),
        ("Mean_R2", "Mean CV R2", "03_r2"),
        ("OOF_MAPE_Percentage", "MAPE (%)", "04_mape"),
        ("Premium_MAE_INR", "Premium MAE (INR)", "05_premium"),
        ("Mean_MAE_Gap_INR", "Generalization Gap", "06_gap"),
        ("Mean_Fit_Time_Seconds", "Mean Fit Time (s)", "07_time"),
    ]

    for metric, label, filename in metrics:

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            summary["Model_ID"],
            summary[metric],
        )

        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.set_title(f"CatBoost: {label}")
        ax.grid(axis="x", alpha=0.25)

        filename += ".png"

        save_figure(fig, filename)
        generated.append(filename)

    # Figure 8: raw vs log.

    pivot = summary.pivot(
        index="Feature_Configuration",
        columns="Target_Mode",
        values="Mean_MAE_INR",
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    pivot[["raw", "log"]].plot.bar(ax=ax)

    ax.set_ylabel("Mean CV MAE (INR)")
    ax.set_title("CatBoost Raw vs Log Target")
    ax.tick_params(axis="x", rotation=0)

    filename = "08_raw_vs_log.png"
    save_figure(fig, filename)
    generated.append(filename)

    # Figure 9: fold stability.

    fig, ax = plt.subplots(figsize=(11, 6))

    for model_id, group in folds.groupby("Model_ID"):

        group = group.sort_values("Fold")

        ax.plot(
            group["Fold"],
            group["MAE_INR"],
            marker="o",
            label=model_id,
        )

    ax.set_xlabel("Validation Fold")
    ax.set_ylabel("MAE (INR)")
    ax.set_title("Cross-Validation Stability")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    filename = "09_cv_stability.png"
    save_figure(fig, filename)
    generated.append(filename)

    best_id = summary.iloc[0]["Model_ID"]

    best_oof = oof[
        oof["Model_ID"] == best_id
    ]

    actual = best_oof["Actual_Price_INR"]
    predicted = best_oof["Predicted_Price_INR"]

    # Figure 10: actual vs predicted.

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        actual,
        predicted,
        alpha=0.3,
        s=12,
    )

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
    )

    ax.set_xlabel("Actual Price (INR)")
    ax.set_ylabel("Predicted Price (INR)")
    ax.set_title(f"Actual vs Predicted: {best_id}")

    filename = "10_actual_vs_predicted.png"
    save_figure(fig, filename)
    generated.append(filename)

    # Figure 11: residual analysis.

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        predicted,
        best_oof["Residual_INR"],
        alpha=0.3,
        s=12,
    )

    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted Price (INR)")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title(f"Residual Analysis: {best_id}")

    filename = "11_residual_analysis.png"
    save_figure(fig, filename)
    generated.append(filename)

    # Figure 12: feature importance.

    top = importance[
        importance["Model_ID"] == best_id
    ].nlargest(
        15,
        "Mean_Importance",
    ).sort_values("Mean_Importance")

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        top["Encoded_Feature"],
        top["Mean_Importance"] * 100,
    )

    ax.set_xlabel("Normalized Importance (%)")
    ax.set_title(f"Feature Importance: {best_id}")

    filename = "12_feature_importance.png"
    save_figure(fig, filename)
    generated.append(filename)

    # Figure 13: price segments.

    segment_data = segments[
        segments["Model_ID"] == best_id
    ].set_index("Segment").reindex(PRICE_LABELS)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        segment_data.index,
        segment_data["MAE_INR"],
    )

    ax.set_ylabel("MAE (INR)")
    ax.set_title(f"Price Segment Errors: {best_id}")
    ax.tick_params(axis="x", rotation=25)

    filename = "13_price_segment_errors.png"
    save_figure(fig, filename)
    generated.append(filename)

    # Figure 14: learning curves.

    fig, ax = plt.subplots(figsize=(11, 7))

    for model_id, group in learning.groupby(
        "Model_ID"
    ):

        ax.plot(
            group["Stage"],
            group["Mean_MAE_INR"],
            label=model_id,
        )

    ax.set_xlabel("Boosting Iteration")
    ax.set_ylabel("Mean CV MAE (INR)")
    ax.set_title("CatBoost Learning Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    filename = "14_learning_curves.png"
    save_figure(fig, filename)
    generated.append(filename)

    # Figure 15: combined leaderboard.

    top = combined.head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        top["Model_ID"],
        top["Mean_MAE_INR"],
    )

    ax.set_xlabel("Mean CV MAE (INR)")
    ax.set_title("Top 15 Project Configurations")

    filename = "15_combined_model_ranking.png"
    save_figure(fig, filename)
    generated.append(filename)

    return generated


# ============================================================
# 13. RESEARCH VALIDATION
# ============================================================

def validate_results(
    dataset,
    original,
    folds,
    oof,
    summary,
    segments,
    importances,
    learning,
    aggregated,
    diagnostics,
    paired,
    paired_folds,
    combined,
    integrity,
    previous_ranking,
):

    expected_models = 6
    expected_fits = expected_models * CV_FOLDS

    tests = []

    def check(name, passed):

        tests.append({
            "Test": name,
            "Passed": bool(passed),
        })

    check(
        "Training record count",
        len(dataset) == 5540,
    )

    check(
        "Source fingerprints verified",
        integrity["Passed"].all(),
    )

    check(
        "Expected model configurations",
        len(summary) == expected_models,
    )

    check(
        "Expected model fits",
        len(folds) == expected_fits,
    )

    check(
        "Expected trees trained",
        folds["Trees"].sum()
        == expected_fits * ITERATIONS,
    )

    check(
        "Expected OOF predictions",
        len(oof) == len(dataset) * expected_models,
    )

    check(
        "Unique model-row combinations",
        not oof.duplicated([
            "Model_ID",
            "Training_Row_Index",
        ]).any(),
    )

    check(
        "Complete OOF coverage",
        (
            oof.groupby("Model_ID").size()
            == len(dataset)
        ).all(),
    )

    check(
        "Finite predictions",
        np.isfinite(
            oof["Predicted_Price_INR"]
        ).all(),
    )

    check(
        "Positive log predictions",
        (
            oof.loc[
                oof["Target_Mode"] == "log",
                "Predicted_Price_INR",
            ] > 0
        ).all(),
    )

    check(
        "Residual consistency",
        np.allclose(
            oof["Residual_INR"],
            oof["Actual_Price_INR"]
            - oof["Predicted_Price_INR"],
        ),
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
        (
            segments.groupby("Model_ID")[
                "Records"
            ].sum() == len(dataset)
        ).all(),
    )

    check(
        "Finite feature importance",
        np.isfinite(
            importances["Importance"]
        ).all(),
    )

    check(
        "Normalized feature importance sums",
        np.allclose(
            importances.groupby([
                "Model_ID",
                "Fold",
            ])["Importance"].sum(),
            1,
        ),
    )

    check(
        "Learning curve record count",
        len(learning)
        == expected_fits * ITERATIONS,
    )

    check(
        "Unique learning curve records",
        not learning.duplicated([
            "Model_ID",
            "Fold",
            "Stage",
        ]).any(),
    )

    check(
        "Comparable learning stages",
        len(aggregated)
        == expected_models * ITERATIONS
        and (
            aggregated["Folds"] == CV_FOLDS
        ).all(),
    )

    check(
        "Stage diagnostics coverage",
        len(diagnostics) == expected_models,
    )

    stage_check = summary.merge(
        diagnostics,
        on="Model_ID",
        validate="one_to_one",
    )

    check(
        "Final stage MAE reproduction",
        np.allclose(
            stage_check["Mean_MAE_INR"],
            stage_check["Final_Stage_MAE_INR"],
        ),
    )

    for key in ["Ridge", "RF", "GB", "XGB", "LGB"]:

        check(
            f"Paired {key} comparisons",
            len(paired[key]) == expected_models,
        )

        check(
            f"Paired {key} fold comparisons",
            len(paired_folds[key]) == expected_fits,
        )

    check(
        "Complete project model ranking",
        len(combined)
        == len(previous_ranking) + expected_models,
    )

    check(
        "Unique project model ranking",
        combined["Model_ID"].is_unique,
    )

    check(
        "Dataset unchanged",
        dataset.equals(original),
    )

    result = pd.DataFrame(tests)

    save_csv(
        result,
        "catboost_validation.csv",
    )

    assert result["Passed"].all(), (
        "One or more research validation tests failed."
    )

    return result


# ============================================================
# 14. MAIN EXPERIMENT
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 75)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 6.5A: STANDARDIZED CATBOOST REGRESSION")
    print("=" * 75)

    print("CatBoost version:", catboost.__version__)

    integrity = verify_source_manifest()

    dataset = load_training_data()
    original = dataset.copy(deep=True)

    benchmarks, previous_ranking = load_benchmarks()

    print("Training records:", len(dataset))
    print("Source fingerprints:", len(integrity))

    fold_frames = []
    oof_frames = []
    importance_frames = []
    learning_frames = []
    warning_records = []

    for configuration in FEATURE_CONFIGURATIONS:

        for target_mode in TARGET_MODES:

            (
                folds,
                oof,
                importance,
                learning,
                model_warnings,
            ) = evaluate_configuration(
                dataset,
                configuration,
                target_mode,
            )

            fold_frames.append(folds)
            oof_frames.append(oof)
            importance_frames.append(importance)
            learning_frames.append(learning)

            warning_records.extend(model_warnings)

    folds = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    oof = pd.concat(
        oof_frames,
        ignore_index=True,
    )

    importances = pd.concat(
        importance_frames,
        ignore_index=True,
    )

    learning = pd.concat(
        learning_frames,
        ignore_index=True,
    )

    summary = summarize_models(
        folds,
        oof,
        benchmarks,
    )

    target_comparison = compare_target_modes(
        summary,
        folds,
    )

    segments = analyze_price_segments(oof)

    importance_summary = summarize_importance(
        importances
    )

    aggregated, diagnostics = (
        analyze_learning_curves(learning)
    )

    paired = {}
    paired_folds = {}

    for key, benchmark in benchmarks.items():

        reference = load_reference_predictions(
            key,
            benchmark,
        )

        paired[key], paired_folds[key] = (
            compare_with_reference(
                oof,
                reference,
                benchmark["Model_ID"],
            )
        )

        save_csv(
            paired[key],
            f"catboost_{key.lower()}_comparison.csv",
        )

        save_csv(
            paired_folds[key],
            f"catboost_{key.lower()}_fold_comparison.csv",
        )

    combined = create_combined_ranking(
        previous_ranking,
        summary,
    )

    validation = validate_results(
        dataset,
        original,
        folds,
        oof,
        summary,
        segments,
        importances,
        learning,
        aggregated,
        diagnostics,
        paired,
        paired_folds,
        combined,
        integrity,
        previous_ranking,
    )

    figures = create_figures(
        summary,
        folds,
        oof,
        segments,
        importance_summary,
        aggregated,
        combined,
    )

    reports = {
        "catboost_model_comparison.csv": summary,
        "catboost_fold_results.csv": folds,
        "catboost_oof_predictions.csv": oof,
        "catboost_target_comparison.csv":
            target_comparison,
        "catboost_price_segment_analysis.csv":
            segments,
        "catboost_fold_feature_importance.csv":
            importances,
        "catboost_feature_importance.csv":
            importance_summary,
        "catboost_learning_curves.csv":
            learning,
        "catboost_aggregated_learning_curves.csv":
            aggregated,
        "catboost_stage_diagnostics.csv":
            diagnostics,
        "combined_model_ranking.csv":
            combined,
        "catboost_training_warnings.csv":
            pd.DataFrame(
                warning_records,
                columns=[
                    "Model_ID",
                    "Fold",
                    "Warning_Category",
                    "Warning_Message",
                ],
            ),
    }

    for filename, dataframe in reports.items():
        save_csv(dataframe, filename)

    best = summary.iloc[0]

    best_stage = diagnostics[
        diagnostics["Model_ID"] == best["Model_ID"]
    ].iloc[0]

    settings = {
        "experiment": EXPERIMENT_ID,
        "algorithm": MODEL_NAME,
        "catboost_version": catboost.__version__,
        "feature_configurations":
            FEATURE_CONFIGURATIONS,
        "target_modes": TARGET_MODES,
        "cv_folds": CV_FOLDS,
        "model_parameters": MODEL_PARAMETERS,
        "native_categorical_processing": False,
        "dense_input": True,
        "early_stopping": False,
        "primary_metric": "MAE_INR",
        "final_model_selected": False,
        "reserved_test_dataset_accessed": False,
    }

    with open(
        REPORT_DIR / "catboost_settings.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            settings,
            file,
            indent=4,
        )

    summary_records = [
        ("Experiment", EXPERIMENT_ID),
        ("Algorithm", MODEL_NAME),
        ("CatBoost Version", catboost.__version__),
        ("Training Records", len(dataset)),
        ("Feature Configurations", 3),
        ("Target Modes", 2),
        ("Model Configurations", len(summary)),
        ("Cross Validation Folds", CV_FOLDS),
        ("Total Model Fits", len(folds)),
        ("Total Trees Trained", folds["Trees"].sum()),
        ("Total OOF Predictions", len(oof)),
        ("Learning Curve Records", len(learning)),
        ("Aggregated Learning Records", len(aggregated)),
        ("Source Fingerprints Verified", len(integrity)),
        ("Validation Tests Passed", len(validation)),
        ("Best CatBoost Model", best["Model_ID"]),
        ("Best Feature Configuration",
         best["Feature_Configuration"]),
        ("Best Target Mode", best["Target_Mode"]),
        ("Best Mean MAE INR", best["Mean_MAE_INR"]),
        ("Best Mean RMSE INR", best["Mean_RMSE_INR"]),
        ("Best Mean R2", best["Mean_R2"]),
        ("Best OOF MAPE Percentage",
         best["OOF_MAPE_Percentage"]),
        ("Best Premium MAE INR",
         best["Premium_MAE_INR"]),
        ("Best Mean Error INR", best["Mean_Error_INR"]),
        ("Best Within 20 Percent",
         best["Within_20_Percent"]),
        ("Best Severe Error Percentage",
         best["Severe_Error_Percentage"]),
        ("Best Negative Predictions",
         best["Negative_Predictions"]),
    ]

    for key in benchmarks:

        summary_records.append((
            f"MAE Improvement vs {key} Percentage",
            best[
                f"MAE_Improvement_vs_{key}_Percentage"
            ],
        ))

        summary_records.append((
            f"Beats {key} Benchmark",
            best[f"Beats_{key}_Benchmark"],
        ))

    summary_records.extend([
        ("Diagnostic Best Boosting Stage",
         best_stage["Diagnostic_Best_Stage"]),
        ("Diagnostic Minimum MAE INR",
         best_stage["Diagnostic_Minimum_MAE_INR"]),
        ("Final Comparable Boosting Stage", ITERATIONS),
        ("Complete Models Compared", len(combined)),
        ("Current Overall MAE Leader",
         combined.iloc[0]["Model_ID"]),
        ("Training Warnings", len(warning_records)),
        ("Research Figures Generated", len(figures)),
        ("Dense Input Applied", True),
        ("Native Categorical Processing", False),
        ("Early Stopping Applied", False),
        ("Dataset Modified", False),
        ("Reserved Test Dataset Accessed", False),
        ("Final Model Selected", False),
        ("Production Model Saved", False),
        ("Total Runtime Seconds",
         time.perf_counter() - start_time),
    ])

    experiment_summary = pd.DataFrame(
        summary_records,
        columns=["Metric", "Value"],
    )

    save_csv(
        experiment_summary,
        "catboost_experiment_summary.csv",
    )

    print("\n" + "=" * 75)
    print("CATBOOST MODEL COMPARISON")
    print("=" * 75)

    print(
        summary[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2",
        ]].to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")
    print(experiment_summary.to_string(index=False))

    print("\nReports saved to:", REPORT_DIR)
    print("Figures saved to:", FIGURE_DIR)

    print("\nPHASE 6.5A COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()