
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 7.1B:
Ridge Regression Hyperparameter Optimization

Experiment E05-Ridge
Nested Cross-Validation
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
import seaborn as sns

from sklearn.linear_model import Ridge

from sklearn.model_selection import (
    KFold,
    GridSearchCV,
)

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
)

from experiment_config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    CV_FOLDS,
    build_experiment_pipeline,
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENT_ID = "E05-Ridge"

MODEL_ID = "Ridge_F6_log_tuned"

REFERENCE_MODEL = "Ridge_F6_log"

FEATURE_CONFIGURATION = "F6"

TARGET_MODE = "log"

INNER_FOLDS = 3

ALPHA_VALUES = [
    0.1,
    1.0,
    5.0,
    10.0,
    20.0,
    50.0,
]

BASELINE_ALPHA = 10.0

N_JOBS = 1

DPI = 300

PREMIUM_THRESHOLD = 2000000

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "ridge"
)

FIGURE_DIR = REPORT_DIR / "figures"

CONSOLIDATED_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ensemble_research"
)

RF_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "random_forest"
)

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


def verify_previous_manifest():

    manifest = pd.read_csv(
        CONSOLIDATED_DIR
        / "ensemble_source_manifest.csv"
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
            "Relative_Path": row.Relative_Path,
            "Expected_SHA256": row.SHA256,
            "Current_SHA256": current_hash,
            "Passed": current_hash == row.SHA256,
        })

    result = pd.DataFrame(records)

    save_csv(
        result,
        "previous_source_integrity.csv",
    )

    assert result["Passed"].all(), (
        "Previous source integrity failed."
    )

    return result


def capture_source_fingerprints():

    paths = [
        PROJECT_ROOT
        / "data"
        / "processed"
        / "train_physics_validated_features.csv",

        PROJECT_ROOT
        / "reports"
        / "experiments"
        / "cv_fold_assignments.csv",

        CONSOLIDATED_DIR
        / "complete_model_ranking.csv",

        CONSOLIDATED_DIR
        / "complete_oof_predictions.csv",

        RF_DIR
        / "optimized_model_summary.csv",

        RF_DIR
        / "optimized_oof_predictions.csv",

        PROJECT_ROOT
        / "src"
        / "preprocessing_pipeline.py",

        PROJECT_ROOT
        / "src"
        / "experiment_config.py",

        PROJECT_ROOT
        / "src"
        / "baseline_training.py",

        Path(__file__).resolve(),
    ]

    records = []

    for path in paths:

        assert path.exists(), (
            f"Missing required source: {path}"
        )

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "SHA256": sha256_file(path),
        })

    return pd.DataFrame(records)


# Import required for source paths.

from pathlib import Path


# ============================================================
# 3. LOAD BENCHMARK RESULTS
# ============================================================

def load_benchmarks():

    ranking = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_model_ranking.csv"
    )

    reference = ranking[
        ranking["Model_ID"] == REFERENCE_MODEL
    ]

    assert len(reference) == 1

    reference = reference.iloc[0]

    all_predictions = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_oof_predictions.csv"
    )

    reference_predictions = all_predictions[
        all_predictions["Model_ID"]
        == REFERENCE_MODEL
    ].sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    rf_summary = pd.read_csv(
        RF_DIR / "optimized_model_summary.csv"
    ).iloc[0]

    rf_predictions = pd.read_csv(
        RF_DIR / "optimized_oof_predictions.csv"
    ).sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    for predictions, summary in [
        (reference_predictions, reference),
        (rf_predictions, rf_summary),
    ]:

        assert len(predictions) == 5540

        assert predictions[
            "Training_Row_Index"
        ].is_unique

        assert np.isclose(
            predictions["Absolute_Error_INR"].mean(),
            summary["Mean_MAE_INR"],
        )

    return (
        reference,
        reference_predictions,
        rf_summary,
        rf_predictions,
    )


# ============================================================
# 4. BUILD RIDGE PIPELINE
# ============================================================

def build_pipeline():

    estimator = Ridge(
        alpha=BASELINE_ALPHA,
        solver="lsqr",
    )

    model_definition = {
        "estimator": estimator,
        "scale": True,
        "category": "Regularized",
    }

    pipeline = build_experiment_pipeline(
        model_definition=model_definition,
        feature_configuration=FEATURE_CONFIGURATION,
        target_mode=TARGET_MODE,
    )

    assert (
        "model__regressor__alpha"
        in pipeline.get_params(deep=True)
    )

    return pipeline


# ============================================================
# 5. NESTED CROSS-VALIDATION
# ============================================================

def run_nested_optimization(
    X,
    y,
    outer_splits,
):

    fold_records = []

    prediction_records = []

    search_records = []

    best_parameter_records = []

    split_records = []

    coefficient_records = []

    warning_records = []

    for fold, (train_idx, val_idx) in enumerate(
        outer_splits,
        start=1,
    ):

        fold_start = time.perf_counter()

        print("\n" + "=" * 75)

        print(
            f"OUTER FOLD {fold}/{CV_FOLDS}"
        )

        print("=" * 75)

        X_train = X.iloc[train_idx]

        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]

        y_val = y.iloc[val_idx]

        assert not np.intersect1d(
            train_idx,
            val_idx,
        ).size

        inner_cv = KFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + fold,
        )

        inner_splits = list(
            inner_cv.split(X_train, y_train)
        )

        validation_counts = np.zeros(
            len(train_idx),
            dtype=int,
        )

        for inner_fold, (
            inner_train,
            inner_val,
        ) in enumerate(
            inner_splits,
            start=1,
        ):

            global_train = train_idx[inner_train]

            global_val = train_idx[inner_val]

            validation_counts[inner_val] += 1

            inner_overlap = len(
                np.intersect1d(
                    global_train,
                    global_val,
                )
            )

            outer_overlap = len(
                np.intersect1d(
                    np.concatenate([
                        global_train,
                        global_val,
                    ]),
                    val_idx,
                )
            )

            split_records.append({
                "Outer_Fold": fold,
                "Inner_Fold": inner_fold,
                "Inner_Training_Records":
                    len(inner_train),
                "Inner_Validation_Records":
                    len(inner_val),
                "Inner_Overlap": inner_overlap,
                "Outer_Validation_Overlap":
                    outer_overlap,
                "Passed": (
                    inner_overlap == 0
                    and outer_overlap == 0
                ),
            })

            assert inner_overlap == 0

            assert outer_overlap == 0

        assert np.all(validation_counts == 1)

        search = GridSearchCV(
            estimator=build_pipeline(),
            param_grid={
                "model__regressor__alpha":
                    ALPHA_VALUES
            },
            scoring={
                "MAE": "neg_mean_absolute_error",
                "RMSE":
                    "neg_root_mean_squared_error",
                "R2": "r2",
            },
            refit="MAE",
            cv=inner_splits,
            n_jobs=N_JOBS,
            return_train_score=True,
            error_score="raise",
            verbose=1,
        )

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            search.fit(X_train, y_train)

        for warning in captured:

            warning_records.append({
                "Outer_Fold": fold,
                "Warning_Category":
                    warning.category.__name__,
                "Warning_Message":
                    str(warning.message),
            })

        best_pipeline = search.best_estimator_

        best_alpha = float(
            search.best_params_[
                "model__regressor__alpha"
            ]
        )

        best_inner_mae = -search.best_score_

        train_predictions = best_pipeline.predict(
            X_train
        )

        val_predictions = best_pipeline.predict(
            X_val
        )

        assert np.isfinite(
            train_predictions
        ).all()

        assert np.isfinite(
            val_predictions
        ).all()

        assert (val_predictions > 0).all()

        train_metrics = calculate_metrics(
            y_train,
            train_predictions,
        )

        val_metrics = calculate_metrics(
            y_val,
            val_predictions,
        )

        preprocessor = (
            best_pipeline.named_steps[
                "preprocessor"
            ]
        )

        fitted_ridge = (
            best_pipeline.named_steps[
                "model"
            ].regressor_
        )

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        coefficients = np.asarray(
            fitted_ridge.coef_
        ).ravel()

        assert len(feature_names) == len(
            coefficients
        )

        assert np.isfinite(coefficients).all()

        coefficient_norm = float(
            np.linalg.norm(coefficients)
        )

        for feature, coefficient in zip(
            feature_names,
            coefficients,
        ):

            coefficient_records.append({
                "Outer_Fold": fold,
                "Alpha": best_alpha,
                "Encoded_Feature": feature,
                "Coefficient": coefficient,
                "Absolute_Coefficient":
                    abs(coefficient),
            })

        fold_runtime = (
            time.perf_counter() - fold_start
        )

        fold_records.append({
            "Experiment": EXPERIMENT_ID,
            "Model_ID": MODEL_ID,
            "Outer_Fold": fold,
            "Training_Records": len(train_idx),
            "Validation_Records": len(val_idx),
            "Encoded_Features":
                len(feature_names),
            "Selected_Alpha": best_alpha,
            "Inner_Best_MAE_INR":
                best_inner_mae,
            **val_metrics,
            "Training_MAE_INR":
                train_metrics["MAE_INR"],
            "Training_R2":
                train_metrics["R2"],
            "MAE_Generalization_Gap_INR":
                val_metrics["MAE_INR"]
                - train_metrics["MAE_INR"],
            "Coefficient_L2_Norm":
                coefficient_norm,
            "Intercept":
                float(fitted_ridge.intercept_),
            "Runtime_Seconds": fold_runtime,
            "Training_Warnings": len(captured),
        })

        best_parameter_records.append({
            "Outer_Fold": fold,
            "Selected_Alpha": best_alpha,
            "Best_Inner_MAE_INR":
                best_inner_mae,
            "Outer_MAE_INR":
                val_metrics["MAE_INR"],
            "Coefficient_L2_Norm":
                coefficient_norm,
        })

        for row_index, actual, predicted in zip(
            val_idx,
            y_val.to_numpy(dtype=float),
            val_predictions,
        ):

            residual = actual - predicted

            prediction_records.append({
                "Training_Row_Index":
                    int(row_index),
                "Model_ID": MODEL_ID,
                "Fold": fold,
                "Actual_Price_INR": actual,
                "Predicted_Price_INR": predicted,
                "Residual_INR": residual,
                "Absolute_Error_INR":
                    abs(residual),
                "Percentage_Error":
                    abs(residual) / actual * 100,
            })

        results = search.cv_results_

        for index, parameters in enumerate(
            results["params"]
        ):

            alpha = float(
                parameters[
                    "model__regressor__alpha"
                ]
            )

            record = {
                "Outer_Fold": fold,
                "Alpha": alpha,
                "Mean_Inner_MAE_INR":
                    -results["mean_test_MAE"][index],
                "SD_Inner_MAE_INR":
                    results["std_test_MAE"][index],
                "Mean_Inner_RMSE_INR":
                    -results["mean_test_RMSE"][index],
                "Mean_Inner_R2":
                    results["mean_test_R2"][index],
                "Mean_Inner_Training_MAE_INR":
                    -results["mean_train_MAE"][index],
                "Inner_Rank":
                    results["rank_test_MAE"][index],
                "Mean_Fit_Time_Seconds":
                    results["mean_fit_time"][index],
                "Selected":
                    index == search.best_index_,
                "Is_Original_Benchmark":
                    alpha == BASELINE_ALPHA,
            }

            for inner_fold in range(INNER_FOLDS):

                record[
                    f"Inner_Fold_{inner_fold + 1}_MAE"
                ] = -results[
                    f"split{inner_fold}_test_MAE"
                ][index]

            search_records.append(record)

        save_csv(
            pd.DataFrame(fold_records),
            "progress_outer_fold_results.csv",
        )

        save_csv(
            pd.DataFrame(prediction_records),
            "progress_oof_predictions.csv",
        )

        print(
            f"Selected alpha: {best_alpha}"
        )

        print(
            f"Best inner MAE: "
            f"INR {best_inner_mae:,.2f}"
        )

        print(
            f"Outer MAE: "
            f"INR {val_metrics['MAE_INR']:,.2f}"
        )

        print(
            f"Outer RMSE: "
            f"INR {val_metrics['RMSE_INR']:,.2f}"
        )

        print(
            f"Outer R2: "
            f"{val_metrics['R2']:.6f}"
        )

        print(
            f"Runtime: {fold_runtime:.2f} seconds"
        )

    return (
        pd.DataFrame(fold_records),

        pd.DataFrame(prediction_records)
        .sort_values("Training_Row_Index")
        .reset_index(drop=True),

        pd.DataFrame(search_records),

        pd.DataFrame(best_parameter_records),

        pd.DataFrame(split_records),

        pd.DataFrame(coefficient_records),

        pd.DataFrame(
            warning_records,
            columns=[
                "Outer_Fold",
                "Warning_Category",
                "Warning_Message",
            ],
        ),
    )


# ============================================================
# 6. PERFORMANCE SUMMARY
# ============================================================

def summarize_performance(
    folds,
    predictions,
):

    pooled = calculate_metrics(
        predictions["Actual_Price_INR"],
        predictions["Predicted_Price_INR"],
    )

    premium = predictions[
        predictions["Actual_Price_INR"]
        >= PREMIUM_THRESHOLD
    ]

    return {
        "Model_ID": MODEL_ID,

        "Mean_MAE_INR":
            folds["MAE_INR"].mean(),

        "SD_MAE_INR":
            folds["MAE_INR"].std(),

        "Mean_RMSE_INR":
            folds["RMSE_INR"].mean(),

        "SD_RMSE_INR":
            folds["RMSE_INR"].std(),

        "Mean_R2":
            folds["R2"].mean(),

        "SD_R2":
            folds["R2"].std(),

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
            predictions["Percentage_Error"]
            .le(10).mean() * 100,

        "Within_20_Percent":
            predictions["Percentage_Error"]
            .le(20).mean() * 100,

        "Within_30_Percent":
            predictions["Percentage_Error"]
            .le(30).mean() * 100,

        "Severe_Error_Percentage":
            predictions["Percentage_Error"]
            .gt(50).mean() * 100,

        "Premium_Records":
            len(premium),

        "Premium_MAE_INR":
            premium["Absolute_Error_INR"].mean(),

        "Premium_Mean_Error_INR":
            -premium["Residual_INR"].mean(),

        "Negative_Predictions":
            pooled["Negative_Predictions"],

        "Zero_Predictions":
            pooled["Zero_Predictions"],

        "Mean_Training_MAE_INR":
            folds["Training_MAE_INR"].mean(),

        "Mean_MAE_Gap_INR":
            folds[
                "MAE_Generalization_Gap_INR"
            ].mean(),

        "Mean_Coefficient_L2_Norm":
            folds[
                "Coefficient_L2_Norm"
            ].mean(),
    }


# ============================================================
# 7. PAIRED MODEL COMPARISONS
# ============================================================

def compare_predictions(
    predictions,
    reference_predictions,
    reference_name,
):

    paired = predictions.merge(
        reference_predictions[[
            "Training_Row_Index",
            "Fold",
            "Actual_Price_INR",
            "Predicted_Price_INR",
            "Absolute_Error_INR",
        ]],

        on="Training_Row_Index",

        suffixes=("_Tuned", "_Reference"),

        validate="one_to_one",
    )

    assert len(paired) == len(predictions)

    assert np.array_equal(
        paired["Fold_Tuned"],
        paired["Fold_Reference"],
    )

    assert np.array_equal(
        paired["Actual_Price_INR_Tuned"],
        paired["Actual_Price_INR_Reference"],
    )

    paired["Reference_Model"] = reference_name

    paired["AE_Reduction_INR"] = (
        paired["Absolute_Error_INR_Reference"]
        - paired["Absolute_Error_INR_Tuned"]
    )

    records = []

    for fold, group in paired.groupby(
        "Fold_Tuned"
    ):

        reference_mae = group[
            "Absolute_Error_INR_Reference"
        ].mean()

        tuned_mae = group[
            "Absolute_Error_INR_Tuned"
        ].mean()

        records.append({
            "Reference_Model": reference_name,
            "Fold": fold,
            "Reference_MAE_INR": reference_mae,
            "Tuned_MAE_INR": tuned_mae,
            "MAE_Reduction_INR":
                reference_mae - tuned_mae,
            "MAE_Improvement_Percentage":
                (
                    reference_mae - tuned_mae
                ) / reference_mae * 100,
            "Improved":
                tuned_mae < reference_mae,
        })

    return paired, pd.DataFrame(records)


def compare_metrics(
    tuned,
    reference,
    reference_name,
):

    objectives = {
        "Mean_MAE_INR": "Lower",
        "Mean_RMSE_INR": "Lower",
        "Mean_R2": "Higher",
        "OOF_MAPE_Percentage": "Lower",
        "Absolute_Mean_Bias_INR": "Lower",
        "Premium_MAE_INR": "Lower",
        "Within_20_Percent": "Higher",
        "Severe_Error_Percentage": "Lower",
        "Negative_Predictions": "Lower",
    }

    records = []

    for metric, direction in objectives.items():

        old = float(reference[metric])

        new = float(tuned[metric])

        improvement = (
            old - new
            if direction == "Lower"
            else new - old
        )

        status = (
            "Equal"
            if np.isclose(old, new)
            else "Improved"
            if improvement > 0
            else "Worse"
        )

        records.append({
            "Reference_Model": reference_name,
            "Metric": metric,
            "Reference_Value": old,
            "Tuned_Value": new,
            "Desired_Direction": direction,
            "Improvement": improvement,
            "Status": status,
        })

    return pd.DataFrame(records)


# ============================================================
# 8. ALPHA STABILITY ANALYSIS
# ============================================================

def analyze_alpha_stability(
    search_results,
    best_parameters,
):

    alpha_summary = (
        search_results.groupby("Alpha")
        .agg(
            Mean_Inner_MAE_INR=(
                "Mean_Inner_MAE_INR",
                "mean",
            ),
            SD_Inner_MAE_INR=(
                "Mean_Inner_MAE_INR",
                "std",
            ),
            Mean_Inner_RMSE_INR=(
                "Mean_Inner_RMSE_INR",
                "mean",
            ),
            Mean_Inner_R2=(
                "Mean_Inner_R2",
                "mean",
            ),
            Mean_Training_MAE_INR=(
                "Mean_Inner_Training_MAE_INR",
                "mean",
            ),
            Mean_Inner_Rank=(
                "Inner_Rank",
                "mean",
            ),
            Times_Selected=(
                "Selected",
                "sum",
            ),
        )
        .reset_index()
    )

    alpha_summary["Selection_Percentage"] = (
        alpha_summary["Times_Selected"]
        / CV_FOLDS * 100
    )

    alpha_summary["Mean_Inner_MAE_Gap_INR"] = (
        alpha_summary["Mean_Inner_MAE_INR"]
        - alpha_summary["Mean_Training_MAE_INR"]
    )

    alpha_summary = alpha_summary.sort_values(
        "Mean_Inner_MAE_INR"
    ).reset_index(drop=True)

    comparisons = []

    for fold, group in search_results.groupby(
        "Outer_Fold"
    ):

        original = group[
            group["Is_Original_Benchmark"]
        ].iloc[0]

        selected = group[
            group["Selected"]
        ].iloc[0]

        original_mae = original[
            "Mean_Inner_MAE_INR"
        ]

        selected_mae = selected[
            "Mean_Inner_MAE_INR"
        ]

        comparisons.append({
            "Outer_Fold": fold,
            "Original_Alpha": BASELINE_ALPHA,
            "Selected_Alpha": selected["Alpha"],
            "Original_Inner_MAE_INR":
                original_mae,
            "Selected_Inner_MAE_INR":
                selected_mae,
            "Inner_MAE_Reduction_INR":
                original_mae - selected_mae,
            "Inner_MAE_Improvement_Percentage":
                (
                    original_mae - selected_mae
                ) / original_mae * 100,
        })

    selection = (
        best_parameters["Selected_Alpha"]
        .value_counts()
        .rename_axis("Alpha")
        .reset_index(name="Outer_Folds_Selected")
    )

    selection["Selection_Percentage"] = (
        selection["Outer_Folds_Selected"]
        / CV_FOLDS * 100
    )

    return (
        alpha_summary,
        selection,
        pd.DataFrame(comparisons),
    )


# ============================================================
# 9. COEFFICIENT STABILITY ANALYSIS
# ============================================================

def summarize_coefficients(
    coefficients,
):

    records = []

    for feature, group in coefficients.groupby(
        "Encoded_Feature"
    ):

        values = group[
            "Coefficient"
        ].to_numpy(dtype=float)

        positive = int(
            np.sum(values > 1e-10)
        )

        negative = int(
            np.sum(values < -1e-10)
        )

        nonzero = positive + negative

        sign_consistency = (
            max(positive, negative)
            / nonzero * 100
            if nonzero > 0
            else np.nan
        )

        records.append({
            "Encoded_Feature": feature,

            "Folds_Present":
                group["Outer_Fold"].nunique(),

            "Mean_Coefficient":
                values.mean(),

            "SD_Coefficient":
                values.std(ddof=1)
                if len(values) > 1
                else np.nan,

            "Mean_Absolute_Coefficient":
                np.abs(values).mean(),

            "Minimum_Coefficient":
                values.min(),

            "Maximum_Coefficient":
                values.max(),

            "Positive_Folds": positive,

            "Negative_Folds": negative,

            "Zero_Folds":
                len(values) - nonzero,

            "Sign_Consistency_Percentage":
                sign_consistency,
        })

    summary = pd.DataFrame(records)

    return summary.sort_values(
        "Mean_Absolute_Coefficient",
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# 10. PRICE SEGMENT ANALYSIS
# ============================================================

def analyze_price_segments(
    prediction_frames,
):

    combined = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    combined["Price_Segment"] = pd.cut(
        combined["Actual_Price_INR"],
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False,
    )

    records = []

    for (model, segment), group in (
        combined.groupby(
            ["Model_ID", "Price_Segment"],
            observed=True,
        )
    ):

        metrics = calculate_metrics(
            group["Actual_Price_INR"],
            group["Predicted_Price_INR"],
        )

        records.append({
            "Model_ID": model,
            "Price_Segment": str(segment),
            "Records": len(group),
            "MAE_INR": metrics["MAE_INR"],
            "RMSE_INR": metrics["RMSE_INR"],
            "MAPE_Percentage":
                metrics["MAPE_Percentage"],
            "Mean_Error_INR":
                metrics["Mean_Error_INR"],
            "Within_20_Percent":
                group["Percentage_Error"]
                .le(20).mean() * 100,
            "Severe_Error_Percentage":
                group["Percentage_Error"]
                .gt(50).mean() * 100,
        })

    return pd.DataFrame(records)


# ============================================================
# 11. EXPLORATORY ENSEMBLE DIAGNOSTICS
# ============================================================

def analyze_ensemble_diversity(
    ridge_predictions,
    rf_predictions,
):

    paired = ridge_predictions.merge(
        rf_predictions[[
            "Training_Row_Index",
            "Fold",
            "Actual_Price_INR",
            "Predicted_Price_INR",
        ]],

        on="Training_Row_Index",

        suffixes=("_Ridge", "_RF"),

        validate="one_to_one",
    )

    assert len(paired) == len(ridge_predictions)

    assert np.array_equal(
        paired["Fold_Ridge"],
        paired["Fold_RF"],
    )

    assert np.array_equal(
        paired["Actual_Price_INR_Ridge"],
        paired["Actual_Price_INR_RF"],
    )

    actual = paired[
        "Actual_Price_INR_Ridge"
    ].to_numpy(dtype=float)

    ridge = paired[
        "Predicted_Price_INR_Ridge"
    ].to_numpy(dtype=float)

    rf = paired[
        "Predicted_Price_INR_RF"
    ].to_numpy(dtype=float)

    ridge_residual = actual - ridge

    rf_residual = actual - rf

    correlation = np.corrcoef(
        ridge_residual,
        rf_residual,
    )[0, 1]

    # Fixed equal-weight diagnostic.
    # No weight optimization is performed.

    blended = 0.5 * ridge + 0.5 * rf

    metrics = calculate_metrics(
        actual,
        blended,
    )

    ridge_mae = np.abs(
        actual - ridge
    ).mean()

    rf_mae = np.abs(
        actual - rf
    ).mean()

    best_individual = min(
        ridge_mae,
        rf_mae,
    )

    premium_mask = (
        actual >= PREMIUM_THRESHOLD
    )

    result = pd.DataFrame([{
        "Ridge_Model": MODEL_ID,

        "Random_Forest_Model":
            "Random_Forest_F6_log_tuned",

        "Ridge_Weight": 0.5,

        "Random_Forest_Weight": 0.5,

        "Residual_Correlation":
            correlation,

        "Ridge_MAE_INR":
            ridge_mae,

        "Random_Forest_MAE_INR":
            rf_mae,

        "Blend_MAE_INR":
            metrics["MAE_INR"],

        "Blend_RMSE_INR":
            metrics["RMSE_INR"],

        "Blend_R2":
            metrics["R2"],

        "Blend_MAPE_Percentage":
            metrics["MAPE_Percentage"],

        "Blend_Mean_Error_INR":
            metrics["Mean_Error_INR"],

        "Blend_Premium_MAE_INR":
            np.abs(
                actual[premium_mask]
                - blended[premium_mask]
            ).mean(),

        "MAE_Improvement_vs_Best_Individual":
            (
                best_individual
                - metrics["MAE_INR"]
            ) / best_individual * 100,

        "Exploratory_Only": True,

        "Weights_Optimized": False,

        "Final_Ensemble_Selected": False,
    }])

    return result


# ============================================================
# 12. RESEARCH VISUALIZATIONS
# ============================================================

def create_figures(
    folds,
    predictions,
    reference_predictions,
    rf_predictions,
    search_results,
    alpha_summary,
    selection,
    coefficient_summary,
    raw_coefficients,
    paired_folds,
    segments,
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

    # Figure 1: alpha versus inner MAE.

    ordered = alpha_summary.sort_values("Alpha")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(
        ordered["Alpha"],
        ordered["Mean_Inner_MAE_INR"],
        yerr=ordered["SD_Inner_MAE_INR"],
        marker="o",
        capsize=4,
    )

    ax.set_xscale("log")

    ax.axvline(
        BASELINE_ALPHA,
        linestyle="--",
        label="Original alpha",
    )

    ax.set_xlabel("Alpha (log scale)")

    ax.set_ylabel("Mean Inner MAE (INR)")

    ax.set_title(
        "Ridge Regularization Strength Analysis"
    )

    ax.legend()

    save(fig, "01_alpha_vs_mae.png")

    # Figure 2: alpha versus train/validation MAE.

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

    save(fig, "02_alpha_generalization.png")

    # Figure 3: inner search heatmap.

    matrix = search_results.pivot(
        index="Alpha",
        columns="Outer_Fold",
        values="Mean_Inner_MAE_INR",
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        matrix / 1000,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        ax=ax,
    )

    ax.set_title(
        "Inner MAE by Alpha and Outer Fold (Thousands)"
    )

    save(fig, "03_alpha_search_heatmap.png")

    # Figure 4: alpha selection frequency.

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.barplot(
        data=selection,
        x="Alpha",
        y="Outer_Folds_Selected",
        ax=ax,
    )

    ax.set_ylim(0, CV_FOLDS + 0.5)

    ax.set_title(
        "Selected Alpha Frequency"
    )

    save(fig, "04_alpha_selection_frequency.png")

    # Figure 5: original versus optimized Ridge.

    original_comparison = paired_folds[
        paired_folds["Reference_Model"]
        == REFERENCE_MODEL
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    original_comparison.set_index("Fold")[[
        "Reference_MAE_INR",
        "Tuned_MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_ylabel("MAE (INR)")

    ax.set_title(
        "Original versus Optimized Ridge"
    )

    save(fig, "05_outer_fold_comparison.png")

    # Figure 6: actual versus predicted.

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
        "Optimized Ridge Actual versus Predicted"
    )

    save(fig, "06_actual_vs_predicted.png")

    # Figure 7: residual distribution.

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(
        predictions["Residual_INR"],
        bins=70,
        ax=ax,
    )

    ax.axvline(0, linestyle="--")

    ax.set_title(
        "Optimized Ridge Residual Distribution"
    )

    save(fig, "07_residual_distribution.png")

    # Figure 8: residual versus prediction.

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        predictions["Predicted_Price_INR"],
        predictions["Residual_INR"],
        alpha=0.3,
        s=12,
    )

    ax.axhline(0, linestyle="--")

    ax.set_xlabel("Predicted Price (INR)")

    ax.set_ylabel("Residual (INR)")

    ax.set_title(
        "Ridge Residual versus Predicted Price"
    )

    save(fig, "08_residual_vs_predicted.png")

    # Use features present in all five folds
    # for the main coefficient visualizations.

    stable_features = coefficient_summary[
        coefficient_summary["Folds_Present"]
        == CV_FOLDS
    ].head(20)

    # Figure 9: signed coefficients.

    fig, ax = plt.subplots(figsize=(12, 9))

    stable_features.sort_values(
        "Mean_Coefficient"
    ).plot.barh(
        x="Encoded_Feature",
        y="Mean_Coefficient",
        xerr="SD_Coefficient",
        legend=False,
        ax=ax,
    )

    ax.axvline(0, linestyle="--")

    ax.set_xlabel("Mean Log-Price Coefficient")

    ax.set_title(
        "Ridge Coefficients and Fold Variability"
    )

    save(fig, "09_signed_coefficients.png")

    # Figure 10: coefficient stability heatmap.

    selected_features = stable_features[
        "Encoded_Feature"
    ].tolist()

    coefficient_matrix = raw_coefficients[
        raw_coefficients["Encoded_Feature"]
        .isin(selected_features)
    ].pivot(
        index="Encoded_Feature",
        columns="Outer_Fold",
        values="Coefficient",
    ).reindex(selected_features)

    fig, ax = plt.subplots(figsize=(10, 10))

    sns.heatmap(
        coefficient_matrix,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".3f",
        ax=ax,
    )

    ax.set_title(
        "Coefficient Stability across Outer Folds"
    )

    save(fig, "10_coefficient_stability.png")

    # Figure 11: price segment comparison.

    fig, ax = plt.subplots(figsize=(13, 7))

    sns.barplot(
        data=segments,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID",
        order=PRICE_LABELS,
        ax=ax,
    )

    ax.tick_params(axis="x", rotation=20)

    ax.set_title(
        "Ridge and Random Forest Price Segment MAE"
    )

    save(fig, "11_price_segment_comparison.png")

    # Figure 12: generalization gap.

    fig, ax = plt.subplots(figsize=(10, 6))

    folds.set_index("Outer_Fold")[[
        "Training_MAE_INR",
        "MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_title(
        "Ridge Training versus Validation MAE"
    )

    save(fig, "12_generalization_gap.png")

    # Figure 13: prediction reliability.

    thresholds = np.arange(0, 101, 5)

    fig, ax = plt.subplots(figsize=(10, 6))

    for data, label in [
        (
            reference_predictions,
            "Original Ridge",
        ),
        (
            predictions,
            "Optimized Ridge",
        ),
        (
            rf_predictions,
            "Optimized Random Forest",
        ),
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

    ax.set_ylabel("Vehicles Within Threshold (%)")

    ax.set_title(
        "Prediction Reliability Comparison"
    )

    ax.legend()

    save(fig, "13_prediction_reliability.png")

    # Figure 14: model residual diversity.

    aligned = predictions.merge(
        rf_predictions[[
            "Training_Row_Index",
            "Residual_INR",
        ]],

        on="Training_Row_Index",

        suffixes=("_Ridge", "_RF"),

        validate="one_to_one",
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.scatter(
        aligned["Residual_INR_Ridge"],
        aligned["Residual_INR_RF"],
        alpha=0.3,
        s=12,
    )

    ax.axhline(0, linestyle="--")

    ax.axvline(0, linestyle="--")

    ax.set_xlabel("Optimized Ridge Residual")

    ax.set_ylabel("Optimized RF Residual")

    ax.set_title(
        "Exploratory Model Error Diversity"
    )

    save(fig, "14_model_residual_diversity.png")

    return generated


# ============================================================
# 13. FINAL VALIDATION
# ============================================================

def validate_results(
    dataset,
    original,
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
    paired_ridge,
    paired_rf,
    paired_folds,
    segments,
    tuned,
    integrity,
    fingerprints_before,
    fingerprints_after,
    inner_comparisons,
    ensemble,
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
        "Previous source integrity",
        integrity["Passed"].all(),
    )

    check(
        "Current source integrity",
        fingerprints_before.equals(
            fingerprints_after
        ),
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
        "Expected search result count",
        len(search_results)
        == CV_FOLDS * len(ALPHA_VALUES),
    )

    check(
        "Expected alpha candidates",
        set(alpha_summary["Alpha"])
        == set(ALPHA_VALUES),
    )

    check(
        "Identical alpha coverage",
        all(
            set(group["Alpha"])
            == set(ALPHA_VALUES)

            for _, group in
            search_results.groupby("Outer_Fold")
        ),
    )

    check(
        "One selected alpha per fold",
        search_results.groupby("Outer_Fold")[
            "Selected"
        ].sum().eq(1).all(),
    )

    check(
        "Original alpha included in every fold",
        search_results.groupby("Outer_Fold")[
            "Is_Original_Benchmark"
        ].sum().eq(1).all(),
    )

    check(
        "Selected alpha values valid",
        best_parameters["Selected_Alpha"]
        .isin(ALPHA_VALUES).all(),
    )

    check(
        "Complete best parameter records",
        len(best_parameters) == CV_FOLDS,
    )

    check(
        "Complete OOF predictions",
        len(predictions) == len(dataset),
    )

    check(
        "Unique OOF row positions",
        predictions[
            "Training_Row_Index"
        ].is_unique,
    )

    check(
        "Complete original row alignment",
        np.array_equal(
            predictions["Training_Row_Index"],
            np.arange(len(dataset)),
        ),
    )

    check(
        "Actual prices match dataset",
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
        "Finite OOF predictions",
        np.isfinite(
            predictions["Predicted_Price_INR"]
        ).all(),
    )

    check(
        "Positive logarithmic predictions",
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
        "Mean and pooled MAE agreement",
        np.isclose(
            tuned["Mean_MAE_INR"],
            tuned["OOF_MAE_INR"],
        ),
    )

    check(
        "Original Ridge paired alignment",
        len(paired_ridge) == len(dataset),
    )

    check(
        "Optimized RF paired alignment",
        len(paired_rf) == len(dataset),
    )

    check(
        "Paired fold comparison coverage",
        len(paired_folds) == CV_FOLDS * 2,
    )

    check(
        "Price segment coverage",
        segments["Model_ID"].nunique() == 3
        and segments.groupby("Model_ID")[
            "Records"
        ].sum().eq(len(dataset)).all(),
    )

    check(
        "Finite fitted coefficients",
        np.isfinite(
            coefficients["Coefficient"]
        ).all(),
    )

    check(
        "Coefficient feature count alignment",
        np.array_equal(
            coefficients.groupby("Outer_Fold")
            .size().sort_index().to_numpy(),

            folds.sort_values("Outer_Fold")[
                "Encoded_Features"
            ].to_numpy(),
        ),
    )

    check(
        "Unique coefficient fold-feature pairs",
        not coefficients.duplicated(
            ["Outer_Fold", "Encoded_Feature"]
        ).any(),
    )

    check(
        "Coefficient stability coverage valid",
        coefficient_summary["Folds_Present"]
        .between(1, CV_FOLDS).all(),
    )

    check(
        "Inner selected MAE not worse than original",
        inner_comparisons[
            "Inner_MAE_Reduction_INR"
        ].ge(-1e-5).all(),
    )

    check(
        "Alpha selection frequency complete",
        alpha_summary["Times_Selected"].sum()
        == CV_FOLDS,
    )

    check(
        "Ensemble diagnostic finite",
        np.isfinite(
            ensemble["Blend_MAE_INR"]
        ).all(),
    )

    check(
        "Ensemble weights fixed and valid",
        np.allclose(
            ensemble["Ridge_Weight"]
            + ensemble["Random_Forest_Weight"],
            1.0,
        )
        and not ensemble[
            "Weights_Optimized"
        ].any(),
    )

    check(
        "Training dataset unchanged",
        dataset.equals(original),
    )

    result = pd.DataFrame(checks)

    save_csv(
        result,
        "optimization_validation.csv",
    )

    assert result["Passed"].all(), (
        "Optimization validation failed. "
        "Inspect optimization_validation.csv."
    )

    return result


# ============================================================
# 14. RESEARCH REPORT
# ============================================================

def generate_research_report(
    tuned,
    reference,
    rf_summary,
    best_parameters,
    alpha_summary,
    paired_folds,
    ensemble,
    validation,
):

    improvement = (
        reference["Mean_MAE_INR"]
        - tuned["Mean_MAE_INR"]
    ) / reference["Mean_MAE_INR"] * 100

    ridge_folds = paired_folds[
        paired_folds["Reference_Model"]
        == REFERENCE_MODEL
    ]

    lines = [
        "# Ridge Hyperparameter Optimization",
        "",
        "## Intelligent Used Car Price Prediction",
        "",
        "Phase 7.1B - Experiment E05-Ridge",
        "",
        "## Methodology",
        "",
        "- Feature configuration: F6",
        "- Target transformation: natural logarithm",
        "- Outer folds: 5",
        "- Inner folds: 3",
        "- Alpha values: 0.1, 1, 5, 10, 20, 50",
        "- Solver: lsqr",
        "- Primary selection metric: MAE in INR",
        "- Total model fits: 95",
        "- Independent test evaluation: Not performed",
        "",
        "## Results",
        "",
        f"- Original Ridge MAE: INR "
        f"{reference['Mean_MAE_INR']:,.2f}",
        f"- Optimized Ridge MAE: INR "
        f"{tuned['Mean_MAE_INR']:,.2f}",
        f"- MAE improvement: {improvement:.2f}%",
        f"- Optimized RMSE: INR "
        f"{tuned['Mean_RMSE_INR']:,.2f}",
        f"- Optimized R2: {tuned['Mean_R2']:.6f}",
        f"- Optimized Random Forest MAE: INR "
        f"{rf_summary['Mean_MAE_INR']:,.2f}",
        f"- Outer folds improved: "
        f"{ridge_folds['Improved'].sum()}/5",
        "",
        "## Regularization Analysis",
        "",
        f"- Lowest aggregated inner MAE alpha: "
        f"{alpha_summary.iloc[0]['Alpha']}",
        "",
    ]

    for row in best_parameters.itertuples(
        index=False
    ):

        lines.extend([
            f"### Outer Fold {row.Outer_Fold}",
            "",
            f"- Selected alpha: {row.Selected_Alpha}",
            f"- Inner MAE: INR "
            f"{row.Best_Inner_MAE_INR:,.2f}",
            f"- Outer MAE: INR "
            f"{row.Outer_MAE_INR:,.2f}",
            "",
        ])

    blend = ensemble.iloc[0]

    lines.extend([
        "## Exploratory Ensemble Analysis",
        "",
        f"- Residual correlation: "
        f"{blend['Residual_Correlation']:.6f}",
        f"- Equal-weight blend MAE: INR "
        f"{blend['Blend_MAE_INR']:,.2f}",
        "- Weights were not optimized.",
        "- This is a diagnostic comparison, "
        "not a selected production ensemble.",
        "",
        "## Validation",
        "",
        f"- Tests passed: "
        f"{validation['Passed'].sum()}"
        f"/{len(validation)}",
        "",
        "## Research Limitations",
        "",
        "- Only six alpha values were evaluated.",
        "- Earlier model shortlisting used the "
        "same outer folds.",
        "- Coefficients are fitted in log-price space.",
        "- Numerical and categorical features "
        "have different scaling conventions.",
        "- Coefficient magnitudes are not directly "
        "comparable global feature importances.",
        "- Rare-category group composition can "
        "vary between folds.",
        "- Coefficient associations are not causal.",
        "- Final alpha selection requires a "
        "separate full-training search.",
        "- No final model or ensemble was selected.",
    ])

    (
        REPORT_DIR
        / "RIDGE_OPTIMIZATION_REPORT.md"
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
        "PHASE 7.1B: RIDGE OPTIMIZATION"
    )

    print("=" * 75)

    integrity = verify_previous_manifest()

    fingerprints_before = (
        capture_source_fingerprints()
    )

    save_csv(
        fingerprints_before,
        "optimization_source_manifest.csv",
    )

    (
        reference,
        reference_predictions,
        rf_summary,
        rf_predictions,
    ) = load_benchmarks()

    dataset = load_training_data()

    original = dataset.copy(deep=True)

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
        f"Feature columns: {X.shape[1]}"
    )

    print(
        f"Alpha candidates: {ALPHA_VALUES}"
    )

    print(
        f"Original Ridge MAE: "
        f"INR {reference['Mean_MAE_INR']:,.2f}"
    )

    print(
        f"Optimized Random Forest MAE: "
        f"INR {rf_summary['Mean_MAE_INR']:,.2f}"
    )

    (
        folds,
        predictions,
        search_results,
        best_parameters,
        split_audit,
        coefficients,
        training_warnings,
    ) = run_nested_optimization(
        X,
        y,
        outer_splits,
    )

    tuned = summarize_performance(
        folds,
        predictions,
    )

    paired_ridge, ridge_folds = (
        compare_predictions(
            predictions,
            reference_predictions,
            REFERENCE_MODEL,
        )
    )

    paired_rf, rf_folds = (
        compare_predictions(
            predictions,
            rf_predictions,
            "Random_Forest_F6_log_tuned",
        )
    )

    paired_folds = pd.concat([
        ridge_folds,
        rf_folds,
    ], ignore_index=True)

    ridge_comparison = compare_metrics(
        tuned,
        reference,
        REFERENCE_MODEL,
    )

    rf_comparison = compare_metrics(
        tuned,
        rf_summary,
        "Random_Forest_F6_log_tuned",
    )

    (
        alpha_summary,
        selection,
        inner_comparisons,
    ) = analyze_alpha_stability(
        search_results,
        best_parameters,
    )

    coefficient_summary = (
        summarize_coefficients(coefficients)
    )

    segments = analyze_price_segments([
        predictions,
        reference_predictions,
        rf_predictions,
    ])

    ensemble = analyze_ensemble_diversity(
        predictions,
        rf_predictions,
    )

    fingerprints_after = (
        capture_source_fingerprints()
    )

    validation = validate_results(
        dataset,
        original,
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
        paired_ridge,
        paired_rf,
        paired_folds,
        segments,
        tuned,
        integrity,
        fingerprints_before,
        fingerprints_after,
        inner_comparisons,
        ensemble,
    )

    improvement = (
        reference["Mean_MAE_INR"]
        - tuned["Mean_MAE_INR"]
    ) / reference["Mean_MAE_INR"] * 100

    rf_improvement = (
        rf_summary["Mean_MAE_INR"]
        - tuned["Mean_MAE_INR"]
    ) / rf_summary["Mean_MAE_INR"] * 100

    tuned["MAE_Improvement_Percentage"] = (
        improvement
    )

    tuned["Beats_Original_Benchmark"] = (
        improvement > 0
    )

    tuned["MAE_Improvement_vs_RF_Percentage"] = (
        rf_improvement
    )

    reports = {
        "optimized_fold_results.csv":
            folds,

        "optimized_oof_predictions.csv":
            predictions,

        "hyperparameter_search_results.csv":
            search_results,

        "best_parameters_by_fold.csv":
            best_parameters,

        "nested_split_validation.csv":
            split_audit,

        "training_warnings.csv":
            training_warnings,

        "optimized_model_summary.csv":
            pd.DataFrame([tuned]),

        "benchmark_metric_comparison.csv":
            ridge_comparison,

        "random_forest_metric_comparison.csv":
            rf_comparison,

        "paired_prediction_comparison.csv":
            paired_ridge,

        "paired_random_forest_predictions.csv":
            paired_rf,

        "paired_fold_comparison.csv":
            paired_folds,

        "alpha_performance_summary.csv":
            alpha_summary,

        "alpha_selection_stability.csv":
            selection,

        "inner_benchmark_comparison.csv":
            inner_comparisons,

        "fold_coefficients.csv":
            coefficients,

        "coefficient_stability.csv":
            coefficient_summary,

        "price_segment_comparison.csv":
            segments,

        "exploratory_ensemble_analysis.csv":
            ensemble,
    }

    for filename, dataframe in reports.items():

        save_csv(dataframe, filename)

    figures = create_figures(
        folds,
        predictions,
        reference_predictions,
        rf_predictions,
        search_results,
        alpha_summary,
        selection,
        coefficient_summary,
        coefficients,
        paired_folds,
        segments,
    )

    generate_research_report(
        tuned,
        reference,
        rf_summary,
        best_parameters,
        alpha_summary,
        paired_folds,
        ensemble,
        validation,
    )

    settings = {
        "experiment": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "reference_model": REFERENCE_MODEL,
        "feature_configuration":
            FEATURE_CONFIGURATION,
        "target_mode": TARGET_MODE,
        "alpha_values": ALPHA_VALUES,
        "baseline_alpha": BASELINE_ALPHA,
        "solver": "lsqr",
        "outer_folds": CV_FOLDS,
        "inner_folds": INNER_FOLDS,
        "random_state": RANDOM_STATE,
        "primary_metric": "MAE_INR",
        "final_model_selected": False,
        "final_ensemble_selected": False,
        "reserved_test_dataset_accessed": False,
        "production_model_saved": False,
    }

    with open(
        REPORT_DIR / "optimization_settings.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            settings,
            file,
            indent=4,
        )

    runtime = time.perf_counter() - start

    summary_records = [
        ("Experiment", EXPERIMENT_ID),
        ("Model", MODEL_ID),
        ("Training Records", len(dataset)),
        ("Feature Configuration",
         FEATURE_CONFIGURATION),
        ("Target Mode", TARGET_MODE),
        ("Search Candidates", len(ALPHA_VALUES)),
        ("Outer CV Folds", CV_FOLDS),
        ("Inner CV Folds", INNER_FOLDS),
        ("Inner Model Fits",
         CV_FOLDS * INNER_FOLDS * len(ALPHA_VALUES)),
        ("Outer Model Refits", CV_FOLDS),
        ("Total Model Fits",
         CV_FOLDS * (
             INNER_FOLDS * len(ALPHA_VALUES) + 1
         )),
        ("Search Result Records",
         len(search_results)),
        ("OOF Predictions", len(predictions)),
        ("Previous Source Fingerprints Verified",
         len(integrity)),
        ("Current Source Fingerprints Verified",
         len(fingerprints_before)),
        ("Original Alpha", BASELINE_ALPHA),
        ("Best Aggregated Inner Alpha",
         alpha_summary.iloc[0]["Alpha"]),
        ("Original Mean MAE INR",
         reference["Mean_MAE_INR"]),
        ("Optimized Mean MAE INR",
         tuned["Mean_MAE_INR"]),
        ("Optimized Mean RMSE INR",
         tuned["Mean_RMSE_INR"]),
        ("Optimized Mean R2",
         tuned["Mean_R2"]),
        ("Optimized OOF MAPE Percentage",
         tuned["OOF_MAPE_Percentage"]),
        ("Optimized Premium MAE INR",
         tuned["Premium_MAE_INR"]),
        ("Optimized Mean Error INR",
         tuned["Mean_Error_INR"]),
        ("Optimized Within 20 Percent",
         tuned["Within_20_Percent"]),
        ("Optimized Severe Error Percentage",
         tuned["Severe_Error_Percentage"]),
        ("Optimized Negative Predictions",
         tuned["Negative_Predictions"]),
        ("Optimized Mean Training MAE INR",
         tuned["Mean_Training_MAE_INR"]),
        ("Optimized Mean Generalization Gap INR",
         tuned["Mean_MAE_Gap_INR"]),
        ("MAE Improvement Percentage",
         improvement),
        ("Beats Original Benchmark",
         improvement > 0),
        ("Outer Folds Improved",
         int(ridge_folds["Improved"].sum())),
        ("Vehicles Improved Percentage",
         paired_ridge["AE_Reduction_INR"]
         .gt(1e-5).mean() * 100),
        ("Optimized RF MAE INR",
         rf_summary["Mean_MAE_INR"]),
        ("MAE Improvement vs RF Percentage",
         rf_improvement),
        ("Beats Optimized Random Forest",
         rf_improvement > 0),
        ("Benchmark Metrics Improved",
         int(ridge_comparison["Status"]
             .eq("Improved").sum())),
        ("Benchmark Metrics Equal",
         int(ridge_comparison["Status"]
             .eq("Equal").sum())),
        ("Benchmark Metrics Worse",
         int(ridge_comparison["Status"]
             .eq("Worse").sum())),
        ("Coefficient Records",
         len(coefficients)),
        ("Unique Encoded Features",
         len(coefficient_summary)),
        ("Residual Correlation with RF",
         ensemble.iloc[0]["Residual_Correlation"]),
        ("Exploratory Blend MAE INR",
         ensemble.iloc[0]["Blend_MAE_INR"]),
        ("Exploratory Blend Improvement Percentage",
         ensemble.iloc[0][
             "MAE_Improvement_vs_Best_Individual"
         ]),
        ("Validation Tests Passed",
         int(validation["Passed"].sum())),
        ("Training Warnings",
         len(training_warnings)),
        ("Research Figures Generated",
         len(figures)),
        ("Dataset Modified", False),
        ("Reserved Test Dataset Accessed", False),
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
        "optimization_experiment_summary.csv",
    )

    print("\nALPHA PERFORMANCE SUMMARY")

    print(
        alpha_summary.to_string(index=False)
    )

    print("\nSELECTED PARAMETERS")

    print(
        best_parameters.to_string(index=False)
    )

    print("\nORIGINAL RIDGE COMPARISON")

    print(
        ridge_comparison.to_string(index=False)
    )

    print("\nEXPLORATORY ENSEMBLE ANALYSIS")

    print(
        ensemble.to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")

    print(
        summary.to_string(index=False)
    )

    print("\nReports saved to:", REPORT_DIR)

    print("\nFigures saved to:", FIGURE_DIR)

    print(
        "\nPHASE 7.1B COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
