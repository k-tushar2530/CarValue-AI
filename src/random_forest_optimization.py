
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 7.1A:
Random Forest Hyperparameter Optimization

Experiment E05-RF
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

from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    ParameterGrid,
    ParameterSampler,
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

EXPERIMENT_ID = "E05-RF"

MODEL_ID = "Random_Forest_F6_log_tuned"

REFERENCE_MODEL = "Random_Forest_F6_log"

FEATURE_CONFIGURATION = "F6"

TARGET_MODE = "log"

INNER_FOLDS = 3

SEARCH_ITERATIONS = 25

N_JOBS = 1

PREMIUM_THRESHOLD = 2000000

DPI = 300

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "random_forest"
)

FIGURE_DIR = REPORT_DIR / "figures"

CONSOLIDATED_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ensemble_research"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PARAMETER_SPACE = {
    "n_estimators": [200, 400, 600],
    "max_depth": [None, 12, 20, 30],
    "min_samples_leaf": [1, 2, 4, 6],
    "min_samples_split": [2, 5, 10],
    "max_features": [0.5, 0.75, 1.0],
}

BASELINE_PARAMETERS = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_leaf": 2,
    "min_samples_split": 2,
    "max_features": 1.0,
}

PARAMETER_PREFIX = "model__regressor__"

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
# 2. REPRODUCIBILITY AND SOURCE INTEGRITY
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
        "Previous experiment source integrity failed."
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

        CONSOLIDATED_DIR
        / "ensemble_benchmark_settings.json",

        PROJECT_ROOT
        / "src"
        / "preprocessing_pipeline.py",

        PROJECT_ROOT
        / "src"
        / "experiment_config.py",

        PROJECT_ROOT
        / "src"
        / "baseline_training.py",

        PROJECT_ROOT
        / "src"
        / "random_forest_optimization.py",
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


# ============================================================
# 3. LOAD EXISTING BENCHMARK
# ============================================================

def load_reference_results():

    ranking = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_model_ranking.csv"
    )

    reference = ranking[
        ranking["Model_ID"] == REFERENCE_MODEL
    ]

    assert len(reference) == 1

    reference = reference.iloc[0]

    predictions = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_oof_predictions.csv"
    )

    predictions = predictions[
        predictions["Model_ID"] == REFERENCE_MODEL
    ].sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    assert len(predictions) == 5540

    assert predictions[
        "Training_Row_Index"
    ].is_unique

    assert np.isclose(
        predictions["Absolute_Error_INR"].mean(),
        reference["Mean_MAE_INR"],
    )

    return reference, predictions


# ============================================================
# 4. REPRODUCIBLE HYPERPARAMETER SAMPLING
# ============================================================

def generate_search_candidates():

    total_combinations = len(
        ParameterGrid(PARAMETER_SPACE)
    )

    sampled = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=SEARCH_ITERATIONS,
            random_state=RANDOM_STATE,
        )
    )

    # Always include the original benchmark.

    candidates = [BASELINE_PARAMETERS.copy()]

    for parameters in sampled:

        if parameters not in candidates:

            candidates.append(parameters)

        if len(candidates) == SEARCH_ITERATIONS:

            break

    assert len(candidates) == SEARCH_ITERATIONS

    candidate_records = []

    search_grid = []

    for index, parameters in enumerate(
        candidates,
        start=1,
    ):

        candidate_records.append({
            "Candidate_ID": index,
            **parameters,
            "Is_Original_Benchmark":
                parameters == BASELINE_PARAMETERS,
        })

        search_grid.append({
            PARAMETER_PREFIX + key: [value]

            for key, value in parameters.items()
        })

    candidate_df = pd.DataFrame(
        candidate_records
    )

    save_csv(
        candidate_df,
        "sampled_hyperparameter_candidates.csv",
    )

    return (
        search_grid,
        candidate_df,
        total_combinations,
    )


# ============================================================
# 5. BUILD LEAKAGE-SAFE MODEL PIPELINE
# ============================================================

def build_pipeline():

    estimator = RandomForestRegressor(
        **BASELINE_PARAMETERS,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    model_definition = {
        "estimator": estimator,
        "scale": False,
        "category": "Bagging",
    }

    pipeline = build_experiment_pipeline(
        model_definition=model_definition,
        feature_configuration=FEATURE_CONFIGURATION,
        target_mode=TARGET_MODE,
    )

    available_parameters = pipeline.get_params(
        deep=True
    )

    for parameter in PARAMETER_SPACE:

        assert (
            PARAMETER_PREFIX + parameter
        ) in available_parameters, (
            f"Invalid pipeline parameter: {parameter}"
        )

    return pipeline


# ============================================================
# 6. NESTED CROSS-VALIDATION
# ============================================================

def run_nested_optimization(
    X,
    y,
    outer_splits,
    search_grid,
):

    fold_records = []

    prediction_records = []

    search_records = []

    best_parameter_records = []

    split_audit = []

    warning_records = []

    importance_records = []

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

        # Verify inner folds using original
        # training dataset row positions.

        inner_validation_counts = np.zeros(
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

            global_inner_train = train_idx[
                inner_train
            ]

            global_inner_val = train_idx[
                inner_val
            ]

            inner_validation_counts[
                inner_val
            ] += 1

            inner_overlap = len(
                np.intersect1d(
                    global_inner_train,
                    global_inner_val,
                )
            )

            outer_overlap = len(
                np.intersect1d(
                    np.concatenate([
                        global_inner_train,
                        global_inner_val,
                    ]),
                    val_idx,
                )
            )

            split_audit.append({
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

        assert np.all(
            inner_validation_counts == 1
        )

        search = GridSearchCV(
            estimator=build_pipeline(),
            param_grid=search_grid,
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
            verbose=2,
        )

        print(
            f"Training records: {len(X_train):,}"
        )

        print(
            f"Validation records: {len(X_val):,}"
        )

        print(
            f"Search candidates: {len(search_grid)}"
        )

        print(
            "Starting inner hyperparameter search..."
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

        best_parameters = {
            key.removeprefix(PARAMETER_PREFIX):
                value

            for key, value in
            search.best_params_.items()
        }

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

        preprocessor = best_pipeline.named_steps[
            "preprocessor"
        ]

        target_regressor = (
            best_pipeline.named_steps["model"]
        )

        fitted_forest = target_regressor.regressor_

        encoded_features = (
            preprocessor.get_feature_names_out()
        )

        assert len(encoded_features) == len(
            fitted_forest.feature_importances_
        )

        for feature, importance in zip(
            encoded_features,
            fitted_forest.feature_importances_,
        ):

            importance_records.append({
                "Outer_Fold": fold,
                "Encoded_Feature": feature,
                "Importance": importance,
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
                len(encoded_features),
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
            "Trees":
                len(fitted_forest.estimators_),
            "Runtime_Seconds": fold_runtime,
            "Training_Warnings": len(captured),
        })

        best_parameter_records.append({
            "Outer_Fold": fold,
            "Best_Inner_MAE_INR": best_inner_mae,
            "Outer_MAE_INR":
                val_metrics["MAE_INR"],
            **best_parameters,
            "Best_Parameters_JSON":
                json.dumps(best_parameters),
        })

        actual = y_val.to_numpy(dtype=float)

        for row_index, price, prediction in zip(
            val_idx,
            actual,
            val_predictions,
        ):

            residual = price - prediction

            prediction_records.append({
                "Training_Row_Index":
                    int(row_index),
                "Model_ID": MODEL_ID,
                "Fold": fold,
                "Actual_Price_INR": price,
                "Predicted_Price_INR":
                    prediction,
                "Residual_INR": residual,
                "Absolute_Error_INR":
                    abs(residual),
                "Percentage_Error":
                    abs(residual) / price * 100,
            })

        results = search.cv_results_

        for candidate_index, parameters in enumerate(
            results["params"]
        ):

            clean_parameters = {
                key.removeprefix(
                    PARAMETER_PREFIX
                ): value

                for key, value in
                parameters.items()
            }

            record = {
                "Outer_Fold": fold,
                "Candidate_ID": candidate_index + 1,
                **clean_parameters,
                "Mean_Inner_MAE_INR":
                    -results["mean_test_MAE"][
                        candidate_index
                    ],
                "SD_Inner_MAE_INR":
                    results["std_test_MAE"][
                        candidate_index
                    ],
                "Mean_Inner_RMSE_INR":
                    -results["mean_test_RMSE"][
                        candidate_index
                    ],
                "Mean_Inner_R2":
                    results["mean_test_R2"][
                        candidate_index
                    ],
                "Mean_Inner_Training_MAE_INR":
                    -results["mean_train_MAE"][
                        candidate_index
                    ],
                "Inner_Rank":
                    results["rank_test_MAE"][
                        candidate_index
                    ],
                "Mean_Fit_Time_Seconds":
                    results["mean_fit_time"][
                        candidate_index
                    ],
                "Selected":
                    candidate_index
                    == search.best_index_,
                "Is_Original_Benchmark":
                    clean_parameters
                    == BASELINE_PARAMETERS,
            }

            for inner_fold in range(INNER_FOLDS):

                record[
                    f"Inner_Fold_{inner_fold + 1}_MAE"
                ] = -results[
                    f"split{inner_fold}_test_MAE"
                ][candidate_index]

            search_records.append(record)

        # Save completed folds immediately.
        # These files are progress snapshots.

        save_csv(
            pd.DataFrame(fold_records),
            "progress_outer_fold_results.csv",
        )

        save_csv(
            pd.DataFrame(prediction_records),
            "progress_oof_predictions.csv",
        )

        save_csv(
            pd.DataFrame(search_records),
            "progress_search_results.csv",
        )

        save_csv(
            pd.DataFrame(best_parameter_records),
            "progress_best_parameters.csv",
        )

        print("\nBEST PARAMETERS")

        print(
            json.dumps(
                best_parameters,
                indent=4,
            )
        )

        print(
            f"Best inner MAE: "
            f"INR {best_inner_mae:,.2f}"
        )

        print(
            f"Outer validation MAE: "
            f"INR {val_metrics['MAE_INR']:,.2f}"
        )

        print(
            f"Outer validation RMSE: "
            f"INR {val_metrics['RMSE_INR']:,.2f}"
        )

        print(
            f"Outer validation R2: "
            f"{val_metrics['R2']:.6f}"
        )

        print(
            f"Fold runtime: "
            f"{fold_runtime / 60:.2f} minutes"
        )

    return (
        pd.DataFrame(fold_records),

        pd.DataFrame(prediction_records)
        .sort_values("Training_Row_Index")
        .reset_index(drop=True),

        pd.DataFrame(search_records),

        pd.DataFrame(best_parameter_records),

        pd.DataFrame(split_audit),

        pd.DataFrame(
            warning_records,
            columns=[
                "Outer_Fold",
                "Warning_Category",
                "Warning_Message",
            ],
        ),

        pd.DataFrame(importance_records),
    )


# ============================================================
# 7. PERFORMANCE SUMMARY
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
    }


# ============================================================
# 8. PAIRED BENCHMARK COMPARISON
# ============================================================

def compare_with_reference(
    predictions,
    reference_predictions,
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
            "Metric": metric,
            "Reference_Value": old,
            "Tuned_Value": new,
            "Desired_Direction": direction,
            "Improvement": improvement,
            "Status": status,
        })

    return pd.DataFrame(records)


# ============================================================
# 9. PRICE SEGMENT ANALYSIS
# ============================================================

def analyze_price_segments(
    predictions,
    reference_predictions,
):

    combined = pd.concat([
        predictions,
        reference_predictions,
    ], ignore_index=True)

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
# 10. HYPERPARAMETER STABILITY ANALYSIS
# ============================================================

def analyze_search_stability(
    search_results,
    best_parameters,
):

    candidate_summary = (
        search_results.groupby("Candidate_ID")
        .agg(
            Mean_Inner_MAE_INR=(
                "Mean_Inner_MAE_INR",
                "mean",
            ),
            SD_Inner_MAE_INR=(
                "Mean_Inner_MAE_INR",
                "std",
            ),
            Mean_Inner_Rank=(
                "Inner_Rank",
                "mean",
            ),
            Times_Selected=(
                "Selected",
                "sum",
            ),
            Mean_Fit_Time_Seconds=(
                "Mean_Fit_Time_Seconds",
                "mean",
            ),
        )
        .reset_index()
    )

    metadata = search_results[
        search_results["Outer_Fold"] == 1
    ][[
        "Candidate_ID",
        *PARAMETER_SPACE.keys(),
        "Is_Original_Benchmark",
    ]]

    candidate_summary = candidate_summary.merge(
        metadata,
        on="Candidate_ID",
        validate="one_to_one",
    )

    candidate_summary = (
        candidate_summary.sort_values(
            "Mean_Inner_MAE_INR"
        )
    )

    stability_records = []

    for parameter in PARAMETER_SPACE:

        values = best_parameters[
            parameter
        ].map(
            lambda value:
                "None"
                if pd.isna(value)
                else str(value)
        )

        for value, count in (
            values.value_counts().items()
        ):

            stability_records.append({
                "Hyperparameter": parameter,
                "Selected_Value": value,
                "Outer_Folds_Selected": count,
                "Selection_Percentage":
                    count / CV_FOLDS * 100,
            })

    inner_comparisons = []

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

        inner_comparisons.append({
            "Outer_Fold": fold,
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

    return (
        candidate_summary,
        pd.DataFrame(stability_records),
        pd.DataFrame(inner_comparisons),
    )


# ============================================================
# 11. FEATURE IMPORTANCE ANALYSIS
# ============================================================

def summarize_feature_importance(
    raw_importance,
):

    matrix = raw_importance.pivot(
        index="Encoded_Feature",
        columns="Outer_Fold",
        values="Importance",
    ).reindex(
        columns=range(1, CV_FOLDS + 1)
    ).fillna(0)

    summary = pd.DataFrame({
        "Encoded_Feature": matrix.index,
        "Mean_Importance":
            matrix.mean(axis=1).to_numpy(),
        "SD_Importance":
            matrix.std(axis=1).to_numpy(),
    })

    summary["Importance_Percentage"] = (
        summary["Mean_Importance"] * 100
    )

    return summary.sort_values(
        "Mean_Importance",
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# 12. RESEARCH VISUALIZATIONS
# ============================================================

def create_figures(
    folds,
    predictions,
    reference_predictions,
    search_results,
    candidate_summary,
    best_parameters,
    paired_folds,
    segments,
    importance,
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

    # Figure 1: paired outer-fold performance.

    fig, ax = plt.subplots(figsize=(10, 6))

    paired_folds.set_index("Fold")[[
        "Reference_MAE_INR",
        "Tuned_MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_title(
        "Original versus Optimized Random Forest"
    )

    ax.set_ylabel("Outer CV MAE (INR)")

    save(fig, "01_outer_fold_comparison.png")

    # Figure 2: hyperparameter candidate ranking.

    fig, ax = plt.subplots(figsize=(11, 8))

    candidate_summary.head(15).sort_values(
        "Mean_Inner_MAE_INR",
        ascending=False,
    ).plot.barh(
        x="Candidate_ID",
        y="Mean_Inner_MAE_INR",
        legend=False,
        ax=ax,
    )

    ax.set_title(
        "Top 15 Hyperparameter Candidates"
    )

    ax.set_xlabel("Mean Inner CV MAE (INR)")

    save(fig, "02_candidate_ranking.png")

    # Figure 3: candidate performance across folds.

    heatmap = search_results.pivot(
        index="Candidate_ID",
        columns="Outer_Fold",
        values="Mean_Inner_MAE_INR",
    )

    fig, ax = plt.subplots(figsize=(10, 12))

    sns.heatmap(
        heatmap / 1000,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
    )

    ax.set_title(
        "Inner Search MAE by Candidate and Outer Fold"
    )

    save(fig, "03_search_performance_heatmap.png")

    # Figure 4: selected model complexity.

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=best_parameters,
        x="Outer_Fold",
        y="n_estimators",
        ax=ax,
    )

    ax.set_title(
        "Selected Number of Trees by Outer Fold"
    )

    save(fig, "04_selected_tree_counts.png")

    # Figure 5: actual versus predicted.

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
        "Nested CV Actual versus Predicted Prices"
    )

    save(fig, "05_actual_vs_predicted.png")

    # Figure 6: residual distribution.

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.histplot(
        predictions["Residual_INR"],
        bins=70,
        ax=ax,
    )

    ax.axvline(0, linestyle="--")

    ax.set_title(
        "Optimized Random Forest Residual Distribution"
    )

    save(fig, "06_residual_distribution.png")

    # Figure 7: residual versus predicted price.

    fig, ax = plt.subplots(figsize=(11, 6))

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
        "Residuals versus Predicted Prices"
    )

    save(fig, "07_residual_vs_predicted.png")

    # Figure 8: price segment comparison.

    fig, ax = plt.subplots(figsize=(12, 7))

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
        "Price Segment MAE Before and After Tuning"
    )

    save(fig, "08_price_segment_comparison.png")

    # Figure 9: generalization gap.

    fig, ax = plt.subplots(figsize=(10, 6))

    folds.set_index("Outer_Fold")[[
        "Training_MAE_INR",
        "MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_title(
        "Training versus Outer Validation MAE"
    )

    save(fig, "09_generalization_gap.png")

    # Figure 10: feature importance.

    fig, ax = plt.subplots(figsize=(11, 8))

    importance.head(20).sort_values(
        "Mean_Importance"
    ).plot.barh(
        x="Encoded_Feature",
        y="Mean_Importance",
        legend=False,
        ax=ax,
    )

    ax.set_title(
        "Optimized Random Forest Feature Importance"
    )

    save(fig, "10_feature_importance.png")

    # Figure 11: prediction reliability.

    thresholds = np.arange(0, 101, 5)

    fig, ax = plt.subplots(figsize=(10, 6))

    for data, label in [
        (
            reference_predictions,
            "Original Random Forest",
        ),
        (
            predictions,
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

    ax.set_title("Prediction Reliability Comparison")

    ax.legend()

    save(fig, "11_prediction_reliability.png")

    # Figure 12: fold-level MAE improvement.

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=paired_folds,
        x="Fold",
        y="MAE_Improvement_Percentage",
        ax=ax,
    )

    ax.axhline(0, linestyle="--")

    ax.set_title(
        "MAE Improvement by Outer Fold"
    )

    save(fig, "12_fold_improvement.png")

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
    candidate_summary,
    importance,
    paired,
    paired_folds,
    segments,
    tuned,
    original_integrity,
    fingerprints_before,
    fingerprints_after,
    inner_comparisons,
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
        original_integrity["Passed"].all(),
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
        "No inner or outer validation overlap",
        split_audit["Passed"].all(),
    )

    check(
        "Expected search result count",
        len(search_results)
        == CV_FOLDS * SEARCH_ITERATIONS,
    )

    check(
        "Expected unique search candidates",
        len(candidate_summary)
        == SEARCH_ITERATIONS,
    )

    check(
        "Identical candidate coverage",
        search_results.groupby("Outer_Fold")[
            "Candidate_ID"
        ].nunique().eq(SEARCH_ITERATIONS).all(),
    )

    check(
        "One selected candidate per fold",
        search_results.groupby("Outer_Fold")[
            "Selected"
        ].sum().eq(1).all(),
    )

    check(
        "Original benchmark included in every fold",
        search_results.groupby("Outer_Fold")[
            "Is_Original_Benchmark"
        ].sum().eq(1).all(),
    )

    check(
        "Best parameter records complete",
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
        "Actual prices match training dataset",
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
        "Original outer fold assignments retained",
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
        "Paired benchmark alignment",
        len(paired) == len(dataset),
    )

    check(
        "Paired fold comparison coverage",
        len(paired_folds) == CV_FOLDS,
    )

    check(
        "Price segment coverage",
        segments.groupby("Model_ID")[
            "Records"
        ].sum().eq(len(dataset)).all(),
    )

    check(
        "Feature importance normalization",
        np.isclose(
            importance["Mean_Importance"].sum(),
            1.0,
        ),
    )

    check(
        "Inner selected MAE not worse than original",
        inner_comparisons[
            "Inner_MAE_Reduction_INR"
        ].ge(-1e-5).all(),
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
    paired_folds,
    best_parameters,
    validation,
):

    improvement = (
        reference["Mean_MAE_INR"]
        - tuned["Mean_MAE_INR"]
    ) / reference["Mean_MAE_INR"] * 100

    lines = [
        "# Random Forest Hyperparameter Optimization",
        "",
        "## Intelligent Used Car Price Prediction",
        "",
        "Phase 7.1A - Experiment E05-RF",
        "",
        "## Methodology",
        "",
        "- Feature configuration: F6",
        "- Target transformation: natural logarithm",
        "- Outer CV folds: 5",
        "- Inner CV folds: 3",
        "- Search candidates: 25",
        "- Primary selection metric: MAE in INR",
        "- Inner model fits: 375",
        "- Outer refits: 5",
        "- Independent test evaluation: Not performed",
        "",
        "## Performance",
        "",
        f"- Original MAE: INR "
        f"{reference['Mean_MAE_INR']:,.2f}",
        f"- Optimized MAE: INR "
        f"{tuned['Mean_MAE_INR']:,.2f}",
        f"- MAE improvement: {improvement:.2f}%",
        f"- Optimized RMSE: INR "
        f"{tuned['Mean_RMSE_INR']:,.2f}",
        f"- Optimized R2: {tuned['Mean_R2']:.6f}",
        f"- OOF MAPE: "
        f"{tuned['OOF_MAPE_Percentage']:.2f}%",
        f"- Premium MAE: INR "
        f"{tuned['Premium_MAE_INR']:,.2f}",
        f"- Outer folds improved: "
        f"{paired_folds['Improved'].sum()}/5",
        "",
        "## Selected Hyperparameters",
        "",
    ]

    for row in best_parameters.itertuples(
        index=False
    ):

        lines.extend([
            f"### Outer Fold {row.Outer_Fold}",
            "",
            f"- Parameters: "
            f"{row.Best_Parameters_JSON}",
            f"- Inner MAE: INR "
            f"{row.Best_Inner_MAE_INR:,.2f}",
            f"- Outer MAE: INR "
            f"{row.Outer_MAE_INR:,.2f}",
            "",
        ])

    lines.extend([
        "## Validation",
        "",
        f"- Checks passed: "
        f"{validation['Passed'].sum()}"
        f"/{len(validation)}",
        "",
        "## Limitations",
        "",
        "- Search space was sampled, not exhausted.",
        "- Earlier model shortlisting used the same "
        "outer cross-validation folds.",
        "- Selected parameters can differ across folds.",
        "- Impurity importance is not causal evidence.",
        "- No production model has been selected.",
        "",
        "## Conclusion",
        "",
        "Results represent nested cross-validation "
        "of the tuning procedure. Final hyperparameters "
        "and model selection require further validation.",
    ])

    (
        REPORT_DIR
        / "RANDOM_FOREST_OPTIMIZATION_REPORT.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 15. MAIN EXPERIMENT
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 75)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.1A: RANDOM FOREST OPTIMIZATION"
    )

    print("=" * 75)

    original_integrity = (
        verify_previous_manifest()
    )

    fingerprints_before = (
        capture_source_fingerprints()
    )

    save_csv(
        fingerprints_before,
        "optimization_source_manifest.csv",
    )

    reference, reference_predictions = (
        load_reference_results()
    )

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

    (
        search_grid,
        candidate_df,
        total_combinations,
    ) = generate_search_candidates()

    print(
        f"Training records: {len(dataset):,}"
    )

    print(
        f"Feature columns: {X.shape[1]}"
    )

    print(
        f"Total parameter combinations: "
        f"{total_combinations}"
    )

    print(
        f"Sampled candidates: "
        f"{len(candidate_df)}"
    )

    print(
        f"Original benchmark MAE: "
        f"INR {reference['Mean_MAE_INR']:,.2f}"
    )

    (
        folds,
        predictions,
        search_results,
        best_parameters,
        split_audit,
        training_warnings,
        raw_importance,
    ) = run_nested_optimization(
        X,
        y,
        outer_splits,
        search_grid,
    )

    tuned = summarize_performance(
        folds,
        predictions,
    )

    paired, paired_folds = compare_with_reference(
        predictions,
        reference_predictions,
    )

    metric_comparison = compare_metrics(
        tuned,
        reference,
    )

    segments = analyze_price_segments(
        predictions,
        reference_predictions,
    )

    (
        candidate_summary,
        parameter_stability,
        inner_comparisons,
    ) = analyze_search_stability(
        search_results,
        best_parameters,
    )

    importance = summarize_feature_importance(
        raw_importance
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
        candidate_summary,
        importance,
        paired,
        paired_folds,
        segments,
        tuned,
        original_integrity,
        fingerprints_before,
        fingerprints_after,
        inner_comparisons,
    )

    improvement = (
        reference["Mean_MAE_INR"]
        - tuned["Mean_MAE_INR"]
    ) / reference["Mean_MAE_INR"] * 100

    tuned[
        "MAE_Improvement_Percentage"
    ] = improvement

    tuned[
        "Beats_Original_Benchmark"
    ] = improvement > 0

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
            metric_comparison,

        "paired_prediction_comparison.csv":
            paired,

        "paired_fold_comparison.csv":
            paired_folds,

        "price_segment_comparison.csv":
            segments,

        "candidate_performance_summary.csv":
            candidate_summary,

        "hyperparameter_stability.csv":
            parameter_stability,

        "inner_benchmark_comparison.csv":
            inner_comparisons,

        "fold_feature_importance.csv":
            raw_importance,

        "optimized_feature_importance.csv":
            importance,
    }

    for filename, dataframe in reports.items():

        save_csv(dataframe, filename)

    figures = create_figures(
        folds,
        predictions,
        reference_predictions,
        search_results,
        candidate_summary,
        best_parameters,
        paired_folds,
        segments,
        importance,
    )

    generate_research_report(
        tuned,
        reference,
        paired_folds,
        best_parameters,
        validation,
    )

    settings = {
        "experiment": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "reference_model": REFERENCE_MODEL,
        "feature_configuration":
            FEATURE_CONFIGURATION,
        "target_mode": TARGET_MODE,
        "random_state": RANDOM_STATE,
        "outer_folds": CV_FOLDS,
        "inner_folds": INNER_FOLDS,
        "search_iterations": SEARCH_ITERATIONS,
        "parameter_space": PARAMETER_SPACE,
        "baseline_parameters":
            BASELINE_PARAMETERS,
        "primary_metric": "MAE_INR",
        "final_model_selected": False,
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
        ("Total Parameter Combinations",
         total_combinations),
        ("Search Candidates", SEARCH_ITERATIONS),
        ("Outer CV Folds", CV_FOLDS),
        ("Inner CV Folds", INNER_FOLDS),
        ("Inner Model Fits",
         CV_FOLDS * INNER_FOLDS * SEARCH_ITERATIONS),
        ("Outer Model Refits", CV_FOLDS),
        ("Total Model Fits",
         CV_FOLDS * (
             INNER_FOLDS * SEARCH_ITERATIONS + 1
         )),
        ("Search Result Records",
         len(search_results)),
        ("OOF Predictions", len(predictions)),
        ("Original Source Fingerprints Verified",
         len(original_integrity)),
        ("Current Source Fingerprints Verified",
         len(fingerprints_before)),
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
         int(paired_folds["Improved"].sum())),
        ("Vehicles Improved Percentage",
         paired["AE_Reduction_INR"]
         .gt(1e-5).mean() * 100),
        ("Benchmark Metrics Improved",
         int(
             metric_comparison["Status"]
             .eq("Improved").sum()
         )),
        ("Benchmark Metrics Equal",
         int(
             metric_comparison["Status"]
             .eq("Equal").sum()
         )),
        ("Benchmark Metrics Worse",
         int(
             metric_comparison["Status"]
             .eq("Worse").sum()
         )),
        ("Validation Tests Passed",
         int(validation["Passed"].sum())),
        ("Training Warnings",
         len(training_warnings)),
        ("Research Figures Generated",
         len(figures)),
        ("Dataset Modified", False),
        ("Reserved Test Dataset Accessed", False),
        ("Final Model Selected", False),
        ("Production Model Saved", False),
        ("Total Runtime Seconds", runtime),
        ("Total Runtime Minutes", runtime / 60),
    ]

    summary = pd.DataFrame(
        summary_records,
        columns=["Metric", "Value"],
    )

    save_csv(
        summary,
        "optimization_experiment_summary.csv",
    )

    print("\nBEST PARAMETERS BY OUTER FOLD")

    print(
        best_parameters.to_string(index=False)
    )

    print("\nBENCHMARK METRIC COMPARISON")

    print(
        metric_comparison.to_string(index=False)
    )

    print("\nPAIRED FOLD COMPARISON")

    print(
        paired_folds.to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")

    print(
        summary.to_string(index=False)
    )

    print("\nReports saved to:", REPORT_DIR)

    print("\nFigures saved to:", FIGURE_DIR)

    print(
        "\nPHASE 7.1A COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
