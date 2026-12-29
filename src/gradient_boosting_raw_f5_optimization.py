
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 7.1F:
Gradient Boosting F5 Raw Target Optimization

Experiment: E05-Gradient-Boosting-Raw-F5
"""

import hashlib
import itertools
import json
import time
import warnings

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    ParameterSampler
)

from preprocessing_pipeline import (
    build_model_pipeline,
    load_training_data,
    prepare_xy
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OPTIMIZATION_DIR = (
    PROJECT_ROOT / "reports" / "optimization"
)

ENSEMBLE_DIR = (
    PROJECT_ROOT / "reports" / "ensemble_research"
)

REPORT_DIR = (
    OPTIMIZATION_DIR / "gradient_boosting_raw_f5"
)

FIGURE_DIR = REPORT_DIR / "figures"

EXPERIMENT_ID = "E05-Gradient-Boosting-Raw-F5"

MODEL_ID = "Gradient_Boosting_F5_raw_tuned"

REFERENCE_MODEL = "Gradient_Boosting_F5_raw"

FEATURE_CONFIGURATION = "F5"

TARGET_MODE = "raw"

RANDOM_STATE = 42

OUTER_FOLDS = 5

INNER_FOLDS = 3

N_CANDIDATES = 25

N_JOBS = 1

PREMIUM_THRESHOLD = 2_000_000

EXPECTED_RECORDS = 5540

EXPECTED_FEATURES = 28

DPI = 300

PARAMETER_SPACE = {
    "n_estimators": [200, 400, 600, 1000],
    "learning_rate": [0.02, 0.05, 0.10],
    "max_depth": [2, 3, 4, 5],
    "min_samples_leaf": [2, 5, 10],
    "subsample": [0.70, 0.85, 1.00]
}

ORIGINAL_PARAMETERS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 1,
    "subsample": 1.0
}

SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}

REFERENCE_PATHS = {
    "Ridge_F6_log_tuned":
        OPTIMIZATION_DIR / "ridge"
        / "optimized_oof_predictions.csv",

    "Random_Forest_F6_log_tuned":
        OPTIMIZATION_DIR / "random_forest"
        / "optimized_oof_predictions.csv",

    "Gradient_Boosting_F5_log_tuned":
        OPTIMIZATION_DIR / "gradient_boosting"
        / "optimized_oof_predictions.csv",

    "XGBoost_F5_log_tuned":
        OPTIMIZATION_DIR / "xgboost"
        / "optimized_oof_predictions.csv",

    "LightGBM_F6_log_tuned":
        OPTIMIZATION_DIR / "lightgbm"
        / "optimized_oof_predictions.csv"
}

MODEL_ALIASES = {
    "Ridge_F6_log_tuned": "Ridge",
    "Random_Forest_F6_log_tuned": "RF",
    "Gradient_Boosting_F5_log_tuned": "GB",
    "XGBoost_F5_log_tuned": "XGB",
    "LightGBM_F6_log_tuned": "LGBM",
    MODEL_ID: "GBRaw"
}

PRICE_BINS = [
    0,
    200_000,
    500_000,
    1_000_000,
    2_000_000,
    np.inf
]

PRICE_LABELS = [
    "Below 2 Lakh",
    "2-5 Lakh",
    "5-10 Lakh",
    "10-20 Lakh",
    "20 Lakh and Above"
]


# ============================================================
# 2. OUTPUT UTILITIES
# ============================================================

def save_csv(frame, filename):

    path = REPORT_DIR / filename

    frame.to_csv(path, index=False)

    return path


def save_json(data, filename):

    path = REPORT_DIR / filename

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str
        )


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ============================================================
# 3. RESEARCH SOURCE INTEGRITY
# ============================================================

def verify_previous_manifest():

    manifest = pd.read_csv(
        ENSEMBLE_DIR
        / "ensemble_source_manifest.csv"
    )

    records = []

    for _, row in manifest.iterrows():

        path = PROJECT_ROOT / row["Relative_Path"]

        assert path.exists(), (
            f"Missing previous source: {path}"
        )

        current_hash = sha256_file(path)

        passed = current_hash == row["SHA256"]

        records.append({
            "Relative_Path": row["Relative_Path"],
            "Expected_SHA256": row["SHA256"],
            "Current_SHA256": current_hash,
            "Passed": passed
        })

        assert passed, (
            f"Previous source changed: {path}"
        )

    return pd.DataFrame(records)


def capture_source_fingerprints():

    paths = [
        PROJECT_ROOT / "data" / "processed"
        / "train_physics_validated_features.csv",

        PROJECT_ROOT / "reports" / "experiments"
        / "cv_fold_assignments.csv",

        ENSEMBLE_DIR / "complete_model_ranking.csv",

        ENSEMBLE_DIR / "complete_oof_predictions.csv",

        ENSEMBLE_DIR / "ensemble_source_manifest.csv",

        PROJECT_ROOT / "src"
        / "preprocessing_pipeline.py",

        PROJECT_ROOT / "src"
        / "experiment_config.py",

        PROJECT_ROOT / "src"
        / "baseline_training.py",

        PROJECT_ROOT / "src"
        / "gradient_boosting_optimization.py",

        Path(__file__).resolve()
    ]

    paths.extend(REFERENCE_PATHS.values())

    records = []

    for path in paths:

        assert path.exists(), (
            f"Missing required source: {path}"
        )

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "File_Size_Bytes": path.stat().st_size,
            "SHA256": sha256_file(path)
        })

    return pd.DataFrame(records)


# ============================================================
# 4. HYPERPARAMETER CANDIDATES
# ============================================================

def generate_candidates():

    sampled = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=N_CANDIDATES - 1,
            random_state=RANDOM_STATE
        )
    )

    candidates = [
        ORIGINAL_PARAMETERS.copy()
    ] + sampled

    unique = {
        tuple(sorted(candidate.items()))
        for candidate in candidates
    }

    assert len(candidates) == N_CANDIDATES

    assert len(unique) == N_CANDIDATES

    records = []

    search_grid = []

    for candidate_id, parameters in enumerate(
        candidates,
        start=1
    ):

        records.append({
            "Candidate_ID": candidate_id,
            "Is_Original": candidate_id == 1,
            **parameters
        })

        search_grid.append({
            f"model__{name}": [value]
            for name, value in parameters.items()
        })

    return (
        pd.DataFrame(records),
        search_grid
    )


def identify_candidate(parameters, candidates):

    cleaned = {
        name.replace("model__", "", 1): value
        for name, value in parameters.items()
    }

    matches = candidates.copy()

    for name, value in cleaned.items():

        matches = matches.loc[
            matches[name] == value
        ]

    assert len(matches) == 1

    return int(
        matches.iloc[0]["Candidate_ID"]
    )


# ============================================================
# 5. RAW TARGET MODEL PIPELINE
# ============================================================

def build_pipeline():

    estimator = GradientBoostingRegressor(
        loss="squared_error",
        random_state=RANDOM_STATE,
        **ORIGINAL_PARAMETERS
    )

    return build_model_pipeline(
        estimator=estimator,
        configuration=FEATURE_CONFIGURATION,
        scale=False
    )


# ============================================================
# 6. PREDICTION VALIDATION
# ============================================================

def normalize_predictions(
    frame,
    model_id,
    actual_prices,
    fold_assignments
):

    frame = frame.copy()

    if "Model_ID" in frame.columns:

        frame = frame.loc[
            frame["Model_ID"] == model_id
        ].copy()

    if (
        "Fold" not in frame.columns
        and "Outer_Fold" in frame.columns
    ):

        frame = frame.rename(
            columns={"Outer_Fold": "Fold"}
        )

    required = [
        "Training_Row_Index",
        "Fold",
        "Actual_Price_INR",
        "Predicted_Price_INR"
    ]

    assert set(required).issubset(frame.columns)

    frame = frame[required].copy()

    frame = frame.sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    assert len(frame) == EXPECTED_RECORDS, model_id

    assert frame["Training_Row_Index"].is_unique

    assert np.array_equal(
        frame["Training_Row_Index"].to_numpy(),
        np.arange(EXPECTED_RECORDS)
    )

    assert np.array_equal(
        frame["Actual_Price_INR"].to_numpy(),
        actual_prices
    )

    assert np.array_equal(
        frame["Fold"].to_numpy(),
        fold_assignments
    )

    assert np.isfinite(
        frame["Predicted_Price_INR"]
    ).all()

    frame["Model_ID"] = model_id

    frame["Residual_INR"] = (
        frame["Actual_Price_INR"]
        - frame["Predicted_Price_INR"]
    )

    frame["Absolute_Error_INR"] = (
        frame["Residual_INR"].abs()
    )

    frame["Percentage_Error"] = (
        frame["Absolute_Error_INR"]
        / frame["Actual_Price_INR"]
        * 100
    )

    return frame


def load_reference_predictions(
    actual_prices,
    fold_assignments
):

    complete_oof = pd.read_csv(
        ENSEMBLE_DIR
        / "complete_oof_predictions.csv"
    )

    references = {}

    references[REFERENCE_MODEL] = (
        normalize_predictions(
            complete_oof,
            REFERENCE_MODEL,
            actual_prices,
            fold_assignments
        )
    )

    for model_id, path in REFERENCE_PATHS.items():

        references[model_id] = (
            normalize_predictions(
                pd.read_csv(path),
                model_id,
                actual_prices,
                fold_assignments
            )
        )

        print(f"Verified benchmark: {model_id}")

    return references


# ============================================================
# 7. PERFORMANCE SUMMARY
# ============================================================

def summarize_predictions(model_id, frame):

    actual = frame[
        "Actual_Price_INR"
    ].to_numpy(dtype=float)

    predicted = frame[
        "Predicted_Price_INR"
    ].to_numpy(dtype=float)

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    percentage_errors = (
        absolute_errors / actual * 100
    )

    premium = actual >= PREMIUM_THRESHOLD

    pooled = calculate_metrics(
        actual,
        predicted
    )

    fold_records = []

    for fold, group in frame.groupby("Fold"):

        fold_records.append({
            "Fold": fold,
            **calculate_metrics(
                group["Actual_Price_INR"],
                group["Predicted_Price_INR"]
            )
        })

    folds = pd.DataFrame(fold_records)

    assert len(folds) == OUTER_FOLDS

    return {
        "Model_ID": model_id,

        "CV_Folds": len(folds),

        "Mean_MAE_INR":
            folds["MAE_INR"].mean(),

        "SD_MAE_INR":
            folds["MAE_INR"].std(ddof=1),

        "Mean_RMSE_INR":
            folds["RMSE_INR"].mean(),

        "SD_RMSE_INR":
            folds["RMSE_INR"].std(ddof=1),

        "Mean_R2":
            folds["R2"].mean(),

        "SD_R2":
            folds["R2"].std(ddof=1),

        "OOF_MAE_INR":
            pooled["MAE_INR"],

        "OOF_RMSE_INR":
            pooled["RMSE_INR"],

        "OOF_R2":
            pooled["R2"],

        "OOF_MAPE_Percentage":
            percentage_errors.mean(),

        "Median_AE_INR":
            np.median(absolute_errors),

        "Mean_Error_INR":
            errors.mean(),

        "Absolute_Mean_Bias_INR":
            abs(errors.mean()),

        "Within_10_Percent":
            (percentage_errors <= 10).mean() * 100,

        "Within_20_Percent":
            (percentage_errors <= 20).mean() * 100,

        "Within_30_Percent":
            (percentage_errors <= 30).mean() * 100,

        "Severe_Error_Percentage":
            (percentage_errors > 50).mean() * 100,

        "Premium_Records":
            int(premium.sum()),

        "Premium_MAE_INR":
            absolute_errors[premium].mean(),

        "Premium_Mean_Error_INR":
            errors[premium].mean(),

        "Negative_Predictions":
            int((predicted < 0).sum()),

        "Zero_Predictions":
            int((predicted == 0).sum())
    }


# ============================================================
# 8. NESTED CROSS-VALIDATION
# ============================================================

def run_nested_optimization(
    X,
    y,
    outer_splits,
    candidates,
    search_grid
):

    fold_records = []

    prediction_frames = []

    search_records = []

    parameter_records = []

    split_records = []

    warning_records = []

    importance_records = []

    learning_records = []

    for outer_fold, (
        train_index,
        validation_index
    ) in enumerate(outer_splits, start=1):

        fold_start = time.perf_counter()

        print("\n" + "=" * 80)

        print(
            f"OUTER FOLD {outer_fold}/{OUTER_FOLDS}"
        )

        print("=" * 80)

        X_train = X.iloc[train_index]

        y_train = y.iloc[train_index]

        X_validation = X.iloc[validation_index]

        y_validation = y.iloc[validation_index]

        # Match the earlier Gradient Boosting log experiment.

        inner_cv = KFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        inner_splits = list(
            inner_cv.split(X_train, y_train)
        )

        inner_validation_positions = []

        for inner_fold, (
            inner_train,
            inner_validation
        ) in enumerate(inner_splits, start=1):

            global_train = train_index[inner_train]

            global_validation = (
                train_index[inner_validation]
            )

            train_validation_overlap = len(
                np.intersect1d(
                    global_train,
                    global_validation
                )
            )

            outer_overlap = len(
                np.intersect1d(
                    np.concatenate([
                        global_train,
                        global_validation
                    ]),
                    validation_index
                )
            )

            assert train_validation_overlap == 0

            assert outer_overlap == 0

            inner_validation_positions.extend(
                inner_validation.tolist()
            )

            split_records.append({
                "Outer_Fold": outer_fold,
                "Inner_Fold": inner_fold,
                "Inner_Training_Records":
                    len(inner_train),
                "Inner_Validation_Records":
                    len(inner_validation),
                "Inner_Overlap":
                    train_validation_overlap,
                "Outer_Validation_Overlap":
                    outer_overlap,
                "Passed": True
            })

        assert np.array_equal(
            np.sort(inner_validation_positions),
            np.arange(len(X_train))
        )

        search = GridSearchCV(
            estimator=build_pipeline(),
            param_grid=search_grid,
            scoring=SCORING,
            refit="MAE",
            cv=inner_splits,
            n_jobs=N_JOBS,
            return_train_score=True,
            error_score="raise",
            verbose=2
        )

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            search.fit(X_train, y_train)

        for warning in captured:

            warning_records.append({
                "Outer_Fold": outer_fold,
                "Category":
                    warning.category.__name__,
                "Message": str(warning.message)
            })

        best_pipeline = search.best_estimator_

        best_candidate = identify_candidate(
            search.best_params_,
            candidates
        )

        predictions = best_pipeline.predict(
            X_validation
        )

        training_predictions = best_pipeline.predict(
            X_train
        )

        assert np.isfinite(predictions).all()

        assert np.isfinite(
            training_predictions
        ).all()

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        training_metrics = calculate_metrics(
            y_train,
            training_predictions
        )

        fold_records.append({
            "Experiment": EXPERIMENT_ID,
            "Model_ID": MODEL_ID,
            "Outer_Fold": outer_fold,
            "Training_Records": len(train_index),
            "Validation_Records":
                len(validation_index),
            "Selected_Candidate_ID":
                best_candidate,
            **metrics,
            "Training_MAE_INR":
                training_metrics["MAE_INR"],
            "Training_R2":
                training_metrics["R2"],
            "MAE_Generalization_Gap_INR":
                metrics["MAE_INR"]
                - training_metrics["MAE_INR"],
            "Best_Inner_MAE_INR":
                -search.best_score_,
            "Runtime_Seconds":
                time.perf_counter() - fold_start
        })

        prediction_frame = pd.DataFrame({
            "Training_Row_Index":
                validation_index,
            "Model_ID": MODEL_ID,
            "Fold": outer_fold,
            "Actual_Price_INR":
                y_validation.to_numpy(),
            "Predicted_Price_INR":
                predictions
        })

        prediction_frames.append(
            prediction_frame
        )

        results = search.cv_results_

        for index, parameters in enumerate(
            results["params"]
        ):

            candidate_id = identify_candidate(
                parameters,
                candidates
            )

            record = {
                "Outer_Fold": outer_fold,
                "Candidate_ID": candidate_id,
                **{
                    name.replace("model__", "", 1):
                        value
                    for name, value
                    in parameters.items()
                },
                "Mean_Inner_MAE_INR":
                    -results[
                        "mean_test_MAE"
                    ][index],
                "SD_Inner_MAE_INR":
                    results[
                        "std_test_MAE"
                    ][index],
                "Mean_Inner_RMSE_INR":
                    -results[
                        "mean_test_RMSE"
                    ][index],
                "Mean_Inner_R2":
                    results[
                        "mean_test_R2"
                    ][index],
                "Mean_Inner_Training_MAE_INR":
                    -results[
                        "mean_train_MAE"
                    ][index],
                "Inner_Rank":
                    results[
                        "rank_test_MAE"
                    ][index],
                "Mean_Fit_Time_Seconds":
                    results[
                        "mean_fit_time"
                    ][index],
                "Selected":
                    candidate_id == best_candidate,
                "Is_Original":
                    candidate_id == 1
            }

            for inner_fold in range(INNER_FOLDS):

                record[
                    f"Inner_Fold_{inner_fold + 1}_MAE"
                ] = -results[
                    f"split{inner_fold}_test_MAE"
                ][index]

            search_records.append(record)

        original_inner_mae = next(
            row["Mean_Inner_MAE_INR"]
            for row in search_records
            if row["Outer_Fold"] == outer_fold
            and row["Candidate_ID"] == 1
        )

        parameter_records.append({
            "Outer_Fold": outer_fold,
            "Selected_Candidate_ID":
                best_candidate,
            **{
                name.replace("model__", "", 1):
                    value
                for name, value
                in search.best_params_.items()
            },
            "Original_Inner_MAE_INR":
                original_inner_mae,
            "Selected_Inner_MAE_INR":
                -search.best_score_,
            "Outer_MAE_INR":
                metrics["MAE_INR"]
        })

        # Feature importance

        preprocessor = best_pipeline.named_steps[
            "preprocessor"
        ]

        fitted_model = best_pipeline.named_steps[
            "model"
        ]

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        importance = fitted_model.feature_importances_

        assert len(feature_names) == len(importance)

        for feature, value in zip(
            feature_names,
            importance
        ):

            importance_records.append({
                "Outer_Fold": outer_fold,
                "Feature": feature,
                "Importance": float(value)
            })

        # Outer validation learning curves.
        # Diagnostic only: never used for model selection.

        transformed_validation = (
            preprocessor.transform(X_validation)
        )

        total_stages = fitted_model.n_estimators_

        for stage, stage_predictions in enumerate(
            fitted_model.staged_predict(
                transformed_validation
            ),
            start=1
        ):

            if (
                stage == 1
                or stage % 25 == 0
                or stage == total_stages
            ):

                stage_metrics = calculate_metrics(
                    y_validation,
                    stage_predictions
                )

                learning_records.append({
                    "Outer_Fold": outer_fold,
                    "Stage": stage,
                    "Fitted_Stages": total_stages,
                    "Validation_MAE_INR":
                        stage_metrics["MAE_INR"],
                    "Validation_RMSE_INR":
                        stage_metrics["RMSE_INR"],
                    "Diagnostic_Only": True,
                    "Used_For_Model_Selection": False
                })

        # Save completed fold results.

        save_csv(
            pd.DataFrame(fold_records),
            "progress_fold_results.csv"
        )

        save_csv(
            pd.DataFrame(search_records),
            "progress_search_results.csv"
        )

        save_csv(
            pd.concat(
                prediction_frames,
                ignore_index=True
            ),
            "progress_oof_predictions.csv"
        )

        print(
            f"\nSelected candidate: {best_candidate}"
        )

        print(
            f"Outer MAE: "
            f"INR {metrics['MAE_INR']:,.2f}"
        )

        print(
            f"Outer RMSE: "
            f"INR {metrics['RMSE_INR']:,.2f}"
        )

        print(
            f"Outer R2: {metrics['R2']:.6f}"
        )

    return {
        "folds": pd.DataFrame(fold_records),
        "predictions": pd.concat(
            prediction_frames,
            ignore_index=True
        ),
        "search": pd.DataFrame(search_records),
        "parameters": pd.DataFrame(
            parameter_records
        ),
        "splits": pd.DataFrame(split_records),
        "warnings": pd.DataFrame(
            warning_records,
            columns=[
                "Outer_Fold",
                "Category",
                "Message"
            ]
        ),
        "importance": pd.DataFrame(
            importance_records
        ),
        "learning": pd.DataFrame(
            learning_records
        )
    }


# ============================================================
# 9. CANDIDATE PERFORMANCE ANALYSIS
# ============================================================

def analyze_candidates(search_results, candidates):

    summary = search_results.groupby(
        "Candidate_ID"
    ).agg(
        Mean_Inner_MAE_INR=(
            "Mean_Inner_MAE_INR", "mean"
        ),
        SD_Inner_MAE_INR=(
            "Mean_Inner_MAE_INR", "std"
        ),
        Mean_Inner_RMSE_INR=(
            "Mean_Inner_RMSE_INR", "mean"
        ),
        Mean_Inner_R2=(
            "Mean_Inner_R2", "mean"
        ),
        Selection_Frequency=(
            "Selected", "sum"
        ),
        Mean_Fit_Time_Seconds=(
            "Mean_Fit_Time_Seconds", "mean"
        )
    ).reset_index()

    summary = candidates.merge(
        summary,
        on="Candidate_ID",
        validate="one_to_one"
    )

    summary = summary.sort_values(
        "Mean_Inner_MAE_INR"
    ).reset_index(drop=True)

    summary.insert(
        0,
        "Rank",
        np.arange(1, len(summary) + 1)
    )

    effects = []

    for parameter in PARAMETER_SPACE:

        for value, group in summary.groupby(
            parameter
        ):

            effects.append({
                "Hyperparameter": parameter,
                "Value": value,
                "Candidates": len(group),
                "Mean_Inner_MAE_INR":
                    group[
                        "Mean_Inner_MAE_INR"
                    ].mean(),
                "Best_Inner_MAE_INR":
                    group[
                        "Mean_Inner_MAE_INR"
                    ].min()
            })

    return summary, pd.DataFrame(effects)


# ============================================================
# 10. PRICE SEGMENT ANALYSIS
# ============================================================

def analyze_price_segments(all_predictions):

    records = []

    for model_id, frame in all_predictions.items():

        data = frame.copy()

        data["Price_Segment"] = pd.cut(
            data["Actual_Price_INR"],
            bins=PRICE_BINS,
            labels=PRICE_LABELS,
            right=False
        )

        for segment in PRICE_LABELS:

            group = data.loc[
                data["Price_Segment"] == segment
            ]

            if group.empty:

                continue

            metrics = calculate_metrics(
                group["Actual_Price_INR"],
                group["Predicted_Price_INR"]
            )

            records.append({
                "Model_ID": model_id,
                "Price_Segment": segment,
                "Records": len(group),
                **metrics
            })

    return pd.DataFrame(records)


# ============================================================
# 11. PAIRED MODEL COMPARISONS
# ============================================================

def compare_paired_predictions(
    tuned,
    references
):

    row_frames = []

    fold_records = []

    for model_id, reference in references.items():

        comparison = pd.DataFrame({
            "Training_Row_Index":
                tuned["Training_Row_Index"],
            "Fold": tuned["Fold"],
            "Reference_Model": model_id,
            "Actual_Price_INR":
                tuned["Actual_Price_INR"],
            "Reference_Prediction_INR":
                reference["Predicted_Price_INR"],
            "Optimized_Prediction_INR":
                tuned["Predicted_Price_INR"],
            "Reference_Absolute_Error_INR":
                reference["Absolute_Error_INR"],
            "Optimized_Absolute_Error_INR":
                tuned["Absolute_Error_INR"]
        })

        comparison["Error_Reduction_INR"] = (
            comparison[
                "Reference_Absolute_Error_INR"
            ]
            - comparison[
                "Optimized_Absolute_Error_INR"
            ]
        )

        comparison["Improved"] = (
            comparison["Error_Reduction_INR"] > 0
        )

        row_frames.append(comparison)

        for fold, group in comparison.groupby(
            "Fold"
        ):

            reference_mae = group[
                "Reference_Absolute_Error_INR"
            ].mean()

            optimized_mae = group[
                "Optimized_Absolute_Error_INR"
            ].mean()

            fold_records.append({
                "Reference_Model": model_id,
                "Outer_Fold": fold,
                "Reference_MAE_INR":
                    reference_mae,
                "Optimized_MAE_INR":
                    optimized_mae,
                "MAE_Reduction_INR":
                    reference_mae - optimized_mae,
                "Improved":
                    optimized_mae < reference_mae,
                "Vehicles_Improved_Percentage":
                    group["Improved"].mean() * 100
            })

    return (
        pd.concat(row_frames, ignore_index=True),
        pd.DataFrame(fold_records)
    )


def compare_metrics(individual):

    tuned = individual.loc[
        individual["Model_ID"] == MODEL_ID
    ].iloc[0]

    directions = {
        "Mean_MAE_INR": "lower",
        "Mean_RMSE_INR": "lower",
        "Mean_R2": "higher",
        "OOF_MAPE_Percentage": "lower",
        "Premium_MAE_INR": "lower",
        "Absolute_Mean_Bias_INR": "lower",
        "Within_20_Percent": "higher",
        "Severe_Error_Percentage": "lower",
        "Negative_Predictions": "lower"
    }

    records = []

    for _, reference in individual.iterrows():

        if reference["Model_ID"] == MODEL_ID:

            continue

        for metric, direction in directions.items():

            original = float(reference[metric])

            optimized = float(tuned[metric])

            improvement = (
                original - optimized
                if direction == "lower"
                else optimized - original
            )

            status = (
                "Equal"
                if np.isclose(
                    improvement,
                    0,
                    atol=1e-8
                )
                else "Improved"
                if improvement > 0
                else "Worse"
            )

            records.append({
                "Reference_Model":
                    reference["Model_ID"],
                "Metric": metric,
                "Direction": direction,
                "Reference_Value": original,
                "Optimized_Value": optimized,
                "Improvement": improvement,
                "Status": status
            })

    return pd.DataFrame(records)


# ============================================================
# 12. FEATURE IMPORTANCE ANALYSIS
# ============================================================

def get_feature_group(feature):

    prefix, _, name = feature.partition("__")

    if not name:

        name = prefix

    if prefix in {
        "categorical",
        "high_cardinality"
    }:

        for category in [
            "brand_model",
            "seller_type",
            "transmission",
            "brand",
            "fuel",
            "owner",
            "name"
        ]:

            if name.startswith(
                category + "_"
            ):

                return category

    return name


def analyze_importance(importance):

    pivot = importance.pivot_table(
        index="Feature",
        columns="Outer_Fold",
        values="Importance",
        aggfunc="sum",
        fill_value=0
    )

    summary = pd.DataFrame({
        "Feature": pivot.index,
        "Mean_Importance":
            pivot.mean(axis=1).to_numpy(),
        "SD_Importance":
            pivot.std(axis=1).to_numpy()
    })

    summary["Feature_Group"] = (
        summary["Feature"].map(get_feature_group)
    )

    total = summary["Mean_Importance"].sum()

    assert total > 0

    summary["Importance_Percentage"] = (
        summary["Mean_Importance"] / total * 100
    )

    summary = summary.sort_values(
        "Mean_Importance",
        ascending=False
    )

    grouped = summary.groupby(
        "Feature_Group"
    )["Importance_Percentage"].sum()

    grouped = grouped.sort_values(
        ascending=False
    ).reset_index()

    return summary, grouped


# ============================================================
# 13. LEARNING CURVE DIAGNOSTICS
# ============================================================

def analyze_learning_curves(learning):

    records = []

    for fold, group in learning.groupby(
        "Outer_Fold"
    ):

        best = group.loc[
            group[
                "Validation_MAE_INR"
            ].idxmin()
        ]

        final = group.loc[
            group["Stage"].idxmax()
        ]

        records.append({
            "Outer_Fold": fold,
            "Fitted_Stages": int(final["Stage"]),
            "Diagnostic_Best_Stage":
                int(best["Stage"]),
            "Best_Stage_Validation_MAE_INR":
                best["Validation_MAE_INR"],
            "Final_Stage_Validation_MAE_INR":
                final["Validation_MAE_INR"],
            "Best_Stage_Is_Final":
                best["Stage"] == final["Stage"],
            "Diagnostic_Only": True,
            "Used_For_Model_Selection": False
        })

    return pd.DataFrame(records)


# ============================================================
# 14. EXPLORATORY ENSEMBLE RESEARCH
# ============================================================

def analyze_ensembles(all_predictions):

    model_ids = list(MODEL_ALIASES)

    template = all_predictions[MODEL_ID]

    residuals = pd.DataFrame({
        MODEL_ALIASES[model_id]:
            all_predictions[model_id][
                "Residual_INR"
            ].to_numpy()
        for model_id in model_ids
    })

    residual_correlation = residuals.corr()

    summaries = []

    prediction_frames = []

    weight_records = []

    for size in range(2, len(model_ids) + 1):

        for combination in itertools.combinations(
            model_ids,
            size
        ):

            aliases = [
                MODEL_ALIASES[model_id]
                for model_id in combination
            ]

            ensemble_id = (
                "_".join(aliases) + "_Equal"
            )

            prediction_matrix = np.column_stack([
                all_predictions[model_id][
                    "Predicted_Price_INR"
                ].to_numpy()
                for model_id in combination
            ])

            predictions = prediction_matrix.mean(
                axis=1
            )

            frame = template[[
                "Training_Row_Index",
                "Fold",
                "Actual_Price_INR"
            ]].copy()

            frame["Model_ID"] = ensemble_id

            frame["Predicted_Price_INR"] = (
                predictions
            )

            frame["Residual_INR"] = (
                frame["Actual_Price_INR"]
                - predictions
            )

            frame["Absolute_Error_INR"] = (
                frame["Residual_INR"].abs()
            )

            frame["Percentage_Error"] = (
                frame["Absolute_Error_INR"]
                / frame["Actual_Price_INR"]
                * 100
            )

            summaries.append({
                **summarize_predictions(
                    ensemble_id,
                    frame
                ),
                "Number_of_Models": size,
                "Includes_Raw_GB":
                    MODEL_ID in combination,
                "Exploratory_Only": True
            })

            prediction_frames.append(frame)

            for model_id in combination:

                weight_records.append({
                    "Ensemble_ID": ensemble_id,
                    "Component_Model": model_id,
                    "Weight": 1 / size
                })

    summary = pd.DataFrame(summaries)

    summary = summary.sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    summary.insert(
        0,
        "Rank",
        np.arange(1, len(summary) + 1)
    )

    return (
        summary,
        pd.concat(
            prediction_frames,
            ignore_index=True
        ),
        pd.DataFrame(weight_records),
        residual_correlation
    )


# ============================================================
# 15. RESEARCH FIGURES
# ============================================================

def create_figures(
    individual,
    candidate_summary,
    folds,
    tuned,
    segments,
    grouped_importance,
    learning,
    ensembles,
    correlation,
    paired_folds
):

    sns.set_theme(style="whitegrid")

    # 1. Individual MAE ranking

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=individual,
        x="Mean_MAE_INR",
        y="Model_ID"
    )

    plt.title("Optimized Individual Model MAE")

    save_figure("01_individual_mae.png")

    # 2. RMSE comparison

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=individual.sort_values(
            "Mean_RMSE_INR"
        ),
        x="Mean_RMSE_INR",
        y="Model_ID"
    )

    plt.title("Individual Model RMSE")

    save_figure("02_individual_rmse.png")

    # 3. R2 comparison

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=individual.sort_values(
            "Mean_R2",
            ascending=False
        ),
        x="Mean_R2",
        y="Model_ID"
    )

    plt.title("Mean Cross-Validation R2")

    save_figure("03_individual_r2.png")

    # 4. Candidate performance

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=candidate_summary,
        x="Candidate_ID",
        y="Mean_Inner_MAE_INR",
        order=candidate_summary[
            "Candidate_ID"
        ].tolist()
    )

    plt.title("Hyperparameter Candidate Ranking")

    save_figure("04_candidate_ranking.png")

    # 5. Selection frequency

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=candidate_summary,
        x="Candidate_ID",
        y="Selection_Frequency"
    )

    plt.title("Candidate Selection Stability")

    save_figure("05_candidate_stability.png")

    # 6. Generalization gap

    gap_data = folds.melt(
        id_vars="Outer_Fold",
        value_vars=[
            "Training_MAE_INR",
            "MAE_INR"
        ],
        var_name="Dataset",
        value_name="MAE"
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=gap_data,
        x="Outer_Fold",
        y="MAE",
        hue="Dataset"
    )

    plt.title("Training and Validation MAE")

    save_figure("06_generalization_gap.png")

    # 7. Actual versus predicted

    plt.figure(figsize=(8, 8))

    plt.scatter(
        tuned["Actual_Price_INR"],
        tuned["Predicted_Price_INR"],
        alpha=0.35,
        s=12
    )

    limits = [
        min(
            tuned["Actual_Price_INR"].min(),
            tuned["Predicted_Price_INR"].min()
        ),
        max(
            tuned["Actual_Price_INR"].max(),
            tuned["Predicted_Price_INR"].max()
        )
    ]

    plt.plot(limits, limits, linestyle="--")

    plt.xlabel("Actual Price (INR)")

    plt.ylabel("Predicted Price (INR)")

    plt.title("Actual versus Predicted Prices")

    save_figure("07_actual_vs_predicted.png")

    # 8. Residual distribution

    plt.figure(figsize=(10, 6))

    sns.histplot(
        tuned["Residual_INR"],
        bins=60
    )

    plt.axvline(0, linestyle="--")

    plt.title("OOF Residual Distribution")

    save_figure("08_residual_distribution.png")

    # 9. Residual scatter

    plt.figure(figsize=(10, 6))

    plt.scatter(
        tuned["Actual_Price_INR"],
        tuned["Residual_INR"],
        alpha=0.35,
        s=12
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Actual Price (INR)")

    plt.ylabel("Actual minus Predicted (INR)")

    plt.title("Residuals by Actual Price")

    save_figure("09_residual_scatter.png")

    # 10. Price segment comparison

    selected_segments = segments.loc[
        segments["Model_ID"].isin([
            REFERENCE_MODEL,
            MODEL_ID,
            "Gradient_Boosting_F5_log_tuned"
        ])
    ]

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=selected_segments,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID",
        order=PRICE_LABELS
    )

    plt.xticks(rotation=20)

    plt.title("Raw versus Log Target Segment MAE")

    save_figure("10_price_segment_mae.png")

    # 11. Price segment bias

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=selected_segments,
        x="Price_Segment",
        y="Mean_Error_INR",
        hue="Model_ID",
        order=PRICE_LABELS
    )

    plt.axhline(0, linestyle="--")

    plt.xticks(rotation=20)

    plt.title("Price Segment Prediction Bias")

    save_figure("11_price_segment_bias.png")

    # 12. Grouped feature importance

    plt.figure(figsize=(10, 8))

    sns.barplot(
        data=grouped_importance.head(15),
        x="Importance_Percentage",
        y="Feature_Group"
    )

    plt.title("Grouped Impurity Feature Importance")

    save_figure("12_feature_importance.png")

    # 13. Learning curves

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=learning,
        x="Stage",
        y="Validation_MAE_INR",
        hue="Outer_Fold",
        palette="tab10"
    )

    plt.title("Outer Validation Learning Curves")

    save_figure("13_learning_curves.png")

    # 14. Exploratory ensembles

    plt.figure(figsize=(13, 8))

    sns.barplot(
        data=ensembles.head(15),
        x="Mean_MAE_INR",
        y="Model_ID"
    )

    plt.title("Top Exploratory Equal-Weight Ensembles")

    save_figure("14_ensemble_ranking.png")

    # 15. Residual correlation

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.title("Optimized Model Residual Correlation")

    save_figure("15_residual_correlation.png")

    # 16. Paired fold improvement

    plt.figure(figsize=(12, 7))

    pivot = paired_folds.pivot(
        index="Reference_Model",
        columns="Outer_Fold",
        values="MAE_Reduction_INR"
    )

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn",
        center=0
    )

    plt.title("Paired Fold MAE Reduction")

    save_figure("16_paired_fold_improvement.png")


# ============================================================
# 16. EXPERIMENT VALIDATION
# ============================================================

def validate_experiment(
    X,
    y,
    results,
    candidates,
    tuned,
    references,
    individual,
    segments,
    ensembles,
    ensemble_predictions,
    weights,
    correlation,
    candidate_summary,
    grouped_importance,
    learning_diagnostics,
    paired_rows,
    paired_folds,
    before,
    after,
    previous_integrity
):

    checks = []

    def check(name, condition):

        checks.append({
            "Test": name,
            "Passed": bool(condition)
        })

    check(
        "Expected training records",
        len(X) == EXPECTED_RECORDS
    )

    check(
        "Expected input features",
        X.shape[1] == EXPECTED_FEATURES
    )

    check(
        "Positive target",
        (y > 0).all()
    )

    check(
        "Target excluded",
        "selling_price" not in X.columns
    )

    check(
        "Previous source integrity",
        previous_integrity["Passed"].all()
    )

    check(
        "Current sources unchanged",
        before.equals(after)
    )

    check(
        "Expected candidate count",
        len(candidates) == N_CANDIDATES
    )

    check(
        "Unique candidates",
        not candidates[
            list(PARAMETER_SPACE)
        ].duplicated().any()
    )

    check(
        "Original candidate included",
        candidates["Is_Original"].sum() == 1
    )

    check(
        "Expected outer folds",
        len(results["folds"]) == OUTER_FOLDS
    )

    check(
        "Expected inner audits",
        len(results["splits"])
        == OUTER_FOLDS * INNER_FOLDS
    )

    check(
        "Nested split isolation",
        results["splits"]["Passed"].all()
    )

    check(
        "Expected search records",
        len(results["search"])
        == OUTER_FOLDS * N_CANDIDATES
    )

    check(
        "Complete candidates per fold",
        results["search"].groupby(
            "Outer_Fold"
        ).size().eq(N_CANDIDATES).all()
    )

    check(
        "One selected candidate per fold",
        results["search"].groupby(
            "Outer_Fold"
        )["Selected"].sum().eq(1).all()
    )

    check(
        "Inner search no worse than baseline",
        (
            results["parameters"][
                "Selected_Inner_MAE_INR"
            ]
            <= results["parameters"][
                "Original_Inner_MAE_INR"
            ] + 1e-6
        ).all()
    )

    check(
        "Complete OOF predictions",
        len(tuned) == EXPECTED_RECORDS
    )

    check(
        "Unique OOF positions",
        tuned["Training_Row_Index"].is_unique
    )

    check(
        "OOF row alignment",
        np.array_equal(
            tuned["Training_Row_Index"],
            np.arange(EXPECTED_RECORDS)
        )
    )

    check(
        "Actual prices match",
        np.array_equal(
            tuned["Actual_Price_INR"],
            y.to_numpy()
        )
    )

    check(
        "Finite predictions",
        np.isfinite(
            tuned["Predicted_Price_INR"]
        ).all()
    )

    check(
        "Residual reconstruction",
        np.allclose(
            tuned["Residual_INR"],
            tuned["Actual_Price_INR"]
            - tuned["Predicted_Price_INR"]
        )
    )

    check(
        "Absolute error reconstruction",
        np.allclose(
            tuned["Absolute_Error_INR"],
            tuned["Residual_INR"].abs()
        )
    )

    check(
        "Mean and pooled MAE agreement",
        np.isclose(
            results["folds"]["MAE_INR"].mean(),
            tuned["Absolute_Error_INR"].mean()
        )
    )

    original = summarize_predictions(
        REFERENCE_MODEL,
        references[REFERENCE_MODEL]
    )

    check(
        "Original GB F5 raw benchmark reproduced",
        np.isclose(
            original["Mean_MAE_INR"],
            87265.98703634732,
            atol=1e-5,
            rtol=1e-9
        )
    )

    check(
        "Seven individual models compared",
        len(individual) == 7
    )

    check(
        "Complete paired row comparisons",
        len(paired_rows)
        == EXPECTED_RECORDS * 6
    )

    check(
        "Complete paired fold comparisons",
        len(paired_folds) == 30
    )

    check(
        "Complete price segment coverage",
        len(segments) == 35
    )

    check(
        "Price segment records preserved",
        segments.groupby(
            "Model_ID"
        )["Records"].sum().eq(
            EXPECTED_RECORDS
        ).all()
    )

    check(
        "Candidate summary complete",
        len(candidate_summary) == N_CANDIDATES
    )

    check(
        "Candidate selection frequency",
        candidate_summary[
            "Selection_Frequency"
        ].sum() == OUTER_FOLDS
    )

    check(
        "Finite feature importance",
        np.isfinite(
            results["importance"]["Importance"]
        ).all()
    )

    check(
        "Nonnegative feature importance",
        (
            results["importance"]["Importance"]
            >= 0
        ).all()
    )

    check(
        "Grouped importance normalization",
        np.isclose(
            grouped_importance[
                "Importance_Percentage"
            ].sum(),
            100
        )
    )

    check(
        "Learning curves diagnostic only",
        learning_diagnostics[
            "Diagnostic_Only"
        ].all()
        and not learning_diagnostics[
            "Used_For_Model_Selection"
        ].any()
    )

    check(
        "Fifty-seven exploratory ensembles",
        len(ensembles) == 57
    )

    check(
        "Complete ensemble predictions",
        len(ensemble_predictions)
        == 57 * EXPECTED_RECORDS
    )

    check(
        "Ensemble weights sum to one",
        np.allclose(
            weights.groupby(
                "Ensemble_ID"
            )["Weight"].sum(),
            1
        )
    )

    check(
        "Finite residual correlations",
        np.isfinite(
            correlation.to_numpy()
        ).all()
    )

    previous_blend = ensembles.loc[
        ensembles["Model_ID"]
        == "Ridge_GB_XGB_Equal"
    ]

    check(
        "Previous best blend reproduced",
        len(previous_blend) == 1
        and np.isclose(
            previous_blend.iloc[0][
                "Mean_MAE_INR"
            ],
            71686.653705,
            atol=0.01,
            rtol=0
        )
    )

    check(
        "Original fold assignments retained",
        all(
            np.array_equal(
                frame["Fold"],
                tuned["Fold"]
            )
            for frame in references.values()
        )
    )

    return pd.DataFrame(checks)


# ============================================================
# 17. MAIN EXPERIMENT
# ============================================================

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

    print("=" * 80)

    print("INTELLIGENT USED CAR PRICE PREDICTION")

    print(
        "PHASE 7.1F: "
        "GRADIENT BOOSTING F5 RAW OPTIMIZATION"
    )

    print("=" * 80)

    print("\nVerifying research sources...")

    previous_integrity = verify_previous_manifest()

    fingerprints_before = (
        capture_source_fingerprints()
    )

    save_csv(
        previous_integrity,
        "previous_source_integrity.csv"
    )

    save_csv(
        fingerprints_before,
        "optimization_source_manifest.csv"
    )

    dataset = load_training_data()

    X, y = prepare_xy(
        dataset,
        configuration=FEATURE_CONFIGURATION
    )

    X = X.reset_index(drop=True)

    y = y.reset_index(drop=True)

    assert X.shape == (
        EXPECTED_RECORDS,
        EXPECTED_FEATURES
    )

    assert (y > 0).all()

    outer_splits = list(
        get_verified_cv_splits(X, y)
    )

    fold_assignments = np.zeros(
        len(X),
        dtype=int
    )

    for fold, (
        train_index,
        validation_index
    ) in enumerate(outer_splits, start=1):

        assert len(
            np.intersect1d(
                train_index,
                validation_index
            )
        ) == 0

        assert (
            fold_assignments[validation_index] == 0
        ).all()

        fold_assignments[validation_index] = fold

    assert (fold_assignments > 0).all()

    print(f"\nTraining records: {len(X)}")

    print(f"Input features: {X.shape[1]}")

    print(f"Target mode: {TARGET_MODE}")

    references = load_reference_predictions(
        y.to_numpy(),
        fold_assignments
    )

    # Validate known benchmarks before expensive training.

    expected_maes = {
        REFERENCE_MODEL: 87265.98703634732,
        "Ridge_F6_log_tuned": 77134.904787,
        "Random_Forest_F6_log_tuned": 78082.226463,
        "Gradient_Boosting_F5_log_tuned": 74244.790126,
        "XGBoost_F5_log_tuned": 74849.449402,
        "LightGBM_F6_log_tuned": 75445.501372
    }

    for model_id, expected in expected_maes.items():

        actual_mae = references[model_id][
            "Absolute_Error_INR"
        ].mean()

        assert np.isclose(
            actual_mae,
            expected,
            atol=0.01,
            rtol=0
        ), f"Benchmark mismatch: {model_id}"

    candidates, search_grid = (
        generate_candidates()
    )

    save_csv(
        candidates,
        "sampled_hyperparameter_candidates.csv"
    )

    save_json({
        "Experiment": EXPERIMENT_ID,
        "Model_ID": MODEL_ID,
        "Feature_Configuration":
            FEATURE_CONFIGURATION,
        "Target_Mode": TARGET_MODE,
        "Random_State": RANDOM_STATE,
        "Inner_Random_State": RANDOM_STATE,
        "Outer_Folds": OUTER_FOLDS,
        "Inner_Folds": INNER_FOLDS,
        "Candidates": N_CANDIDATES,
        "Parameter_Space": PARAMETER_SPACE,
        "Original_Parameters": ORIGINAL_PARAMETERS,
        "Primary_Metric": "MAE_INR",
        "Prediction_Clipping": False,
        "Reserved_Test_Used": False,
        "Ensembles_Exploratory_Only": True
    }, "optimization_settings.json")

    print(f"\nSearch candidates: {N_CANDIDATES}")

    print("Expected inner fits: 375")

    print("Expected outer refits: 5")

    print("Expected total fits: 380")

    results = run_nested_optimization(
        X,
        y,
        outer_splits,
        candidates,
        search_grid
    )

    tuned = normalize_predictions(
        results["predictions"],
        MODEL_ID,
        y.to_numpy(),
        fold_assignments
    )

    # Save expensive training outputs immediately.

    save_csv(
        tuned,
        "optimized_oof_predictions.csv"
    )

    output_names = {
        "folds": "optimized_fold_results.csv",
        "search": "hyperparameter_search_results.csv",
        "parameters": "best_parameters_by_fold.csv",
        "splits": "nested_split_validation.csv",
        "warnings": "training_warnings.csv",
        "importance": "fold_feature_importance.csv",
        "learning": "boosting_learning_curves.csv"
    }

    for key, filename in output_names.items():

        save_csv(results[key], filename)

    tuned_summary = summarize_predictions(
        MODEL_ID,
        tuned
    )

    tuned_summary.update({
        "Algorithm": "Gradient_Boosting",
        "Feature_Configuration":
            FEATURE_CONFIGURATION,
        "Target_Mode": TARGET_MODE,
        "Training_MAE_INR":
            results["folds"][
                "Training_MAE_INR"
            ].mean(),
        "MAE_Generalization_Gap_INR":
            results["folds"][
                "MAE_Generalization_Gap_INR"
            ].mean()
    })

    save_csv(
        pd.DataFrame([tuned_summary]),
        "optimized_model_summary.csv"
    )

    all_predictions = {
        **references,
        MODEL_ID: tuned
    }

    individual = pd.DataFrame([
        summarize_predictions(model_id, frame)
        for model_id, frame
        in all_predictions.items()
    ])

    individual = individual.sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    individual.insert(
        0,
        "Rank",
        np.arange(1, len(individual) + 1)
    )

    save_csv(
        individual,
        "individual_model_comparison.csv"
    )

    candidate_summary, effects = (
        analyze_candidates(
            results["search"],
            candidates
        )
    )

    segments = analyze_price_segments(
        all_predictions
    )

    paired_rows, paired_folds = (
        compare_paired_predictions(
            tuned,
            references
        )
    )

    metric_comparison = compare_metrics(
        individual
    )

    importance, grouped_importance = (
        analyze_importance(
            results["importance"]
        )
    )

    learning_diagnostics = (
        analyze_learning_curves(
            results["learning"]
        )
    )

    (
        ensembles,
        ensemble_predictions,
        weights,
        correlation
    ) = analyze_ensembles(
        all_predictions
    )

    reports = {
        "candidate_performance_summary.csv":
            candidate_summary,
        "hyperparameter_effects.csv":
            effects,
        "price_segment_comparison.csv":
            segments,
        "paired_prediction_comparison.csv":
            paired_rows,
        "paired_fold_comparison.csv":
            paired_folds,
        "benchmark_metric_comparison.csv":
            metric_comparison,
        "optimized_feature_importance.csv":
            importance,
        "grouped_feature_importance.csv":
            grouped_importance,
        "learning_curve_diagnostics.csv":
            learning_diagnostics,
        "exploratory_ensemble_analysis.csv":
            ensembles,
        "exploratory_ensemble_predictions.csv":
            ensemble_predictions,
        "exploratory_ensemble_weights.csv":
            weights
    }

    for filename, frame in reports.items():

        save_csv(frame, filename)

    correlation.to_csv(
        REPORT_DIR / "residual_correlation.csv"
    )

    fingerprints_after = (
        capture_source_fingerprints()
    )

    validation = validate_experiment(
        X,
        y,
        results,
        candidates,
        tuned,
        references,
        individual,
        segments,
        ensembles,
        ensemble_predictions,
        weights,
        correlation,
        candidate_summary,
        grouped_importance,
        learning_diagnostics,
        paired_rows,
        paired_folds,
        fingerprints_before,
        fingerprints_after,
        previous_integrity
    )

    save_csv(
        validation,
        "optimization_validation.csv"
    )

    failed = validation.loc[
        ~validation["Passed"]
    ]

    assert failed.empty, (
        "Experiment validation failed:\n"
        + failed.to_string(index=False)
    )

    create_figures(
        individual,
        candidate_summary,
        results["folds"],
        tuned,
        segments,
        grouped_importance,
        results["learning"],
        ensembles,
        correlation,
        paired_folds
    )

    original = summarize_predictions(
        REFERENCE_MODEL,
        references[REFERENCE_MODEL]
    )

    original_mae = original["Mean_MAE_INR"]

    optimized_mae = tuned_summary["Mean_MAE_INR"]

    improvement = (
        (original_mae - optimized_mae)
        / original_mae * 100
    )

    original_pairs = paired_rows.loc[
        paired_rows["Reference_Model"]
        == REFERENCE_MODEL
    ]

    original_folds = paired_folds.loc[
        paired_folds["Reference_Model"]
        == REFERENCE_MODEL
    ]

    original_metrics = metric_comparison.loc[
        metric_comparison["Reference_Model"]
        == REFERENCE_MODEL
    ]

    best_raw_ensemble = ensembles.loc[
        ensembles["Includes_Raw_GB"]
    ].iloc[0]

    best_ensemble = ensembles.iloc[0]

    summary = {
        "Experiment": EXPERIMENT_ID,
        "Model": MODEL_ID,
        "Training Records": len(X),
        "Input Features": X.shape[1],
        "Feature Configuration":
            FEATURE_CONFIGURATION,
        "Target Mode": TARGET_MODE,
        "Search Candidates": N_CANDIDATES,
        "Outer Folds": OUTER_FOLDS,
        "Inner Folds": INNER_FOLDS,
        "Inner Model Fits": 375,
        "Outer Refits": 5,
        "Total Model Fits": 380,
        "Search Result Records":
            len(results["search"]),
        "OOF Predictions": len(tuned),
        "Previous Source Fingerprints":
            len(previous_integrity),
        "Current Source Fingerprints":
            len(fingerprints_before),
        "Best Aggregated Candidate":
            int(candidate_summary.iloc[0][
                "Candidate_ID"
            ]),
        "Best Aggregated Inner MAE INR":
            candidate_summary.iloc[0][
                "Mean_Inner_MAE_INR"
            ],
        "Original GB F5 Raw MAE INR":
            original_mae,
        "Optimized GB F5 Raw MAE INR":
            optimized_mae,
        "Original GB F5 Raw RMSE INR":
            original["Mean_RMSE_INR"],
        "Optimized GB F5 Raw RMSE INR":
            tuned_summary["Mean_RMSE_INR"],
        "Optimized Mean R2":
            tuned_summary["Mean_R2"],
        "Optimized MAPE Percentage":
            tuned_summary["OOF_MAPE_Percentage"],
        "Optimized Premium MAE INR":
            tuned_summary["Premium_MAE_INR"],
        "Optimized Premium Mean Error INR":
            tuned_summary["Premium_Mean_Error_INR"],
        "Optimized Mean Error INR":
            tuned_summary["Mean_Error_INR"],
        "Within 20 Percent":
            tuned_summary["Within_20_Percent"],
        "Severe Error Percentage":
            tuned_summary["Severe_Error_Percentage"],
        "Negative Predictions":
            tuned_summary["Negative_Predictions"],
        "Zero Predictions":
            tuned_summary["Zero_Predictions"],
        "Training MAE INR":
            tuned_summary["Training_MAE_INR"],
        "Generalization Gap INR":
            tuned_summary[
                "MAE_Generalization_Gap_INR"
            ],
        "MAE Improvement Percentage":
            improvement,
        "Beats Original GB F5 Raw":
            optimized_mae < original_mae,
        "Beats Optimized GB F5 Log":
            optimized_mae
            < expected_maes[
                "Gradient_Boosting_F5_log_tuned"
            ],
        "Outer Folds Improved":
            int(original_folds["Improved"].sum()),
        "Vehicles Improved Percentage":
            original_pairs["Improved"].mean() * 100,
        "Benchmark Metrics Improved":
            int(
                original_metrics["Status"]
                .eq("Improved").sum()
            ),
        "Benchmark Metrics Equal":
            int(
                original_metrics["Status"]
                .eq("Equal").sum()
            ),
        "Benchmark Metrics Worse":
            int(
                original_metrics["Status"]
                .eq("Worse").sum()
            ),
        "Learning Curve Records":
            len(results["learning"]),
        "Feature Importance Records":
            len(results["importance"]),
        "Exploratory Ensembles": len(ensembles),
        "Best Exploratory Ensemble":
            best_ensemble["Model_ID"],
        "Best Exploratory Ensemble MAE INR":
            best_ensemble["Mean_MAE_INR"],
        "Best Raw GB Ensemble":
            best_raw_ensemble["Model_ID"],
        "Best Raw GB Ensemble MAE INR":
            best_raw_ensemble["Mean_MAE_INR"],
        "Validation Tests Passed":
            int(validation["Passed"].sum()),
        "Training Warnings":
            len(results["warnings"]),
        "Research Figures Generated": 16,
        "Dataset Modified": False,
        "Previous Reports Modified": False,
        "Reserved Test Dataset Accessed": False,
        "Final Model Selected": False,
        "Final Ensemble Selected": False,
        "Production Model Saved": False,
        "Total Runtime Seconds":
            time.perf_counter() - start
    }

    summary_frame = pd.DataFrame(
        list(summary.items()),
        columns=["Metric", "Value"]
    )

    save_csv(
        summary_frame,
        "optimization_experiment_summary.csv"
    )

    report = f"""# Gradient Boosting F5 Raw Optimization

## Experiment

- Experiment: {EXPERIMENT_ID}
- Model: {MODEL_ID}
- Training records: {len(X)}
- Input features: {X.shape[1]}
- Target transformation: None
- Nested cross-validation: 5 outer and 3 inner folds
- Total model fits: 380

## Results

- Original MAE: INR {original_mae:,.2f}
- Optimized MAE: INR {optimized_mae:,.2f}
- MAE reduction: {improvement:.4f}%
- Optimized RMSE: INR {tuned_summary['Mean_RMSE_INR']:,.2f}
- Mean CV R2: {tuned_summary['Mean_R2']:.6f}
- Premium MAE: INR {tuned_summary['Premium_MAE_INR']:,.2f}
- Negative predictions: {tuned_summary['Negative_Predictions']}

## Exploratory ensemble research

- Ensembles evaluated: {len(ensembles)}
- Best ensemble: {best_ensemble['Model_ID']}
- Best ensemble MAE: INR {best_ensemble['Mean_MAE_INR']:,.2f}
- Best ensemble containing raw GB: {best_raw_ensemble['Model_ID']}
- Its MAE: INR {best_raw_ensemble['Mean_MAE_INR']:,.2f}

## Research integrity

- Validation checks passed: {validation['Passed'].sum()}
- Previous source fingerprints verified: {len(previous_integrity)}
- Current source fingerprints verified: {len(fingerprints_before)}
- Reserved test dataset not accessed.
- No production model selected or saved.

## Limitations

- Hyperparameter selection is based on MAE.
- Raw-target squared-error training may produce negative predictions.
- Predictions are not clipped in this experiment.
- Learning curves are diagnostic only.
- Feature importance does not establish causality.
- Repeated development-fold comparisons may introduce selection optimism.
- Exploratory ensemble rankings are not independent test results.
- Historical dataset prices do not establish current market values.
"""

    (
        REPORT_DIR
        / "GRADIENT_BOOSTING_RAW_F5_REPORT.md"
    ).write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "GRADIENT BOOSTING F5 RAW "
        "OPTIMIZATION COMPLETED"
    )

    print("=" * 80)

    print(
        summary_frame.to_string(index=False)
    )

    print("\nINDIVIDUAL MODEL RANKING")

    print(
        individual[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2"
        ]].to_string(index=False)
    )

    print("\nTOP EXPLORATORY ENSEMBLES")

    print(
        ensembles[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "OOF_R2"
        ]].head(10).to_string(index=False)
    )

    print("\nReports saved to:")

    print(REPORT_DIR)

    print(
        "\nReserved test dataset remains untouched."
    )


if __name__ == "__main__":

    main()
