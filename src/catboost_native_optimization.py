
import argparse
import hashlib
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import catboost

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold, ParameterSampler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy
)

from baseline_training import get_verified_cv_splits

import catboost_native_training as native

from gradient_boosting_raw_f5_optimization import (
    verify_previous_manifest
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = (
    ROOT
    / "reports"
    / "optimization"
    / "catboost_native"
)

FIGURE_DIR = REPORT_DIR / "figures"

CHECKPOINT_DIR = REPORT_DIR / "checkpoints"

TRAIN_PATH = (
    ROOT
    / "data"
    / "processed"
    / "train_physics_validated_features.csv"
)

COMPLETE_OOF_PATH = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "complete_oof_predictions.csv"
)

EXPERIMENT_ID = "E05-CatBoost-Native"

MODEL_ID = "CatBoost_Native_F6_log_tuned"

ORIGINAL_MODEL_ID = "CatBoost_Native_F6_log"

STANDARD_MODEL_ID = "CatBoost_F6_log"

FEATURE_CONFIGURATION = "F6"

TARGET_MODE = "log"

RANDOM_STATE = 42

EXPECTED_RECORDS = 5540

EXPECTED_FEATURES = 29

OUTER_FOLDS = 5

INNER_FOLDS = 3

N_CANDIDATES = 25

CATEGORICAL_FEATURES = [
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "brand_model",
    "name"
]

PREVIOUS_BEST_ENSEMBLE = (
    "Ridge_GB_GBRawF2_Equal"
)

PREVIOUS_BEST_ENSEMBLE_MAE = (
    71493.859782539
)


# ==========================================================
# 2. HISTORICAL BENCHMARKS
# ==========================================================

REFERENCE_MODELS = [
    (
        "Ridge",
        "ridge",
        "Ridge_F6_log_tuned",
        77134.90478663542
    ),
    (
        "RF",
        "random_forest",
        "Random_Forest_F6_log_tuned",
        78082.22646279757
    ),
    (
        "GB",
        "gradient_boosting",
        "Gradient_Boosting_F5_log_tuned",
        74244.79012628451
    ),
    (
        "XGB",
        "xgboost",
        "XGBoost_F5_log_tuned",
        74849.44940207581
    ),
    (
        "LGBM",
        "lightgbm",
        "LightGBM_F6_log_tuned",
        75445.50137233321
    ),
    (
        "GBRaw",
        "gradient_boosting_raw_f5",
        "Gradient_Boosting_F5_raw_tuned",
        76528.49544349557
    ),
    (
        "GBRawF2",
        "gradient_boosting_raw_f2",
        "Gradient_Boosting_F2_raw_tuned",
        77201.11996098685
    )
]

ORIGINAL_BENCHMARKS = {
    ORIGINAL_MODEL_ID: 88148.43227088358,
    STANDARD_MODEL_ID: 90336.28360957438
}


# ==========================================================
# 3. ORIGINAL CATBOOST PARAMETERS
# ==========================================================

DEFAULT_PARAMETERS = {
    "iterations": 200,
    "learning_rate": 0.05,
    "depth": 3,
    "l2_leaf_reg": 3.0,
    "loss_function": "RMSE",
    "random_seed": RANDOM_STATE,
    "thread_count": 1,
    "task_type": "CPU",
    "grow_policy": "SymmetricTree",
    "boosting_type": "Plain",
    "allow_writing_files": False,
    "verbose": False
}


# ==========================================================
# 4. HYPERPARAMETER SEARCH SPACE
# ==========================================================

PARAMETER_SPACE = {
    "iterations": [400, 800, 1200, 1600],
    "learning_rate": [0.02, 0.05, 0.10],
    "depth": [3, 4, 5, 6],
    "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
    "random_strength": [0.0, 0.5, 1.0, 2.0],
    "bagging_temperature": [0.0, 0.5, 1.0],
    "one_hot_max_size": [2, 5, 10]
}

TRAINING_WARNINGS = []


# ==========================================================
# 5. GENERAL UTILITIES
# ==========================================================

def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def save_csv(data, filename):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    destination = REPORT_DIR / filename

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    data.to_csv(
        temporary,
        index=False
    )

    temporary.replace(destination)


def json_converter(value):

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Unsupported JSON type: {type(value)}"
    )


def save_json(data, destination):

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            default=json_converter,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(destination)


def sha256_file(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            hasher.update(block)

    return hasher.hexdigest()


def capture_fingerprints(paths):

    fingerprints = {}

    for path in sorted(
        set(paths),
        key=lambda p: str(p)
    ):

        require(
            path.exists(),
            f"Missing source: {path}"
        )

        relative_path = (
            path.resolve()
            .relative_to(ROOT)
            .as_posix()
        )

        fingerprints[relative_path] = (
            sha256_file(path)
        )

    return fingerprints


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================================
# 6. HYPERPARAMETER GENERATION
# ==========================================================

def generate_candidates():

    original = dict(
        getattr(
            native,
            "MODEL_PARAMETERS",
            DEFAULT_PARAMETERS
        )
    )

    require(
        original.get("iterations") == 200,
        "Unexpected original CatBoost iterations"
    )

    require(
        original.get("depth") == 3,
        "Unexpected original CatBoost depth"
    )

    require(
        original.get("learning_rate") == 0.05,
        "Unexpected original learning rate"
    )

    require(
        original.get("task_type", "CPU") == "CPU",
        "CPU CatBoost expected"
    )

    require(
        not any(
            key in original
            for key in [
                "early_stopping_rounds",
                "od_type",
                "od_wait"
            ]
        ),
        "Unexpected early stopping configuration"
    )

    original.update(
        allow_writing_files=False,
        verbose=False
    )

    candidates = [original]

    sampled = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=N_CANDIDATES - 1,
            random_state=RANDOM_STATE
        )
    )

    for parameters in sampled:

        candidate = original.copy()

        candidate.pop("subsample", None)

        candidate.update(parameters)

        candidate["bootstrap_type"] = "Bayesian"

        candidates.append(candidate)

    require(
        len(candidates) == N_CANDIDATES,
        "Incorrect candidate count"
    )

    unique_candidates = {
        json.dumps(
            p,
            sort_keys=True,
            default=json_converter
        )
        for p in candidates
    }

    require(
        len(unique_candidates) == N_CANDIDATES,
        "Duplicate candidates detected"
    )

    candidate_table = pd.DataFrame([
        {
            "Candidate_ID": i,
            "Is_Original": i == 1,
            **parameters
        }
        for i, parameters in enumerate(
            candidates,
            start=1
        )
    ])

    return candidates, candidate_table


# ==========================================================
# 7. EVALUATION METRICS
# ==========================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    require(
        np.isfinite(predicted).all(),
        "Nonfinite predictions detected"
    )

    residual = predicted - actual

    absolute_error = np.abs(residual)

    percentage_error = (
        absolute_error / actual
    ) * 100

    return {
        "MAE_INR": float(
            mean_absolute_error(
                actual,
                predicted
            )
        ),

        "RMSE_INR": float(
            np.sqrt(
                mean_squared_error(
                    actual,
                    predicted
                )
            )
        ),

        "R2": float(
            r2_score(
                actual,
                predicted
            )
        ),

        "MAPE_Percentage": float(
            percentage_error.mean()
        ),

        "Median_AE_INR": float(
            np.median(absolute_error)
        ),

        "Mean_Error_INR": float(
            residual.mean()
        ),

        "Absolute_Mean_Bias_INR": float(
            abs(residual.mean())
        ),

        "Within_10_Percent": float(
            (percentage_error <= 10).mean()
            * 100
        ),

        "Within_20_Percent": float(
            (percentage_error <= 20).mean()
            * 100
        ),

        "Within_30_Percent": float(
            (percentage_error <= 30).mean()
            * 100
        ),

        "Severe_Error_Percentage": float(
            (percentage_error > 50).mean()
            * 100
        ),

        "Negative_Predictions": int(
            (predicted < 0).sum()
        ),

        "Zero_Predictions": int(
            (predicted == 0).sum()
        )
    }


# ==========================================================
# 8. OOF PREDICTION UTILITIES
# ==========================================================

def make_prediction_frame(
    model_id,
    positions,
    folds,
    actual,
    predicted
):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    residual = predicted - actual

    absolute_error = np.abs(residual)

    return pd.DataFrame({
        "Model_ID": model_id,

        "Row_Position": positions,

        "Fold": folds,

        "Actual_Price_INR": actual,

        "Predicted_Price_INR": predicted,

        "Residual_INR": residual,

        "Error_INR": residual,

        "Absolute_Error_INR": absolute_error,

        "Absolute_Percentage_Error": (
            absolute_error / actual
        ) * 100
    })


def normalize_predictions(
    frame,
    model_id,
    actual,
    folds
):

    frame = frame.copy()

    if "Model_ID" in frame.columns:

        matching = (
            frame["Model_ID"]
            .astype(str)
            .eq(model_id)
        )

        require(
            matching.any(),
            f"Model ID not found: {model_id}"
        )

        frame = frame.loc[matching].copy()

    aliases = {
        "Row_Position": [
            "Row_Position",
            "Training_Row_Index",
            "Row_Index",
            "Row_ID",
            "Record_Index"
        ],

        "Fold": [
            "Fold",
            "Outer_Fold",
            "CV_Fold"
        ],

        "Actual_Price_INR": [
            "Actual_Price_INR",
            "Actual_Price",
            "Actual"
        ],

        "Predicted_Price_INR": [
            "Predicted_Price_INR",
            "Predicted_Price",
            "Prediction_INR",
            "Predicted"
        ]
    }

    for destination, possible in aliases.items():

        if destination in frame.columns:
            continue

        available = [
            column
            for column in possible
            if column in frame.columns
        ]

        require(
            len(available) == 1,
            f"{model_id}: missing or ambiguous "
            f"column {destination}"
        )

        frame = frame.rename(
            columns={
                available[0]: destination
            }
        )

    required_columns = [
        "Row_Position",
        "Fold",
        "Actual_Price_INR",
        "Predicted_Price_INR"
    ]

    require(
        len(frame) == len(actual),
        f"Incorrect OOF record count: {model_id}"
    )

    for column in required_columns:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise"
        )

        require(
            np.isfinite(frame[column]).all(),
            f"Invalid values in {column}"
        )

    frame = (
        frame.sort_values("Row_Position")
        .reset_index(drop=True)
    )

    require(
        np.array_equal(
            frame["Row_Position"],
            np.arange(len(actual))
        ),
        f"Row alignment failed: {model_id}"
    )

    require(
        np.array_equal(
            frame["Fold"],
            folds
        ),
        f"Fold alignment failed: {model_id}"
    )

    require(
        np.allclose(
            frame["Actual_Price_INR"],
            actual,
            rtol=0,
            atol=0.000001
        ),
        f"Actual price alignment failed: {model_id}"
    )

    predictions = (
        frame["Predicted_Price_INR"]
        .to_numpy(dtype=float)
    )

    require(
        (predictions > 0).all(),
        f"Nonpositive predictions: {model_id}"
    )

    return predictions


# ==========================================================
# 9. HISTORICAL SOURCE LOADING
# ==========================================================

def locate_prediction_file(directory):

    base = (
        ROOT
        / "reports"
        / "optimization"
        / directory
    )

    possible = [
        base / "optimized_oof_predictions.csv",
        base / "tuned_oof_predictions.csv",
        base / "ridge_oof_predictions.csv"
    ]

    for path in possible:

        if path.exists():
            return path

    raise FileNotFoundError(
        f"No finalized OOF file in {base}"
    )


def load_reference_predictions(
    actual,
    folds,
    source_paths
):

    references = {}

    complete = pd.read_csv(
        COMPLETE_OOF_PATH
    )

    for model_id, expected_mae in (
        ORIGINAL_BENCHMARKS.items()
    ):

        predictions = normalize_predictions(
            complete,
            model_id,
            actual,
            folds
        )

        observed = mean_absolute_error(
            actual,
            predictions
        )

        require(
            np.isclose(
                expected_mae,
                observed,
                atol=0.05,
                rtol=0
            ),
            f"Original benchmark mismatch: {model_id}"
        )

        references[model_id] = predictions

        print(
            f"Verified {model_id}: "
            f"MAE INR {observed:,.2f}"
        )

    del complete

    for (
        alias,
        directory,
        model_id,
        expected_mae
    ) in REFERENCE_MODELS:

        frame = pd.read_csv(
            source_paths[model_id]
        )

        predictions = normalize_predictions(
            frame,
            model_id,
            actual,
            folds
        )

        observed = mean_absolute_error(
            actual,
            predictions
        )

        require(
            np.isclose(
                expected_mae,
                observed,
                atol=0.01,
                rtol=0
            ),
            f"Benchmark mismatch: {model_id}"
        )

        references[model_id] = predictions

        print(
            f"Verified {model_id}: "
            f"MAE INR {observed:,.2f}"
        )

    return references


# ==========================================================
# 10. NATIVE CATBOOST PREPROCESSING
# ==========================================================

def preprocess_fold(
    X,
    train_index,
    validation_index
):

    X_train = X.iloc[train_index]

    X_validation = X.iloc[validation_index]

    preprocessor = (
        native.NativeCatBoostPreprocessor(
            configuration="F6"
        )
    )

    # IMPORTANT:
    # This preprocessor accepts X only.
    # Do not pass y to fit().

    preprocessor.fit(X_train)

    train_processed = (
        preprocessor.transform(X_train)
    )

    validation_processed = (
        preprocessor.transform(X_validation)
    )

    require(
        isinstance(
            train_processed,
            pd.DataFrame
        ),
        "Training output is not a DataFrame"
    )

    require(
        isinstance(
            validation_processed,
            pd.DataFrame
        ),
        "Validation output is not a DataFrame"
    )

    require(
        train_processed.index.equals(
            X_train.index
        ),
        "Training index changed"
    )

    require(
        validation_processed.index.equals(
            X_validation.index
        ),
        "Validation index changed"
    )

    require(
        train_processed.shape[1]
        == EXPECTED_FEATURES,
        "Unexpected transformed feature count"
    )

    require(
        train_processed.columns.equals(
            validation_processed.columns
        ),
        "Feature order mismatch"
    )

    categorical_columns = list(
        preprocessor.categorical_columns
    )

    require(
        set(categorical_columns)
        == set(CATEGORICAL_FEATURES),
        "Unexpected categorical columns"
    )

    for frame in [
        train_processed,
        validation_processed
    ]:

        require(
            not frame[
                categorical_columns
            ].isna().any().any(),
            "Missing categorical values"
        )

        for column in categorical_columns:

            require(
                frame[column].map(
                    lambda value: isinstance(
                        value,
                        str
                    )
                ).all(),
                f"Non-string category: {column}"
            )

        numerical = frame.drop(
            columns=categorical_columns
        )

        require(
            np.isfinite(
                numerical.to_numpy(
                    dtype=float
                )
            ).all(),
            "Nonfinite numerical features"
        )

    return (
        train_processed,
        validation_processed,
        categorical_columns
    )


# ==========================================================
# 11. MODEL FITTING
# ==========================================================

def fit_catboost(
    X_train,
    X_validation,
    y_train,
    categorical_columns,
    parameters,
    outer_fold,
    inner_fold,
    candidate_id
):

    start = time.perf_counter()

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter("always")

        model = CatBoostRegressor(
            **parameters
        )

        model.fit(
            X_train,
            np.log(y_train),
            cat_features=categorical_columns,
            use_best_model=False
        )

        predictions = np.exp(
            np.asarray(
                model.predict(X_validation),
                dtype=float
            )
        )

    for warning in captured:

        TRAINING_WARNINGS.append({
            "Outer_Fold": outer_fold,
            "Inner_Fold": inner_fold,
            "Candidate_ID": candidate_id,
            "Category": (
                warning.category.__name__
            ),
            "Message": str(warning.message)
        })

    require(
        np.isfinite(predictions).all(),
        "Nonfinite CatBoost predictions"
    )

    require(
        (predictions > 0).all(),
        "Nonpositive CatBoost predictions"
    )

    require(
        model.tree_count_
        == parameters["iterations"],
        "Unexpected fitted tree count"
    )

    elapsed = (
        time.perf_counter() - start
    )

    return model, predictions, elapsed


# ==========================================================
# 12. NESTED CROSS-VALIDATION
# ==========================================================

def optimize_outer_fold(
    X,
    y,
    outer_train,
    outer_validation,
    fold,
    candidates
):

    search_results = []

    inner_results = []

    split_records = []

    prepared_splits = []

    warning_start = len(
        TRAINING_WARNINGS
    )

    inner_cv = KFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    coverage = np.zeros(
        len(outer_train),
        dtype=int
    )

    # ------------------------------------------------------
    # Fit preprocessing separately in each inner fold.
    # ------------------------------------------------------

    for inner_fold, (
        inner_train,
        inner_validation
    ) in enumerate(
        inner_cv.split(outer_train),
        start=1
    ):

        train_index = (
            outer_train[inner_train]
        )

        validation_index = (
            outer_train[inner_validation]
        )

        inner_overlap = len(
            np.intersect1d(
                train_index,
                validation_index
            )
        )

        outer_overlap = len(
            np.intersect1d(
                np.concatenate([
                    train_index,
                    validation_index
                ]),
                outer_validation
            )
        )

        require(
            inner_overlap == 0,
            "Inner training-validation overlap"
        )

        require(
            outer_overlap == 0,
            "Outer validation leakage"
        )

        coverage[inner_validation] += 1

        (
            train_processed,
            validation_processed,
            categorical_columns
        ) = preprocess_fold(
            X,
            train_index,
            validation_index
        )

        prepared_splits.append({
            "Inner_Fold": inner_fold,
            "Train_Index": train_index,
            "Validation_Index": validation_index,
            "X_Train": train_processed,
            "X_Validation": validation_processed,
            "Categorical_Columns": (
                categorical_columns
            )
        })

        split_records.append({
            "Outer_Fold": fold,
            "Inner_Fold": inner_fold,
            "Training_Records": len(train_index),
            "Validation_Records": len(
                validation_index
            ),
            "Inner_Overlap": inner_overlap,
            "Outer_Validation_Overlap": (
                outer_overlap
            ),
            "Passed": True
        })

    require(
        (coverage == 1).all(),
        "Incomplete inner CV coverage"
    )

    # ------------------------------------------------------
    # Evaluate all 25 candidates.
    # ------------------------------------------------------

    for candidate_id, parameters in enumerate(
        candidates,
        start=1
    ):

        scores = []

        fit_times = []

        for split in prepared_splits:

            (
                model,
                predictions,
                elapsed
            ) = fit_catboost(
                split["X_Train"],
                split["X_Validation"],
                y[split["Train_Index"]],
                split["Categorical_Columns"],
                parameters,
                fold,
                split["Inner_Fold"],
                candidate_id
            )

            metrics = calculate_metrics(
                y[split["Validation_Index"]],
                predictions
            )

            scores.append(metrics)

            fit_times.append(elapsed)

            inner_results.append({
                "Outer_Fold": fold,

                "Inner_Fold": split[
                    "Inner_Fold"
                ],

                "Candidate_ID": candidate_id,

                **metrics,

                "Fit_Time_Seconds": elapsed
            })

            del model

        scores = pd.DataFrame(scores)

        result = {
            "Outer_Fold": fold,

            "Candidate_ID": candidate_id,

            "Is_Original": (
                candidate_id == 1
            ),

            "Mean_Inner_MAE_INR": float(
                scores["MAE_INR"].mean()
            ),

            "SD_Inner_MAE_INR": float(
                scores["MAE_INR"].std(ddof=1)
            ),

            "Mean_Inner_RMSE_INR": float(
                scores["RMSE_INR"].mean()
            ),

            "Mean_Inner_R2": float(
                scores["R2"].mean()
            ),

            "Total_Inner_Fit_Time_Seconds": (
                sum(fit_times)
            )
        }

        search_results.append(result)

        print(
            f"Outer Fold {fold}/5 | "
            f"Candidate {candidate_id:02d}/25 | "
            f"Inner MAE INR "
            f"{result['Mean_Inner_MAE_INR']:,.2f}",
            flush=True
        )

    # ------------------------------------------------------
    # Select only using inner CV results.
    # ------------------------------------------------------

    best = min(
        search_results,
        key=lambda item: (
            item["Mean_Inner_MAE_INR"],
            item["Candidate_ID"]
        )
    )

    candidate_id = best["Candidate_ID"]

    selected_parameters = candidates[
        candidate_id - 1
    ]

    original_inner_mae = (
        search_results[0][
            "Mean_Inner_MAE_INR"
        ]
    )

    for result in search_results:

        result["Selected"] = (
            result["Candidate_ID"]
            == candidate_id
        )

    require(
        best["Mean_Inner_MAE_INR"]
        <= original_inner_mae + 0.000001,
        "Inner selection error"
    )

    del prepared_splits

    # ------------------------------------------------------
    # Refit on complete outer training fold.
    # ------------------------------------------------------

    (
        train_processed,
        validation_processed,
        categorical_columns
    ) = preprocess_fold(
        X,
        outer_train,
        outer_validation
    )

    (
        best_model,
        predictions,
        elapsed
    ) = fit_catboost(
        train_processed,
        validation_processed,
        y[outer_train],
        categorical_columns,
        selected_parameters,
        fold,
        0,
        candidate_id
    )

    outer_metrics = calculate_metrics(
        y[outer_validation],
        predictions
    )

    training_predictions = np.exp(
        best_model.predict(
            train_processed
        )
    )

    training_mae = mean_absolute_error(
        y[outer_train],
        training_predictions
    )

    fold_result = {
        "Fold": fold,

        "Selected_Candidate_ID": candidate_id,

        "Training_Records": len(
            outer_train
        ),

        "Validation_Records": len(
            outer_validation
        ),

        **outer_metrics,

        "Training_MAE_INR": float(
            training_mae
        ),

        "MAE_Gap_INR": float(
            outer_metrics["MAE_INR"]
            - training_mae
        ),

        "Fit_Time_Seconds": elapsed,

        "Fitted_Trees": int(
            best_model.tree_count_
        )
    }

    best_parameters = {
        "Outer_Fold": fold,

        "Selected_Candidate_ID": candidate_id,

        **selected_parameters,

        "Original_Inner_MAE_INR": (
            original_inner_mae
        ),

        "Selected_Inner_MAE_INR": (
            best["Mean_Inner_MAE_INR"]
        ),

        "Inner_MAE_Reduction_INR": (
            original_inner_mae
            - best["Mean_Inner_MAE_INR"]
        ),

        "Outer_MAE_INR": (
            outer_metrics["MAE_INR"]
        )
    }

    # ------------------------------------------------------
    # Native CatBoost feature importance.
    # ------------------------------------------------------

    importance = np.asarray(
        best_model.get_feature_importance(
            type="PredictionValuesChange"
        ),
        dtype=float
    )

    require(
        len(importance)
        == train_processed.shape[1],
        "Feature importance shape mismatch"
    )

    require(
        np.isfinite(importance).all(),
        "Invalid feature importance"
    )

    require(
        (importance >= 0).all(),
        "Negative feature importance"
    )

    require(
        np.isclose(
            importance.sum(),
            100,
            atol=0.00001
        ),
        "Feature importance normalization failed"
    )

    importance_rows = []

    for feature, value in zip(
        train_processed.columns,
        importance
    ):

        importance_rows.append({
            "Fold": fold,

            "Feature": str(feature),

            "Feature_Type": (
                "Categorical"
                if feature in categorical_columns
                else "Numerical_or_Indicator"
            ),

            "Importance": float(value)
        })

    # ------------------------------------------------------
    # Diagnostic learning curves.
    # Outer validation must not select boosting stages.
    # ------------------------------------------------------

    learning_records = []

    tree_count = int(
        best_model.tree_count_
    )

    stages = sorted(
        set(
            range(
                25,
                tree_count + 1,
                25
            )
        ) | {tree_count}
    )

    for stage in stages:

        staged_predictions = np.exp(
            best_model.predict(
                validation_processed,
                ntree_end=stage
            )
        )

        stage_mae = mean_absolute_error(
            y[outer_validation],
            staged_predictions
        )

        learning_records.append({
            "Outer_Fold": fold,

            "Stage": stage,

            "Validation_MAE_INR": float(
                stage_mae
            ),

            "Diagnostic_Only": True,

            "Used_For_Model_Selection": False
        })

    require(
        np.isclose(
            learning_records[-1][
                "Validation_MAE_INR"
            ],
            outer_metrics["MAE_INR"],
            atol=0.00001,
            rtol=0
        ),
        "Final boosting stage mismatch"
    )

    print(
        f"\nSELECTED CANDIDATE: "
        f"{candidate_id}"
    )

    print(
        f"Outer Fold {fold} MAE: "
        f"INR {outer_metrics['MAE_INR']:,.2f}"
    )

    print("-" * 75)

    return {
        "Search": search_results,

        "Inner": inner_results,

        "Splits": split_records,

        "Folds": [fold_result],

        "Parameters": [best_parameters],

        "Importance": importance_rows,

        "Learning": learning_records,

        "Warnings": TRAINING_WARNINGS[
            warning_start:
        ],

        "Positions": (
            outer_validation.tolist()
        ),

        "Predictions": (
            predictions.tolist()
        )
    }


# ==========================================================
# 13. INDIVIDUAL MODEL SUMMARY
# ==========================================================

def summarize_model(
    model_id,
    y,
    predictions,
    folds
):

    pooled = calculate_metrics(
        y,
        predictions
    )

    fold_metrics = []

    for fold in range(1, OUTER_FOLDS + 1):

        mask = folds == fold

        fold_metrics.append(
            calculate_metrics(
                y[mask],
                predictions[mask]
            )
        )

    fold_metrics = pd.DataFrame(
        fold_metrics
    )

    premium = y >= 2000000

    require(
        premium.any(),
        "No premium vehicle records"
    )

    premium_metrics = calculate_metrics(
        y[premium],
        predictions[premium]
    )

    return {
        "Model_ID": model_id,

        "CV_Folds": OUTER_FOLDS,

        "Mean_MAE_INR": (
            fold_metrics["MAE_INR"].mean()
        ),

        "SD_MAE_INR": (
            fold_metrics["MAE_INR"].std(ddof=1)
        ),

        "Mean_RMSE_INR": (
            fold_metrics["RMSE_INR"].mean()
        ),

        "SD_RMSE_INR": (
            fold_metrics["RMSE_INR"].std(ddof=1)
        ),

        "Mean_R2": (
            fold_metrics["R2"].mean()
        ),

        "SD_R2": (
            fold_metrics["R2"].std(ddof=1)
        ),

        "OOF_MAE_INR": pooled["MAE_INR"],

        "OOF_RMSE_INR": pooled["RMSE_INR"],

        "OOF_R2": pooled["R2"],

        "OOF_MAPE_Percentage": (
            pooled["MAPE_Percentage"]
        ),

        "Median_AE_INR": (
            pooled["Median_AE_INR"]
        ),

        "Mean_Error_INR": (
            pooled["Mean_Error_INR"]
        ),

        "Absolute_Mean_Bias_INR": (
            pooled["Absolute_Mean_Bias_INR"]
        ),

        "Within_10_Percent": (
            pooled["Within_10_Percent"]
        ),

        "Within_20_Percent": (
            pooled["Within_20_Percent"]
        ),

        "Within_30_Percent": (
            pooled["Within_30_Percent"]
        ),

        "Severe_Error_Percentage": (
            pooled["Severe_Error_Percentage"]
        ),

        "Premium_Records": int(
            premium.sum()
        ),

        "Premium_MAE_INR": (
            premium_metrics["MAE_INR"]
        ),

        "Premium_Mean_Error_INR": (
            premium_metrics["Mean_Error_INR"]
        ),

        "Negative_Predictions": (
            pooled["Negative_Predictions"]
        ),

        "Zero_Predictions": (
            pooled["Zero_Predictions"]
        )
    }


def rank_models(records):

    table = (
        pd.DataFrame(records)
        .sort_values(
            [
                "Mean_MAE_INR",
                "Model_ID"
            ]
        )
        .reset_index(drop=True)
    )

    table.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(table) + 1
        )
    )

    return table


# ==========================================================
# 14. PRICE SEGMENT ANALYSIS
# ==========================================================

def analyze_price_segments(
    all_predictions,
    y
):

    boundaries = [
        0,
        200000,
        500000,
        1000000,
        2000000,
        np.inf
    ]

    labels = [
        "Below 2 Lakh",
        "2-5 Lakh",
        "5-10 Lakh",
        "10-20 Lakh",
        "20 Lakh and Above"
    ]

    segments = pd.cut(
        y,
        bins=boundaries,
        labels=labels,
        right=False
    )

    records = []

    for model_id, predictions in (
        all_predictions.items()
    ):

        for label in labels:

            mask = np.asarray(
                segments == label
            )

            require(
                mask.any(),
                f"Empty price segment: {label}"
            )

            metrics = calculate_metrics(
                y[mask],
                predictions[mask]
            )

            records.append({
                "Model_ID": model_id,

                "Price_Segment": label,

                "Records": int(mask.sum()),

                **metrics
            })

    return pd.DataFrame(records)


# ==========================================================
# 15. PAIRED ERROR ANALYSIS
# ==========================================================

def analyze_paired_errors(
    references,
    tuned,
    y,
    folds
):

    summaries = []

    records = []

    fold_records = []

    tuned_error = np.abs(tuned - y)

    premium = y >= 2000000

    for model_id, previous in (
        references.items()
    ):

        reference_error = np.abs(
            previous - y
        )

        reduction = (
            reference_error - tuned_error
        )

        folds_improved = 0

        for fold in range(
            1,
            OUTER_FOLDS + 1
        ):

            mask = folds == fold

            fold_reduction = (
                reduction[mask].mean()
            )

            improved = (
                fold_reduction > 0
            )

            folds_improved += int(
                improved
            )

            fold_records.append({
                "Reference_Model": model_id,

                "Fold": fold,

                "Reference_MAE_INR": (
                    reference_error[mask]
                    .mean()
                ),

                "Tuned_MAE_INR": (
                    tuned_error[mask]
                    .mean()
                ),

                "MAE_Reduction_INR": (
                    fold_reduction
                ),

                "Improved": bool(improved)
            })

        summaries.append({
            "Reference_Model": model_id,

            "Mean_AE_Reduction_INR": (
                reduction.mean()
            ),

            "Vehicles_Improved_Percentage": (
                (reduction > 0).mean()
                * 100
            ),

            "Folds_Improved": folds_improved,

            "Premium_MAE_Reduction_INR": (
                reduction[premium].mean()
            )
        })

        records.append(pd.DataFrame({
            "Reference_Model": model_id,

            "Row_Position": np.arange(
                len(y)
            ),

            "Fold": folds,

            "Actual_Price_INR": y,

            "Reference_Prediction_INR": (
                previous
            ),

            "Tuned_Prediction_INR": tuned,

            "Reference_Absolute_Error_INR": (
                reference_error
            ),

            "Tuned_Absolute_Error_INR": (
                tuned_error
            ),

            "AE_Reduction_INR": reduction
        }))

    return (
        pd.DataFrame(summaries),

        pd.concat(
            records,
            ignore_index=True
        ),

        pd.DataFrame(fold_records)
    )


# ==========================================================
# 16. EXPLORATORY ENSEMBLE ANALYSIS
# ==========================================================

def analyze_ensembles(
    all_predictions,
    y,
    folds
):

    aliases = {
        alias: model_id
        for (
            alias,
            directory,
            model_id,
            expected
        ) in REFERENCE_MODELS
    }

    aliases["CBNative"] = MODEL_ID

    ensemble_inputs = {
        alias: all_predictions[model_id]
        for alias, model_id in aliases.items()
    }

    model_names = list(
        ensemble_inputs.keys()
    )

    combinations = []

    for size in range(
        2,
        len(model_names) + 1
    ):

        combinations.extend(
            itertools.combinations(
                model_names,
                size
            )
        )

    require(
        len(combinations) == 247,
        "Incorrect ensemble combination count"
    )

    ensemble_records = []

    weight_records = []

    destination = (
        REPORT_DIR
        / "exploratory_ensemble_predictions.csv"
    )

    temporary = (
        destination.with_suffix(".csv.tmp")
    )

    if temporary.exists():
        temporary.unlink()

    for index, combination in enumerate(
        combinations
    ):

        ensemble_id = (
            "_".join(combination)
            + "_Equal"
        )

        predictions = np.mean(
            [
                ensemble_inputs[alias]
                for alias in combination
            ],
            axis=0
        )

        summary = summarize_model(
            ensemble_id,
            y,
            predictions,
            folds
        )

        summary.update({
            "Model_Count": len(combination),

            "Includes_Native_CatBoost": (
                "CBNative" in combination
            ),

            "Exploratory_Only": True,

            "Weights_Optimized": False
        })

        ensemble_records.append(summary)

        for alias in combination:

            weight_records.append({
                "Model_ID": ensemble_id,

                "Component_Model_ID": (
                    aliases[alias]
                ),

                "Alias": alias,

                "Weight": (
                    1 / len(combination)
                )
            })

        frame = make_prediction_frame(
            ensemble_id,
            np.arange(len(y)),
            folds,
            y,
            predictions
        )

        frame.to_csv(
            temporary,
            mode="a",
            header=(index == 0),
            index=False
        )

    temporary.replace(destination)

    rankings = rank_models(
        ensemble_records
    )

    weights = pd.DataFrame(
        weight_records
    )

    residuals = pd.DataFrame({
        alias: predictions - y
        for alias, predictions
        in ensemble_inputs.items()
    })

    correlation = residuals.corr()

    correlation.to_csv(
        REPORT_DIR
        / "residual_correlation.csv"
    )

    return rankings, weights, correlation


# ==========================================================
# 17. VISUALIZATION FUNCTIONS
# ==========================================================

def create_figures(
    individual,
    candidate_summary,
    fold_results,
    importance,
    learning,
    segments,
    ensembles,
    correlation,
    actual,
    predicted
):

    sns.set_theme(
        style="whitegrid"
    )

    # 01. Individual MAE

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual,
        x="Mean_MAE_INR",
        y="Model_ID",
        color="steelblue"
    )

    plt.title(
        "Optimized Individual Model Comparison"
    )

    save_figure(
        "01_individual_mae.png"
    )

    # 02. Individual RMSE

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual,
        x="Mean_RMSE_INR",
        y="Model_ID",
        color="teal"
    )

    plt.title("Individual Model RMSE")

    save_figure(
        "02_individual_rmse.png"
    )

    # 03. Premium vehicle errors

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual,
        x="Premium_MAE_INR",
        y="Model_ID",
        color="darkorange"
    )

    plt.title(
        "Premium Vehicle MAE Comparison"
    )

    save_figure(
        "03_premium_mae.png"
    )

    # 04. Hyperparameter performance

    plt.figure(figsize=(12, 6))

    ordered = candidate_summary.sort_values(
        "Candidate_ID"
    )

    plt.bar(
        ordered["Candidate_ID"].astype(str),
        ordered["Mean_Inner_MAE_INR"],
        color="royalblue"
    )

    plt.xlabel("Candidate ID")

    plt.ylabel("Mean Inner MAE (INR)")

    plt.title(
        "Native CatBoost Candidate Performance"
    )

    save_figure(
        "04_candidate_performance.png"
    )

    # 05. Outer fold MAE

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=fold_results,
        x="Fold",
        y="MAE_INR",
        color="seagreen"
    )

    plt.title(
        "Nested Cross-Validation Outer Fold MAE"
    )

    save_figure(
        "05_outer_fold_mae.png"
    )

    # 06. Native feature importance

    plt.figure(figsize=(11, 8))

    sns.barplot(
        data=importance.head(15),
        x="Mean_Importance",
        y="Feature",
        color="mediumpurple"
    )

    plt.title(
        "Top 15 Native CatBoost Features"
    )

    save_figure(
        "06_native_feature_importance.png"
    )

    # 07. Learning curves

    plt.figure(figsize=(11, 6))

    sns.lineplot(
        data=learning,
        x="Stage",
        y="Validation_MAE_INR",
        hue="Outer_Fold",
        palette="tab10"
    )

    plt.title(
        "Diagnostic Boosting Learning Curves"
    )

    save_figure(
        "07_learning_curves.png"
    )

    # 08. Actual vs predicted

    plt.figure(figsize=(8, 8))

    plt.scatter(
        actual,
        predicted,
        alpha=0.35,
        s=14
    )

    minimum = min(
        actual.min(),
        predicted.min()
    )

    maximum = max(
        actual.max(),
        predicted.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="red"
    )

    plt.xlabel("Actual Price (INR)")

    plt.ylabel("Predicted Price (INR)")

    plt.title("Actual vs OOF Predicted Price")

    save_figure(
        "08_actual_vs_predicted.png"
    )

    # 09. Residual analysis

    plt.figure(figsize=(10, 6))

    plt.scatter(
        predicted,
        predicted - actual,
        alpha=0.35,
        s=14,
        color="teal"
    )

    plt.axhline(
        0,
        linestyle="--",
        color="red"
    )

    plt.xlabel("Predicted Price (INR)")

    plt.ylabel("Residual (INR)")

    plt.title(
        "Native CatBoost OOF Residual Analysis"
    )

    save_figure(
        "09_residuals.png"
    )

    # 10. Price segment performance

    selected_models = [
        ORIGINAL_MODEL_ID,
        MODEL_ID,
        "Gradient_Boosting_F5_log_tuned",
        "Gradient_Boosting_F2_raw_tuned"
    ]

    selected = segments[
        segments["Model_ID"].isin(
            selected_models
        )
    ]

    plt.figure(figsize=(14, 6))

    sns.lineplot(
        data=selected,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID",
        marker="o"
    )

    plt.xticks(rotation=15)

    plt.title("Price Segment Error Comparison")

    save_figure(
        "10_price_segment_mae.png"
    )

    # 11. Top ensembles

    plt.figure(figsize=(14, 9))

    sns.barplot(
        data=ensembles.head(15),
        x="Mean_MAE_INR",
        y="Model_ID",
        color="darkcyan"
    )

    plt.title(
        "Top 15 Exploratory Equal-Weight Ensembles"
    )

    save_figure(
        "11_top_exploratory_ensembles.png"
    )

    # 12. Residual correlation

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.title(
        "Optimized Model Residual Correlation"
    )

    save_figure(
        "12_residual_correlation.png"
    )


# ==========================================================
# 18. MAIN EXPERIMENT
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.1H: NATIVE CATBOOST OPTIMIZATION"
    )

    print("=" * 80)

    print(
        f"CatBoost version: "
        f"{catboost.__version__}"
    )

    # ------------------------------------------------------
    # Verify previous source integrity.
    # ------------------------------------------------------

    previous_integrity = (
        verify_previous_manifest()
    )

    reference_paths = {
        model_id: locate_prediction_file(
            directory
        )
        for (
            alias,
            directory,
            model_id,
            expected
        ) in REFERENCE_MODELS
    }

    source_paths = [
        TRAIN_PATH,
        COMPLETE_OOF_PATH,
        Path(__file__),
        Path(native.__file__),

        ROOT
        / "src"
        / "preprocessing_pipeline.py",

        ROOT
        / "src"
        / "baseline_training.py",

        ROOT
        / "src"
        / "gradient_boosting_raw_f5_optimization.py",

        *reference_paths.values()
    ]

    optional_sources = [
        ROOT
        / "reports"
        / "ensemble_research"
        / "ensemble_source_manifest.csv",

        ROOT
        / "reports"
        / "ensemble_research"
        / "complete_model_ranking.csv",

        ROOT
        / "reports"
        / "experiments"
        / "cv_fold_assignments.csv",

        ROOT
        / "src"
        / "catboost_training.py"
    ]

    for path in optional_sources:

        if path.exists():
            source_paths.append(path)

    fingerprints_before = (
        capture_fingerprints(source_paths)
    )

    # ------------------------------------------------------
    # Load ONLY the training dataset.
    # ------------------------------------------------------

    dataset = load_training_data()

    X, target = prepare_xy(
        dataset,
        configuration=FEATURE_CONFIGURATION
    )

    X = X.reset_index(drop=True)

    target = target.reset_index(drop=True)

    y = target.to_numpy(dtype=float)

    require(
        X.shape == (
            EXPECTED_RECORDS,
            EXPECTED_FEATURES
        ),
        f"Unexpected dataset shape: {X.shape}"
    )

    require(
        "selling_price" not in X.columns,
        "Target leakage detected"
    )

    require(
        np.isfinite(y).all(),
        "Nonfinite target"
    )

    require(
        (y > 0).all(),
        "Nonpositive target"
    )

    # ------------------------------------------------------
    # Load verified historical outer folds.
    # ------------------------------------------------------

    outer_splits = list(
        get_verified_cv_splits(
            X,
            target
        )
    )

    require(
        len(outer_splits) == OUTER_FOLDS,
        "Incorrect number of outer folds"
    )

    folds = np.zeros(
        len(X),
        dtype=int
    )

    normalized_splits = []

    for fold, (
        train_index,
        validation_index
    ) in enumerate(
        outer_splits,
        start=1
    ):

        train_index = np.asarray(
            train_index,
            dtype=int
        )

        validation_index = np.asarray(
            validation_index,
            dtype=int
        )

        require(
            len(
                np.intersect1d(
                    train_index,
                    validation_index
                )
            ) == 0,
            "Outer split overlap"
        )

        require(
            len(train_index) == 4432
            and len(validation_index) == 1108,
            "Unexpected outer fold size"
        )

        require(
            np.array_equal(
                np.sort(
                    np.concatenate([
                        train_index,
                        validation_index
                    ])
                ),
                np.arange(len(y))
            ),
            "Incomplete outer split"
        )

        require(
            (
                folds[validation_index] == 0
            ).all(),
            "Repeated validation assignment"
        )

        folds[validation_index] = fold

        normalized_splits.append((
            train_index,
            validation_index
        ))

    require(
        (folds > 0).all(),
        "Incomplete outer validation coverage"
    )

    outer_splits = normalized_splits

    # ------------------------------------------------------
    # Load previously verified OOF predictions.
    # ------------------------------------------------------

    references = load_reference_predictions(
        y,
        folds,
        reference_paths
    )

    old_blend = np.mean(
        [
            references[
                "Ridge_F6_log_tuned"
            ],

            references[
                "Gradient_Boosting_F5_log_tuned"
            ],

            references[
                "Gradient_Boosting_F2_raw_tuned"
            ]
        ],
        axis=0
    )

    require(
        np.isclose(
            mean_absolute_error(
                y,
                old_blend
            ),
            PREVIOUS_BEST_ENSEMBLE_MAE,
            atol=0.01,
            rtol=0
        ),
        "Previous best ensemble mismatch"
    )

    candidates, candidate_table = (
        generate_candidates()
    )

    preprocess_fold(
        X,
        outer_splits[0][0],
        outer_splits[0][1]
    )

    require(
        fingerprints_before
        == capture_fingerprints(source_paths),
        "Source changed during preflight"
    )

    print("\nPREFLIGHT CHECKS PASSED")

    print(
        f"Training records: {len(X)}"
    )

    print(
        f"Input features: {X.shape[1]}"
    )

    print(
        f"Categorical features: "
        f"{len(CATEGORICAL_FEATURES)}"
    )

    print(
        f"Search candidates: {len(candidates)}"
    )

    print("Expected inner model fits: 375")

    print("Expected outer refits: 5")

    print("Expected total model fits: 380")

    print("Exploratory ensembles: 247")

    if args.preflight:

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print("No CatBoost training performed.")

        return

    # ------------------------------------------------------
    # Experiment settings and checkpoint signature.
    # ------------------------------------------------------

    existing_checkpoints = list(
        CHECKPOINT_DIR.glob(
            "fold_*.json"
        )
    )

    require(
        args.resume
        or not existing_checkpoints,

        "Existing checkpoints found. "
        "Run with --resume to continue."
    )

    settings = {
        "Experiment": EXPERIMENT_ID,

        "Model_ID": MODEL_ID,

        "Feature_Configuration": (
            FEATURE_CONFIGURATION
        ),

        "Target_Mode": TARGET_MODE,

        "Random_State": RANDOM_STATE,

        "Outer_Folds": OUTER_FOLDS,

        "Inner_Folds": INNER_FOLDS,

        "Search_Candidates": N_CANDIDATES,

        "Candidate_Parameters": candidates,

        "Parameter_Space": PARAMETER_SPACE,

        "CatBoost_Version": (
            catboost.__version__
        ),

        "Categorical_Columns": (
            CATEGORICAL_FEATURES
        ),

        "Early_Stopping": False,

        "Primary_Metric": "MAE_INR",

        "Reserved_Test_Accessed": False,

        "Production_Model_Saved": False
    }

    signature_data = json.dumps(
        {
            "Settings": settings,

            "Sources": fingerprints_before,

            "Fold_Assignments": (
                folds.tolist()
            )
        },
        sort_keys=True,
        default=json_converter
    )

    signature = hashlib.sha256(
        signature_data.encode()
    ).hexdigest()

    save_json(
        settings,
        REPORT_DIR
        / "optimization_settings.json"
    )

    save_csv(
        previous_integrity,
        "previous_source_integrity.csv"
    )

    save_csv(
        candidate_table,
        "sampled_hyperparameter_candidates.csv"
    )

    save_csv(
        [
            {
                "Relative_Path": path,
                "SHA256": value
            }
            for path, value
            in fingerprints_before.items()
        ],
        "optimization_source_manifest.csv"
    )

    # ------------------------------------------------------
    # Execute nested CV with checkpoint recovery.
    # ------------------------------------------------------

    all_results = []

    for fold, (
        train_index,
        validation_index
    ) in enumerate(
        outer_splits,
        start=1
    ):

        checkpoint = (
            CHECKPOINT_DIR
            / f"fold_{fold}.json"
        )

        if (
            args.resume
            and checkpoint.exists()
        ):

            saved = json.loads(
                checkpoint.read_text(
                    encoding="utf-8"
                )
            )

            require(
                saved["Signature"] == signature,
                "Checkpoint inputs or settings "
                "have changed"
            )

            result = saved["Result"]

            require(
                result["Positions"]
                == validation_index.tolist(),
                "Checkpoint row alignment failed"
            )

            require(
                len(result["Predictions"])
                == len(validation_index),
                "Checkpoint prediction count failed"
            )

            print(
                f"Restored completed fold {fold}"
            )

        else:

            print(
                f"\nSTARTING OUTER FOLD "
                f"{fold}/5"
            )

            result = optimize_outer_fold(
                X,
                y,
                train_index,
                validation_index,
                fold,
                candidates
            )

            save_json(
                {
                    "Signature": signature,
                    "Result": result
                },
                checkpoint
            )

        all_results.append(result)

        progress_search = [
            record
            for item in all_results
            for record in item["Search"]
        ]

        progress_folds = [
            record
            for item in all_results
            for record in item["Folds"]
        ]

        save_csv(
            progress_search,
            "progress_search_results.csv"
        )

        save_csv(
            progress_folds,
            "progress_fold_results.csv"
        )

        progress_predictions = []

        for item in all_results:

            positions = item["Positions"]

            progress_predictions.append(
                make_prediction_frame(
                    MODEL_ID,

                    positions,

                    folds[positions],

                    y[positions],

                    item["Predictions"]
                )
            )

        save_csv(
            pd.concat(
                progress_predictions,
                ignore_index=True
            ),
            "progress_oof_predictions.csv"
        )

    # ------------------------------------------------------
    # Collect all completed results.
    # ------------------------------------------------------

    def collect(key):

        return pd.DataFrame([
            record
            for result in all_results
            for record in result[key]
        ])

    search_results = collect("Search")

    inner_results = collect("Inner")

    split_validation = collect("Splits")

    fold_results = collect("Folds")

    best_parameters = collect("Parameters")

    importance = collect("Importance")

    learning = collect("Learning")

    warning_table = collect("Warnings")

    if warning_table.empty:

        warning_table = pd.DataFrame(
            columns=[
                "Outer_Fold",
                "Inner_Fold",
                "Candidate_ID",
                "Category",
                "Message"
            ]
        )

    predictions = np.full(
        EXPECTED_RECORDS,
        np.nan
    )

    for result in all_results:

        predictions[
            result["Positions"]
        ] = result["Predictions"]

    require(
        np.isfinite(predictions).all(),
        "Incomplete OOF predictions"
    )

    optimized_oof = make_prediction_frame(
        MODEL_ID,
        np.arange(len(y)),
        folds,
        y,
        predictions
    )

    save_csv(
        optimized_oof,
        "optimized_oof_predictions.csv"
    )

    report_tables = {
        "hyperparameter_search_results.csv":
            search_results,

        "inner_fold_results.csv":
            inner_results,

        "nested_split_validation.csv":
            split_validation,

        "optimized_fold_results.csv":
            fold_results,

        "best_parameters_by_fold.csv":
            best_parameters,

        "fold_feature_importance.csv":
            importance,

        "boosting_learning_curves.csv":
            learning,

        "training_warnings.csv":
            warning_table
    }

    for filename, table in (
        report_tables.items()
    ):

        save_csv(
            table,
            filename
        )

    # ------------------------------------------------------
    # Aggregate candidate performance.
    # ------------------------------------------------------

    candidate_summary = (
        search_results
        .groupby(
            "Candidate_ID",
            as_index=False
        )
        .agg(
            Mean_Inner_MAE_INR=(
                "Mean_Inner_MAE_INR",
                "mean"
            ),

            SD_Inner_MAE_INR=(
                "Mean_Inner_MAE_INR",
                "std"
            ),

            Mean_Inner_RMSE_INR=(
                "Mean_Inner_RMSE_INR",
                "mean"
            ),

            Mean_Inner_R2=(
                "Mean_Inner_R2",
                "mean"
            ),

            Times_Selected=(
                "Selected",
                "sum"
            )
        )
    )

    candidate_summary = candidate_table.merge(
        candidate_summary,
        on="Candidate_ID",
        validate="one_to_one"
    )

    candidate_summary = (
        candidate_summary
        .sort_values([
            "Mean_Inner_MAE_INR",
            "Candidate_ID"
        ])
        .reset_index(drop=True)
    )

    candidate_summary.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(candidate_summary) + 1
        )
    )

    save_csv(
        candidate_summary,
        "candidate_performance_summary.csv"
    )

    # ------------------------------------------------------
    # Descriptive hyperparameter effects.
    # ------------------------------------------------------

    effect_records = []

    sampled_only = candidate_summary[
        ~candidate_summary["Is_Original"]
    ]

    for parameter in PARAMETER_SPACE:

        for value, group in (
            sampled_only.groupby(parameter)
        ):

            effect_records.append({
                "Parameter": parameter,

                "Value": value,

                "Candidates": len(group),

                "Average_Inner_MAE_INR": (
                    group[
                        "Mean_Inner_MAE_INR"
                    ].mean()
                ),

                "Times_Selected": (
                    group[
                        "Times_Selected"
                    ].sum()
                )
            })

    save_csv(
        effect_records,
        "hyperparameter_effects.csv"
    )

    # ------------------------------------------------------
    # Aggregate native feature importance.
    # ------------------------------------------------------

    importance_summary = (
        importance
        .groupby(
            [
                "Feature",
                "Feature_Type"
            ],
            as_index=False
        )
        .agg(
            Mean_Importance=(
                "Importance",
                "mean"
            ),

            SD_Importance=(
                "Importance",
                "std"
            ),

            Folds=(
                "Fold",
                "nunique"
            )
        )
        .sort_values(
            "Mean_Importance",
            ascending=False
        )
    )

    save_csv(
        importance_summary,
        "optimized_feature_importance.csv"
    )

    grouped_importance = (
        importance_summary
        .groupby(
            "Feature_Type",
            as_index=False
        )["Mean_Importance"]
        .sum()
    )

    save_csv(
        grouped_importance,
        "grouped_feature_importance.csv"
    )

    # ------------------------------------------------------
    # Diagnostic optimal boosting stages.
    # ------------------------------------------------------

    learning_diagnostics = []

    for fold, group in (
        learning.groupby("Outer_Fold")
    ):

        best_stage = group.sort_values([
            "Validation_MAE_INR",
            "Stage"
        ]).iloc[0]

        final_stage = group.sort_values(
            "Stage"
        ).iloc[-1]

        learning_diagnostics.append({
            "Outer_Fold": fold,

            "Fitted_Stages": (
                final_stage["Stage"]
            ),

            "Diagnostic_Best_Stage": (
                best_stage["Stage"]
            ),

            "Best_Stage_Validation_MAE_INR": (
                best_stage[
                    "Validation_MAE_INR"
                ]
            ),

            "Final_Stage_Validation_MAE_INR": (
                final_stage[
                    "Validation_MAE_INR"
                ]
            ),

            "Best_Stage_Is_Final": (
                best_stage["Stage"]
                == final_stage["Stage"]
            ),

            "Diagnostic_Only": True,

            "Used_For_Model_Selection": False
        })

    save_csv(
        learning_diagnostics,
        "learning_curve_diagnostics.csv"
    )

    # ------------------------------------------------------
    # Individual model comparison.
    # ------------------------------------------------------

    all_predictions = {
        **references,
        MODEL_ID: predictions
    }

    individual = rank_models([
        summarize_model(
            model_id,
            y,
            model_predictions,
            folds
        )
        for model_id, model_predictions
        in all_predictions.items()
    ])

    save_csv(
        individual,
        "individual_model_comparison.csv"
    )

    tuned_summary = individual[
        individual["Model_ID"]
        == MODEL_ID
    ].iloc[0]

    original_summary = individual[
        individual["Model_ID"]
        == ORIGINAL_MODEL_ID
    ].iloc[0]

    standard_summary = individual[
        individual["Model_ID"]
        == STANDARD_MODEL_ID
    ].iloc[0]

    save_csv(
        pd.DataFrame([tuned_summary]),
        "optimized_model_summary.csv"
    )

    # ------------------------------------------------------
    # Benchmark metric comparisons.
    # ------------------------------------------------------

    benchmark_directions = {
        "Mean_MAE_INR": -1,
        "Mean_RMSE_INR": -1,
        "Mean_R2": 1,
        "OOF_MAPE_Percentage": -1,
        "Premium_MAE_INR": -1,
        "Absolute_Mean_Bias_INR": -1,
        "Within_20_Percent": 1,
        "Severe_Error_Percentage": -1,
        "Negative_Predictions": -1
    }

    benchmark_records = []

    for _, reference in individual[
        individual["Model_ID"] != MODEL_ID
    ].iterrows():

        for metric, direction in (
            benchmark_directions.items()
        ):

            difference = (
                tuned_summary[metric]
                - reference[metric]
            )

            if np.isclose(
                difference,
                0,
                atol=0.00000001,
                rtol=0
            ):

                result = "Equal"

            elif difference * direction > 0:

                result = "Improved"

            else:

                result = "Worse"

            benchmark_records.append({
                "Reference_Model": (
                    reference["Model_ID"]
                ),

                "Metric": metric,

                "Reference_Value": (
                    reference[metric]
                ),

                "Optimized_Value": (
                    tuned_summary[metric]
                ),

                "Difference": difference,

                "Result": result
            })

    save_csv(
        benchmark_records,
        "benchmark_metric_comparison.csv"
    )

    # ------------------------------------------------------
    # Segment and paired error comparisons.
    # ------------------------------------------------------

    segments = analyze_price_segments(
        all_predictions,
        y
    )

    save_csv(
        segments,
        "price_segment_comparison.csv"
    )

    (
        paired_summary,
        paired_predictions,
        paired_folds
    ) = analyze_paired_errors(
        references,
        predictions,
        y,
        folds
    )

    save_csv(
        paired_summary,
        "paired_model_comparison.csv"
    )

    save_csv(
        paired_predictions,
        "paired_prediction_comparison.csv"
    )

    save_csv(
        paired_folds,
        "paired_fold_comparison.csv"
    )

    # ------------------------------------------------------
    # Exploratory ensemble evaluation.
    # ------------------------------------------------------

    print(
        "\nEvaluating 247 exploratory ensembles..."
    )

    (
        ensembles,
        ensemble_weights,
        correlation
    ) = analyze_ensembles(
        all_predictions,
        y,
        folds
    )

    save_csv(
        ensembles,
        "exploratory_ensemble_analysis.csv"
    )

    save_csv(
        ensemble_weights,
        "exploratory_ensemble_weights.csv"
    )

    native_ensembles = ensembles[
        ensembles["Includes_Native_CatBoost"]
    ]

    previous_best = ensembles[
        ensembles["Model_ID"]
        == PREVIOUS_BEST_ENSEMBLE
    ].iloc[0]

    best_ensemble = ensembles.iloc[0]

    best_native_ensemble = (
        native_ensembles.iloc[0]
    )

    # ------------------------------------------------------
    # Final validation.
    # ------------------------------------------------------

    fingerprints_after = (
        capture_fingerprints(source_paths)
    )

    tests = {
        "Expected training records":
            len(y) == 5540,

        "Expected F6 features":
            X.shape[1] == 29,

        "Target excluded":
            "selling_price" not in X.columns,

        "Positive target":
            (y > 0).all(),

        "Expected outer folds":
            len(fold_results) == 5,

        "Expected inner split audits":
            len(split_validation) == 15,

        "Nested split isolation":
            split_validation["Passed"].all(),

        "Expected candidate count":
            len(candidate_table) == 25,

        "Expected inner fits":
            len(inner_results) == 375,

        "Expected outer refits":
            len(fold_results) == 5,

        "Expected search records":
            len(search_results) == 125,

        "Complete candidates per fold":
            (
                search_results
                .groupby("Outer_Fold")[
                    "Candidate_ID"
                ]
                .nunique() == 25
            ).all(),

        "One selected candidate per fold":
            (
                search_results
                .groupby("Outer_Fold")[
                    "Selected"
                ]
                .sum() == 1
            ).all(),

        "Inner optimization no worse than original":
            (
                best_parameters[
                    "Inner_MAE_Reduction_INR"
                ] >= -0.000001
            ).all(),

        "Complete OOF predictions":
            len(optimized_oof) == 5540,

        "Unique OOF row positions":
            optimized_oof[
                "Row_Position"
            ].is_unique,

        "OOF row alignment":
            np.array_equal(
                optimized_oof[
                    "Row_Position"
                ],
                np.arange(len(y))
            ),

        "Original folds retained":
            np.array_equal(
                optimized_oof["Fold"],
                folds
            ),

        "Actual prices match":
            np.allclose(
                optimized_oof[
                    "Actual_Price_INR"
                ],
                y,
                rtol=0,
                atol=0.000001
            ),

        "Finite predictions":
            np.isfinite(predictions).all(),

        "Positive predictions":
            (predictions > 0).all(),

        "Residual reconstruction":
            np.allclose(
                optimized_oof[
                    "Residual_INR"
                ],
                y - predictions
            ),

        "Absolute error reconstruction":
            np.allclose(
                optimized_oof[
                    "Absolute_Error_INR"
                ],
                np.abs(predictions - y)
            ),

        "Mean CV and pooled MAE agreement":
            np.isclose(
                tuned_summary[
                    "Mean_MAE_INR"
                ],
                tuned_summary[
                    "OOF_MAE_INR"
                ]
            ),

        "Ten individual models compared":
            len(individual) == 10,

        "Paired prediction comparison coverage":
            len(paired_predictions)
            == 9 * 5540,

        "Paired fold comparison coverage":
            len(paired_folds) == 45,

        "Complete price segment coverage":
            len(segments) == 50,

        "Price segment records preserved":
            (
                segments.groupby(
                    "Model_ID"
                )["Records"].sum() == 5540
            ).all(),

        "Native importance record count":
            len(importance) == 29 * 5,

        "Finite feature importance":
            np.isfinite(
                importance["Importance"]
            ).all(),

        "Feature importance normalized":
            np.allclose(
                importance.groupby(
                    "Fold"
                )["Importance"].sum(),
                100
            ),

        "Learning curves diagnostic only":
            (
                ~learning[
                    "Used_For_Model_Selection"
                ]
            ).all(),

        "Expected ensemble combinations":
            len(ensembles) == 247,

        "Unique ensemble IDs":
            ensembles["Model_ID"].is_unique,

        "Expected native-containing ensembles":
            len(native_ensembles) == 127,

        "Ensemble weights sum to one":
            np.allclose(
                ensemble_weights.groupby(
                    "Model_ID"
                )["Weight"].sum(),
                1
            ),

        "Finite ensemble MAEs":
            np.isfinite(
                ensembles[
                    "Mean_MAE_INR"
                ]
            ).all(),

        "Finite residual correlations":
            np.isfinite(
                correlation.to_numpy()
            ).all(),

        "Previous best ensemble reproduced":
            np.isclose(
                previous_best[
                    "Mean_MAE_INR"
                ],
                PREVIOUS_BEST_ENSEMBLE_MAE,
                atol=0.01,
                rtol=0
            ),

        "Source fingerprints unchanged":
            fingerprints_before
            == fingerprints_after
    }

    validation = pd.DataFrame([
        {
            "Test": name,
            "Passed": bool(passed)
        }
        for name, passed
        in tests.items()
    ])

    save_csv(
        validation,
        "optimization_validation.csv"
    )

    require(
        validation["Passed"].all(),
        "Final experiment validation failed"
    )

    # ------------------------------------------------------
    # Generate research figures.
    # ------------------------------------------------------

    create_figures(
        individual,
        candidate_summary,
        fold_results,
        importance_summary,
        learning,
        segments,
        ensembles,
        correlation,
        y,
        predictions
    )

    # ------------------------------------------------------
    # Final experiment summary.
    # ------------------------------------------------------

    original_mae = original_summary[
        "Mean_MAE_INR"
    ]

    tuned_mae = tuned_summary[
        "Mean_MAE_INR"
    ]

    improvement = (
        1 - tuned_mae / original_mae
    ) * 100

    summary = {
        "Experiment": EXPERIMENT_ID,

        "Model": MODEL_ID,

        "CatBoost Version": (
            catboost.__version__
        ),

        "Training Records": len(y),

        "Input Features": X.shape[1],

        "Native Categorical Features": (
            len(CATEGORICAL_FEATURES)
        ),

        "Feature Configuration": "F6",

        "Target Mode": "log",

        "Search Candidates": len(candidates),

        "Outer Folds": OUTER_FOLDS,

        "Inner Folds": INNER_FOLDS,

        "Inner Model Fits": len(inner_results),

        "Outer Refits": len(fold_results),

        "Total Model Fits": (
            len(inner_results)
            + len(fold_results)
        ),

        "Search Result Records": (
            len(search_results)
        ),

        "OOF Predictions": len(
            optimized_oof
        ),

        "Best Aggregated Candidate": int(
            candidate_summary.iloc[0][
                "Candidate_ID"
            ]
        ),

        "Best Aggregated Inner MAE INR": (
            candidate_summary.iloc[0][
                "Mean_Inner_MAE_INR"
            ]
        ),

        "Original Native CatBoost MAE INR": (
            original_mae
        ),

        "Original One-Hot CatBoost MAE INR": (
            standard_summary[
                "Mean_MAE_INR"
            ]
        ),

        "Optimized Native CatBoost MAE INR": (
            tuned_mae
        ),

        "Optimized Native CatBoost RMSE INR": (
            tuned_summary[
                "Mean_RMSE_INR"
            ]
        ),

        "Optimized Mean R2": (
            tuned_summary["Mean_R2"]
        ),

        "Optimized OOF RMSE INR": (
            tuned_summary["OOF_RMSE_INR"]
        ),

        "Optimized OOF R2": (
            tuned_summary["OOF_R2"]
        ),

        "Optimized MAPE Percentage": (
            tuned_summary[
                "OOF_MAPE_Percentage"
            ]
        ),

        "Optimized Premium MAE INR": (
            tuned_summary[
                "Premium_MAE_INR"
            ]
        ),

        "Optimized Mean Error INR": (
            tuned_summary[
                "Mean_Error_INR"
            ]
        ),

        "Within 20 Percent": (
            tuned_summary[
                "Within_20_Percent"
            ]
        ),

        "Severe Error Percentage": (
            tuned_summary[
                "Severe_Error_Percentage"
            ]
        ),

        "Negative Predictions": (
            tuned_summary[
                "Negative_Predictions"
            ]
        ),

        "Training MAE INR": (
            fold_results[
                "Training_MAE_INR"
            ].mean()
        ),

        "Generalization Gap INR": (
            fold_results[
                "MAE_Gap_INR"
            ].mean()
        ),

        "MAE Improvement Percentage": (
            improvement
        ),

        "Beats Original Native CatBoost": (
            tuned_mae < original_mae
        ),

        "Beats Optimized Gradient Boosting": (
            tuned_mae < 74244.79012628451
        ),

        "Current Individual MAE Leader": (
            individual.iloc[0]["Model_ID"]
        ),

        "Exploratory Ensembles": (
            len(ensembles)
        ),

        "Native CatBoost Ensembles": (
            len(native_ensembles)
        ),

        "Best Exploratory Ensemble": (
            best_ensemble["Model_ID"]
        ),

        "Best Exploratory Ensemble MAE INR": (
            best_ensemble["Mean_MAE_INR"]
        ),

        "Best Native CatBoost Ensemble": (
            best_native_ensemble["Model_ID"]
        ),

        "Best Native CatBoost Ensemble MAE INR": (
            best_native_ensemble[
                "Mean_MAE_INR"
            ]
        ),

        "Previous Best Ensemble MAE INR": (
            PREVIOUS_BEST_ENSEMBLE_MAE
        ),

        "Validation Tests Passed": int(
            validation["Passed"].sum()
        ),

        "Training Warning Records": (
            len(warning_table)
        ),

        "Research Figures Generated": 12,

        "Source Fingerprints": (
            len(fingerprints_before)
        ),

        "Native Categorical Processing": True,

        "Early Stopping Applied": False,

        "Dataset Modified": False,

        "Previous Reports Modified": False,

        "Reserved Test Dataset Accessed": False,

        "Final Model Selected": False,

        "Final Ensemble Selected": False,

        "Production Model Saved": False,

        "Current Run Runtime Seconds": (
            time.perf_counter() - start
        )
    }

    summary_table = pd.DataFrame(
        summary.items(),
        columns=[
            "Metric",
            "Value"
        ]
    )

    save_csv(
        summary_table,
        "optimization_experiment_summary.csv"
    )

    report_text = (
        "# Native CatBoost Optimization\n\n"
        "## Experiment Summary\n\n"
        + "\n".join(
            f"- **{key}:** {value}"
            for key, value in summary.items()
        )
        + "\n\n"
        "## Research Methodology\n\n"
        "Five verified outer folds and three "
        "inner folds were used. Preprocessing "
        "was fitted separately on each training "
        "subset. Hyperparameters were selected "
        "using mean inner validation MAE in INR.\n\n"
        "CatBoost processed categorical features "
        "natively. Outer validation learning "
        "curves were diagnostic only.\n\n"
        "Equal-weight ensemble comparisons are "
        "exploratory. Selection from the same "
        "OOF leaderboard may introduce selection "
        "bias, so independent final evaluation "
        "remains necessary.\n\n"
        "The reserved test dataset was not "
        "accessed and no production model was "
        "saved.\n"
    )

    (
        REPORT_DIR
        / "CATBOOST_NATIVE_OPTIMIZATION_REPORT.md"
    ).write_text(
        report_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print("FINAL EXPERIMENT SUMMARY")

    print("=" * 80)

    print(
        summary_table.to_string(
            index=False
        )
    )

    print("\nINDIVIDUAL MODEL RANKING")

    print(
        individual[
            [
                "Rank",
                "Model_ID",
                "Mean_MAE_INR",
                "Mean_RMSE_INR",
                "Mean_R2",
                "Premium_MAE_INR"
            ]
        ].to_string(index=False)
    )

    print("\nTOP EXPLORATORY ENSEMBLES")

    print(
        ensembles[
            [
                "Rank",
                "Model_ID",
                "Mean_MAE_INR",
                "OOF_R2",
                "Premium_MAE_INR"
            ]
        ].head(10).to_string(
            index=False
        )
    )

    print("\nReports saved to:")

    print(REPORT_DIR)

    print(
        "\nReserved test dataset remains untouched."
    )

    print("=" * 80)

    print(
        "PHASE 7.1H COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)


# ==========================================================
# 19. SCRIPT ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
