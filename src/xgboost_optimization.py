
"""
INTELLIGENT USED CAR PRICE PREDICTION
Phase 7.1D: Advanced XGBoost Hyperparameter Optimization

Experiment: E05-XGBoost
Method: Nested Cross-Validation
Feature Configuration: F5
Target Transformation: Log
Primary Metric: MAE in INR
"""

import hashlib
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    ParameterSampler,
)

from xgboost import XGBRegressor

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
    build_preprocessor,
)

from experiment_config import (
    PROJECT_ROOT,
    RANDOM_STATE,
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENT_ID = "E05-XGBoost"

MODEL_ID = "XGBoost_F5_log_tuned"

REFERENCE_MODEL = "XGBoost_F5_log"

FEATURE_CONFIGURATION = "F5"

TARGET_MODE = "log"

OUTER_FOLDS = 5
INNER_FOLDS = 3
SEARCH_CANDIDATES = 25

N_JOBS = 1
DPI = 300

PREMIUM_THRESHOLD = 2_000_000

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "xgboost"
)

FIGURE_DIR = REPORT_DIR / "figures"

ENSEMBLE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "ensemble_research"
)

OPTIMIZATION_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PRICE_BINS = [
    0,
    200_000,
    500_000,
    1_000_000,
    2_000_000,
    np.inf,
]

PRICE_LABELS = [
    "Below 2 Lakh",
    "2-5 Lakh",
    "5-10 Lakh",
    "10-20 Lakh",
    "20 Lakh and Above",
]

PARAMETER_SPACE = {
    "n_estimators": [400, 800, 1200, 1600],
    "learning_rate": [0.02, 0.05, 0.1],
    "max_depth": [3, 4, 5, 6],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.1, 1.0],
    "reg_lambda": [1.0, 5.0, 10.0],
}

ORIGINAL_PARAMETERS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_child_weight": 1,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
}

PARAMETER_PREFIX = "model__regressor__"

sns.set_theme(style="whitegrid")


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_csv(dataframe, filename):

    path = REPORT_DIR / filename

    dataframe.to_csv(
        path,
        index=False,
    )

    return path


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close()


def improvement_percentage(reference, current):

    if reference == 0:
        return np.nan

    return (
        (reference - current)
        / reference
        * 100
    )


# ============================================================
# 3. DENSE FEATURE TRANSFORMER
# ============================================================

class DenseTransformer(
    BaseEstimator,
    TransformerMixin,
):

    def fit(self, X, y=None):

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        if sparse.issparse(X):

            X = X.toarray()

        X = np.asarray(
            X,
            dtype=np.float64,
        )

        if not np.isfinite(X).all():

            raise ValueError(
                "Non-finite dense features detected."
            )

        return X

    def get_feature_names_out(
        self,
        input_features=None,
    ):

        if input_features is None:

            return np.asarray([
                f"x{i}"
                for i in range(
                    self.n_features_in_
                )
            ])

        return np.asarray(input_features)


# ============================================================
# 4. SOURCE INTEGRITY
# ============================================================

def verify_previous_manifest():

    manifest_path = (
        ENSEMBLE_DIR
        / "ensemble_source_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    records = []

    for _, row in manifest.iterrows():

        path = (
            PROJECT_ROOT
            / str(row["Relative_Path"])
        )

        exists = path.exists()

        actual_hash = (
            sha256_file(path)
            if exists
            else None
        )

        records.append({
            "Relative_Path": row["Relative_Path"],
            "Expected_SHA256": row["SHA256"],
            "Actual_SHA256": actual_hash,
            "Passed": (
                exists
                and actual_hash == row["SHA256"]
            ),
        })

    results = pd.DataFrame(records)

    save_csv(
        results,
        "previous_source_integrity.csv",
    )

    assert results["Passed"].all(), (
        "Previous experiment integrity failed."
    )

    return results


def locate_optimized_predictions(directory):

    preferred = [
        directory / "optimized_oof_predictions.csv",
        directory / "tuned_oof_predictions.csv",
        directory / "ridge_oof_predictions.csv",
    ]

    required = {
        "Training_Row_Index",
        "Actual_Price_INR",
        "Predicted_Price_INR",
    }

    for path in preferred:

        if path.exists():

            columns = set(
                pd.read_csv(
                    path,
                    nrows=0,
                ).columns
            )

            if required.issubset(columns):
                return path

    candidates = []

    for path in sorted(
        directory.glob("*oof*.csv")
    ):

        columns = set(
            pd.read_csv(
                path,
                nrows=0,
            ).columns
        )

        if required.issubset(columns):

            candidates.append(path)

    if len(candidates) != 1:

        raise RuntimeError(
            f"Cannot uniquely identify OOF file "
            f"in {directory}: {candidates}"
        )

    return candidates[0]


def get_reference_paths():

    return {
        "Ridge_F6_log_tuned":
            locate_optimized_predictions(
                OPTIMIZATION_DIR / "ridge"
            ),

        "Random_Forest_F6_log_tuned":
            locate_optimized_predictions(
                OPTIMIZATION_DIR / "random_forest"
            ),

        "Gradient_Boosting_F5_log_tuned":
            locate_optimized_predictions(
                OPTIMIZATION_DIR
                / "gradient_boosting"
            ),
    }


def capture_fingerprints(reference_paths):

    paths = [
        PROJECT_ROOT
        / "data"
        / "processed"
        / "train_physics_validated_features.csv",

        PROJECT_ROOT
        / "reports"
        / "experiments"
        / "cv_fold_assignments.csv",

        ENSEMBLE_DIR
        / "complete_model_ranking.csv",

        ENSEMBLE_DIR
        / "complete_oof_predictions.csv",

        ENSEMBLE_DIR
        / "ensemble_source_manifest.csv",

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
        / "xgboost_training.py",

        PROJECT_ROOT
        / "src"
        / "xgboost_optimization.py",
    ]

    paths.extend(reference_paths.values())

    records = []

    for path in paths:

        if not path.exists():

            raise FileNotFoundError(path)

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "File_Size_Bytes": path.stat().st_size,
            "SHA256": sha256_file(path),
        })

    return pd.DataFrame(records)


def verify_current_fingerprints(manifest):

    return all(
        sha256_file(
            PROJECT_ROOT / row["Relative_Path"]
        ) == row["SHA256"]

        for _, row in manifest.iterrows()
    )


# ============================================================
# 5. REFERENCE PREDICTIONS
# ============================================================

def normalize_predictions(
    dataframe,
    model_id,
    actual_prices,
    fold_assignments,
):

    dataframe = dataframe.copy()

    if "Model_ID" in dataframe.columns:

        available = set(
            dataframe["Model_ID"].astype(str)
        )

        if model_id in available:

            dataframe = dataframe.loc[
                dataframe["Model_ID"] == model_id
            ].copy()

        elif len(available) > 1:

            raise ValueError(
                f"Ambiguous model in {model_id}"
            )

    if (
        "Fold" not in dataframe.columns
        and "Outer_Fold" in dataframe.columns
    ):

        dataframe = dataframe.rename(
            columns={"Outer_Fold": "Fold"}
        )

    required = [
        "Training_Row_Index",
        "Fold",
        "Actual_Price_INR",
        "Predicted_Price_INR",
    ]

    dataframe = (
        dataframe[required]
        .sort_values("Training_Row_Index")
        .reset_index(drop=True)
    )

    assert len(dataframe) == len(actual_prices)

    assert np.array_equal(
        dataframe["Training_Row_Index"],
        np.arange(len(actual_prices)),
    )

    assert np.array_equal(
        dataframe["Fold"],
        fold_assignments,
    )

    assert np.allclose(
        dataframe["Actual_Price_INR"],
        actual_prices,
        rtol=0,
        atol=1e-8,
    )

    assert np.isfinite(
        dataframe["Predicted_Price_INR"]
    ).all()

    dataframe["Model_ID"] = model_id

    dataframe["Residual_INR"] = (
        dataframe["Actual_Price_INR"]
        - dataframe["Predicted_Price_INR"]
    )

    dataframe["Absolute_Error_INR"] = (
        dataframe["Residual_INR"].abs()
    )

    dataframe["Percentage_Error"] = (
        dataframe["Absolute_Error_INR"]
        / dataframe["Actual_Price_INR"]
        * 100
    )

    return dataframe


def load_reference_predictions(
    reference_paths,
    actual_prices,
    fold_assignments,
):

    consolidated = pd.read_csv(
        ENSEMBLE_DIR
        / "complete_oof_predictions.csv"
    )

    original = consolidated.loc[
        consolidated["Model_ID"]
        == REFERENCE_MODEL
    ].copy()

    references = {
        REFERENCE_MODEL:
            normalize_predictions(
                original,
                REFERENCE_MODEL,
                actual_prices,
                fold_assignments,
            )
    }

    for model_id, path in reference_paths.items():

        references[model_id] = (
            normalize_predictions(
                pd.read_csv(path),
                model_id,
                actual_prices,
                fold_assignments,
            )
        )

    return references


# ============================================================
# 6. SEARCH CANDIDATES
# ============================================================

def generate_candidates():

    sampled = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=SEARCH_CANDIDATES - 1,
            random_state=RANDOM_STATE,
        )
    )

    candidates = [
        ORIGINAL_PARAMETERS.copy()
    ] + sampled

    records = []

    search_grid = []

    for candidate_id, parameters in enumerate(
        candidates,
        start=1,
    ):

        records.append({
            "Candidate_ID": candidate_id,
            **parameters,
            "Is_Original": candidate_id == 1,
        })

        search_grid.append({
            PARAMETER_PREFIX + key: [value]
            for key, value
            in parameters.items()
        })

    dataframe = pd.DataFrame(records)

    assert len(dataframe) == SEARCH_CANDIDATES

    assert not dataframe[
        list(PARAMETER_SPACE)
    ].duplicated().any()

    save_csv(
        dataframe,
        "sampled_hyperparameter_candidates.csv",
    )

    return dataframe, search_grid


def identify_candidate(parameters, candidates):

    mask = np.ones(
        len(candidates),
        dtype=bool,
    )

    for key in PARAMETER_SPACE:

        mask &= np.isclose(
            candidates[key].astype(float),
            float(
                parameters[
                    PARAMETER_PREFIX + key
                ]
            ),
        )

    matched = candidates.loc[mask]

    assert len(matched) == 1

    return int(
        matched.iloc[0]["Candidate_ID"]
    )


# ============================================================
# 7. XGBOOST PIPELINE
# ============================================================

def build_xgboost_pipeline():

    estimator = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=0,
        importance_type="gain",
        missing=np.nan,
        **ORIGINAL_PARAMETERS,
    )

    transformed_target = (
        TransformedTargetRegressor(
            regressor=estimator,
            func=np.log,
            inverse_func=np.exp,
            check_inverse=True,
        )
    )

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                configuration=FEATURE_CONFIGURATION,
                scale=False,
            ),
        ),
        (
            "dense",
            DenseTransformer(),
        ),
        (
            "model",
            transformed_target,
        ),
    ])


# ============================================================
# 8. NESTED CROSS-VALIDATION
# ============================================================

def run_nested_optimization(
    X,
    y,
    outer_splits,
    candidates,
    search_grid,
):

    fold_records = []
    prediction_records = []
    search_records = []
    parameter_records = []
    split_records = []
    warning_records = []
    importance_records = []
    learning_records = []

    for outer_fold, (
        train_index,
        validation_index,
    ) in enumerate(
        outer_splits,
        start=1,
    ):

        print_section(
            f"OUTER FOLD {outer_fold}/{OUTER_FOLDS}"
        )

        fold_start = time.perf_counter()

        X_train = X.iloc[train_index]
        y_train = y.iloc[train_index]

        X_validation = X.iloc[validation_index]
        y_validation = y.iloc[validation_index]

        inner_cv = KFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + outer_fold,
        )

        inner_splits = list(
            inner_cv.split(X_train, y_train)
        )

        inner_coverage = np.zeros(
            len(train_index),
            dtype=int,
        )

        for inner_fold, (
            inner_train,
            inner_validation,
        ) in enumerate(
            inner_splits,
            start=1,
        ):

            global_train = train_index[inner_train]

            global_validation = (
                train_index[inner_validation]
            )

            overlap = len(
                np.intersect1d(
                    global_train,
                    global_validation,
                )
            )

            outer_overlap = len(
                np.intersect1d(
                    np.concatenate([
                        global_train,
                        global_validation,
                    ]),
                    validation_index,
                )
            )

            inner_coverage[
                inner_validation
            ] += 1

            split_records.append({
                "Outer_Fold": outer_fold,
                "Inner_Fold": inner_fold,
                "Inner_Training_Records":
                    len(inner_train),
                "Inner_Validation_Records":
                    len(inner_validation),
                "Inner_Overlap": overlap,
                "Outer_Validation_Overlap":
                    outer_overlap,
                "Passed": (
                    overlap == 0
                    and outer_overlap == 0
                ),
            })

        assert np.all(inner_coverage == 1)

        search = GridSearchCV(
            estimator=build_xgboost_pipeline(),
            param_grid=search_grid,
            scoring={
                "MAE": "neg_mean_absolute_error",
                "RMSE": "neg_root_mean_squared_error",
                "R2": "r2",
            },
            refit="MAE",
            cv=inner_splits,
            n_jobs=N_JOBS,
            return_train_score=True,
            error_score="raise",
            verbose=2,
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
                "Message": str(warning.message),
            })

        best_pipeline = search.best_estimator_

        selected_candidate = identify_candidate(
            search.best_params_,
            candidates,
        )

        validation_predictions = (
            best_pipeline.predict(X_validation)
        )

        training_predictions = (
            best_pipeline.predict(X_train)
        )

        assert np.isfinite(
            validation_predictions
        ).all()

        assert (
            validation_predictions > 0
        ).all()

        validation_metrics = calculate_metrics(
            y_validation,
            validation_predictions,
        )

        training_metrics = calculate_metrics(
            y_train,
            training_predictions,
        )

        results = search.cv_results_

        original_inner_mae = None

        for result_index, parameters in enumerate(
            results["params"]
        ):

            candidate_id = identify_candidate(
                parameters,
                candidates,
            )

            inner_mae = -float(
                results["mean_test_MAE"][
                    result_index
                ]
            )

            if candidate_id == 1:

                original_inner_mae = inner_mae

            record = {
                "Outer_Fold": outer_fold,
                "Candidate_ID": candidate_id,
                **{
                    key: parameters[
                        PARAMETER_PREFIX + key
                    ]
                    for key in PARAMETER_SPACE
                },
                "Mean_Inner_MAE_INR": inner_mae,
                "SD_Inner_MAE_INR":
                    results["std_test_MAE"][
                        result_index
                    ],
                "Mean_Inner_RMSE_INR":
                    -results["mean_test_RMSE"][
                        result_index
                    ],
                "Mean_Inner_R2":
                    results["mean_test_R2"][
                        result_index
                    ],
                "Mean_Inner_Training_MAE_INR":
                    -results["mean_train_MAE"][
                        result_index
                    ],
                "Inner_Rank":
                    results["rank_test_MAE"][
                        result_index
                    ],
                "Mean_Fit_Time_Seconds":
                    results["mean_fit_time"][
                        result_index
                    ],
                "Selected":
                    result_index
                    == search.best_index_,
                "Is_Original":
                    candidate_id == 1,
            }

            for inner_fold in range(INNER_FOLDS):

                record[
                    f"Inner_Fold_{inner_fold + 1}_MAE"
                ] = -results[
                    f"split{inner_fold}_test_MAE"
                ][result_index]

            search_records.append(record)

        assert original_inner_mae is not None

        selected_parameters = {
            key: search.best_params_[
                PARAMETER_PREFIX + key
            ]
            for key in PARAMETER_SPACE
        }

        fitted_model = (
            best_pipeline
            .named_steps["model"]
            .regressor_
        )

        feature_names = (
            best_pipeline
            .named_steps["preprocessor"]
            .get_feature_names_out()
        )

        feature_importance = (
            fitted_model.feature_importances_
        )

        assert (
            len(feature_names)
            == len(feature_importance)
        )

        for name, importance in zip(
            feature_names,
            feature_importance,
        ):

            importance_records.append({
                "Outer_Fold": outer_fold,
                "Feature": name,
                "Importance": float(importance),
            })

        parameter_records.append({
            "Outer_Fold": outer_fold,
            "Selected_Candidate_ID":
                selected_candidate,
            **selected_parameters,
            "Original_Inner_MAE_INR":
                original_inner_mae,
            "Selected_Inner_MAE_INR":
                -search.best_score_,
            "Inner_MAE_Reduction_INR":
                original_inner_mae
                + search.best_score_,
            "Outer_MAE_INR":
                validation_metrics["MAE_INR"],
        })

        for position, actual, predicted in zip(
            validation_index,
            y_validation,
            validation_predictions,
        ):

            prediction_records.append({
                "Training_Row_Index": int(position),
                "Model_ID": MODEL_ID,
                "Fold": outer_fold,
                "Actual_Price_INR": float(actual),
                "Predicted_Price_INR":
                    float(predicted),
                "Residual_INR":
                    float(actual - predicted),
                "Absolute_Error_INR":
                    float(abs(actual - predicted)),
                "Percentage_Error":
                    float(
                        abs(actual - predicted)
                        / actual
                        * 100
                    ),
            })

        # ----------------------------------------------------
        # Diagnostic boosting curves
        #
        # These use the outer validation fold only for
        # diagnostics after hyperparameter selection.
        # No early stopping or stage selection is performed.
        # ----------------------------------------------------

        dense_validation = (
            best_pipeline
            .named_steps["preprocessor"]
            .transform(X_validation)
        )

        dense_validation = (
            best_pipeline
            .named_steps["dense"]
            .transform(dense_validation)
        )

        fitted_stages = (
            fitted_model
            .get_booster()
            .num_boosted_rounds()
        )

        diagnostic_stages = sorted(
            set(
                list(
                    range(
                        25,
                        fitted_stages + 1,
                        25,
                    )
                )
                + [1, fitted_stages]
            )
        )

        for stage in diagnostic_stages:

            log_prediction = fitted_model.predict(
                dense_validation,
                iteration_range=(0, stage),
            )

            stage_predictions = np.exp(
                log_prediction.astype(np.float64)
            )

            stage_mae = np.mean(
                np.abs(
                    y_validation.to_numpy()
                    - stage_predictions
                )
            )

            learning_records.append({
                "Outer_Fold": outer_fold,
                "Stage": stage,
                "Validation_MAE_INR": stage_mae,
                "Fitted_Stages": fitted_stages,
                "Diagnostic_Only": True,
                "Used_For_Model_Selection": False,
            })

        fold_records.append({
            "Experiment": EXPERIMENT_ID,
            "Model_ID": MODEL_ID,
            "Outer_Fold": outer_fold,
            "Training_Records": len(train_index),
            "Validation_Records":
                len(validation_index),
            "Encoded_Features":
                len(feature_names),
            "Selected_Candidate_ID":
                selected_candidate,
            **selected_parameters,
            **validation_metrics,
            "Training_MAE_INR":
                training_metrics["MAE_INR"],
            "Training_R2":
                training_metrics["R2"],
            "MAE_Generalization_Gap_INR":
                validation_metrics["MAE_INR"]
                - training_metrics["MAE_INR"],
            "Best_Inner_MAE_INR":
                -search.best_score_,
            "Fitted_Stages": fitted_stages,
            "Training_Warnings": len(captured),
            "Runtime_Seconds":
                time.perf_counter() - fold_start,
        })

        print(
            f"\nSelected candidate: "
            f"{selected_candidate}"
        )

        print(
            f"Best inner MAE: "
            f"INR {-search.best_score_:,.2f}"
        )

        print(
            f"Outer MAE: INR "
            f"{validation_metrics['MAE_INR']:,.2f}"
        )

        # Progress snapshots. These are not resume checkpoints.

        save_csv(
            pd.DataFrame(fold_records),
            "progress_fold_results.csv",
        )

        save_csv(
            pd.DataFrame(search_records),
            "progress_search_results.csv",
        )

        save_csv(
            pd.DataFrame(prediction_records),
            "progress_oof_predictions.csv",
        )

    return {
        "folds": pd.DataFrame(fold_records),

        "predictions": (
            pd.DataFrame(prediction_records)
            .sort_values("Training_Row_Index")
            .reset_index(drop=True)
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
                "Message",
            ],
        ),

        "importance": pd.DataFrame(
            importance_records
        ),

        "learning": pd.DataFrame(
            learning_records
        ),
    }


# ============================================================
# 9. PERFORMANCE SUMMARIZATION
# ============================================================

def summarize_predictions(
    model_id,
    predictions,
):

    actual = predictions[
        "Actual_Price_INR"
    ].to_numpy()

    predicted = predictions[
        "Predicted_Price_INR"
    ].to_numpy()

    metrics = calculate_metrics(
        actual,
        predicted,
    )

    fold_metrics = []

    for fold, group in predictions.groupby("Fold"):

        fold_metrics.append(
            calculate_metrics(
                group["Actual_Price_INR"],
                group["Predicted_Price_INR"],
            )
        )

    fold_metrics = pd.DataFrame(fold_metrics)

    percentage_error = (
        np.abs(actual - predicted)
        / actual
        * 100
    )

    premium_mask = actual >= PREMIUM_THRESHOLD

    return {
        "Model_ID": model_id,

        "Mean_MAE_INR":
            fold_metrics["MAE_INR"].mean(),

        "SD_MAE_INR":
            fold_metrics["MAE_INR"].std(ddof=1),

        "Mean_RMSE_INR":
            fold_metrics["RMSE_INR"].mean(),

        "Mean_R2":
            fold_metrics["R2"].mean(),

        "OOF_MAE_INR":
            metrics["MAE_INR"],

        "OOF_RMSE_INR":
            metrics["RMSE_INR"],

        "OOF_R2":
            metrics["R2"],

        "OOF_MAPE_Percentage":
            metrics["MAPE_Percentage"],

        "Mean_Error_INR":
            np.mean(predicted - actual),

        "Absolute_Mean_Bias_INR":
            abs(np.mean(predicted - actual)),

        "Median_AE_INR":
            np.median(np.abs(actual - predicted)),

        "Within_10_Percent":
            np.mean(percentage_error <= 10) * 100,

        "Within_20_Percent":
            np.mean(percentage_error <= 20) * 100,

        "Within_30_Percent":
            np.mean(percentage_error <= 30) * 100,

        "Severe_Error_Percentage":
            np.mean(percentage_error > 50) * 100,

        "Premium_Records":
            int(premium_mask.sum()),

        "Premium_MAE_INR":
            np.mean(
                np.abs(
                    actual[premium_mask]
                    - predicted[premium_mask]
                )
            ),

        "Premium_Mean_Error_INR":
            np.mean(
                predicted[premium_mask]
                - actual[premium_mask]
            ),

        "Negative_Predictions":
            int((predicted < 0).sum()),

        "Zero_Predictions":
            int((predicted == 0).sum()),
    }


# ============================================================
# 10. BENCHMARK COMPARISON
# ============================================================

def compare_benchmark_metrics(
    individual_comparison,
):

    metric_directions = {
        "Mean_MAE_INR": "lower",
        "Mean_RMSE_INR": "lower",
        "Mean_R2": "higher",
        "OOF_MAPE_Percentage": "lower",
        "Absolute_Mean_Bias_INR": "lower",
        "Premium_MAE_INR": "lower",
        "Within_20_Percent": "higher",
        "Severe_Error_Percentage": "lower",
        "Negative_Predictions": "lower",
    }

    tuned = individual_comparison.loc[
        individual_comparison["Model_ID"]
        == MODEL_ID
    ].iloc[0]

    records = []

    for _, reference in (
        individual_comparison.iterrows()
    ):

        if reference["Model_ID"] == MODEL_ID:
            continue

        for metric, direction in (
            metric_directions.items()
        ):

            reference_value = reference[metric]
            tuned_value = tuned[metric]

            improvement = (
                reference_value - tuned_value
                if direction == "lower"
                else tuned_value - reference_value
            )

            status = (
                "Equal"
                if np.isclose(
                    improvement,
                    0,
                    atol=1e-9,
                    rtol=0,
                )
                else (
                    "Improved"
                    if improvement > 0
                    else "Worse"
                )
            )

            records.append({
                "Reference_Model":
                    reference["Model_ID"],
                "Metric": metric,
                "Reference_Value":
                    reference_value,
                "Tuned_Value": tuned_value,
                "Improvement": improvement,
                "Status": status,
            })

    return pd.DataFrame(records)


def compare_paired_predictions(
    tuned,
    references,
):

    row_records = []
    fold_records = []

    for model_id, reference in (
        references.items()
    ):

        paired = pd.DataFrame({
            "Training_Row_Index":
                tuned["Training_Row_Index"],

            "Fold": tuned["Fold"],

            "Actual_Price_INR":
                tuned["Actual_Price_INR"],

            "Reference_Model": model_id,

            "Reference_Prediction_INR":
                reference["Predicted_Price_INR"],

            "Tuned_Prediction_INR":
                tuned["Predicted_Price_INR"],

            "Reference_Absolute_Error_INR":
                reference["Absolute_Error_INR"],

            "Tuned_Absolute_Error_INR":
                tuned["Absolute_Error_INR"],
        })

        paired["AE_Reduction_INR"] = (
            paired["Reference_Absolute_Error_INR"]
            - paired["Tuned_Absolute_Error_INR"]
        )

        paired["Improved"] = (
            paired["AE_Reduction_INR"] > 0
        )

        row_records.append(paired)

        for fold, group in paired.groupby("Fold"):

            reference_mae = group[
                "Reference_Absolute_Error_INR"
            ].mean()

            tuned_mae = group[
                "Tuned_Absolute_Error_INR"
            ].mean()

            fold_records.append({
                "Reference_Model": model_id,
                "Fold": fold,
                "Reference_MAE_INR": reference_mae,
                "Tuned_MAE_INR": tuned_mae,
                "MAE_Improvement_Percentage":
                    improvement_percentage(
                        reference_mae,
                        tuned_mae,
                    ),
                "Improved":
                    tuned_mae < reference_mae,
            })

    return (
        pd.concat(
            row_records,
            ignore_index=True,
        ),
        pd.DataFrame(fold_records),
    )


# ============================================================
# 11. PRICE SEGMENT ANALYSIS
# ============================================================

def analyze_price_segments(all_predictions):

    records = []

    for model_id, dataframe in (
        all_predictions.items()
    ):

        dataframe = dataframe.copy()

        dataframe["Price_Segment"] = pd.cut(
            dataframe["Actual_Price_INR"],
            bins=PRICE_BINS,
            labels=PRICE_LABELS,
            right=False,
        )

        for segment, group in dataframe.groupby(
            "Price_Segment",
            observed=False,
        ):

            if group.empty:
                continue

            metrics = calculate_metrics(
                group["Actual_Price_INR"],
                group["Predicted_Price_INR"],
            )

            records.append({
                "Model_ID": model_id,
                "Price_Segment": str(segment),
                "Records": len(group),
                "MAE_INR": metrics["MAE_INR"],
                "RMSE_INR": metrics["RMSE_INR"],
                "MAPE_Percentage":
                    metrics["MAPE_Percentage"],
                "Mean_Error_INR":
                    metrics["Mean_Error_INR"],
            })

    return pd.DataFrame(records)


# ============================================================
# 12. HYPERPARAMETER STABILITY
# ============================================================

def analyze_candidates(search_results):

    aggregation = {
        key: (key, "first")
        for key in PARAMETER_SPACE
    }

    aggregation.update({
        "Mean_Inner_MAE_INR":
            ("Mean_Inner_MAE_INR", "mean"),

        "SD_Inner_MAE_INR":
            ("Mean_Inner_MAE_INR", "std"),

        "Mean_Inner_RMSE_INR":
            ("Mean_Inner_RMSE_INR", "mean"),

        "Mean_Inner_R2":
            ("Mean_Inner_R2", "mean"),

        "Times_Selected":
            ("Selected", "sum"),
    })

    summary = (
        search_results
        .groupby("Candidate_ID")
        .agg(**aggregation)
        .reset_index()
        .sort_values("Mean_Inner_MAE_INR")
        .reset_index(drop=True)
    )

    summary.insert(
        0,
        "Rank",
        np.arange(1, len(summary) + 1),
    )

    effects = []

    for parameter in PARAMETER_SPACE:

        for value, group in search_results.groupby(
            parameter
        ):

            effects.append({
                "Hyperparameter": parameter,
                "Value": value,
                "Evaluations": len(group),
                "Mean_Inner_MAE_INR":
                    group["Mean_Inner_MAE_INR"].mean(),
                "Best_Inner_MAE_INR":
                    group["Mean_Inner_MAE_INR"].min(),
                "Times_Selected":
                    int(group["Selected"].sum()),
            })

    return summary, pd.DataFrame(effects)


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

def get_feature_group(feature):

    feature = str(feature)

    if "__" in feature:

        feature = feature.split("__", 1)[1]

    categorical_groups = [
        "brand_model",
        "seller_type",
        "transmission",
        "mileage_unit",
        "brand",
        "fuel",
        "owner",
        "name",
    ]

    for group in categorical_groups:

        if feature.startswith(group + "_"):

            return group

    return feature


def summarize_feature_importance(raw_importance):

    matrix = raw_importance.pivot_table(
        index="Feature",
        columns="Outer_Fold",
        values="Importance",
        aggfunc="sum",
        fill_value=0,
    )

    summary = pd.DataFrame({
        "Feature": matrix.index,
        "Mean_Importance": matrix.mean(axis=1),
        "SD_Importance": matrix.std(axis=1),
    }).reset_index(drop=True)

    summary["Feature_Group"] = (
        summary["Feature"]
        .apply(get_feature_group)
    )

    summary["Importance_Percentage"] = (
        summary["Mean_Importance"]
        / summary["Mean_Importance"].sum()
        * 100
    )

    summary = summary.sort_values(
        "Importance_Percentage",
        ascending=False,
    )

    grouped = (
        summary
        .groupby("Feature_Group")[
            "Importance_Percentage"
        ]
        .sum()
        .reset_index()
        .sort_values(
            "Importance_Percentage",
            ascending=False,
        )
    )

    return summary, grouped


# ============================================================
# 14. LEARNING CURVE DIAGNOSTICS
# ============================================================

def summarize_learning_curves(learning):

    records = []

    for fold, group in learning.groupby(
        "Outer_Fold"
    ):

        best = group.loc[
            group["Validation_MAE_INR"].idxmin()
        ]

        final = group.loc[
            group["Stage"].idxmax()
        ]

        records.append({
            "Outer_Fold": fold,
            "Fitted_Stages":
                int(final["Fitted_Stages"]),
            "Diagnostic_Best_Stage":
                int(best["Stage"]),
            "Best_Stage_Validation_MAE_INR":
                best["Validation_MAE_INR"],
            "Final_Stage_Validation_MAE_INR":
                final["Validation_MAE_INR"],
            "Best_Stage_Is_Final":
                best["Stage"] == final["Stage"],
            "Diagnostic_Only": True,
            "Used_For_Model_Selection": False,
        })

    return pd.DataFrame(records)


# ============================================================
# 15. EXPLORATORY ENSEMBLE ANALYSIS
# ============================================================

def analyze_ensembles(all_predictions):

    model_aliases = {
        "Ridge": "Ridge_F6_log_tuned",
        "RF": "Random_Forest_F6_log_tuned",
        "GB": "Gradient_Boosting_F5_log_tuned",
        "XGB": MODEL_ID,
    }

    aliases = list(model_aliases)

    base = all_predictions[
        model_aliases["Ridge"]
    ].copy()

    summaries = []
    prediction_frames = []
    weight_records = []

    for size in range(2, len(aliases) + 1):

        for combination in itertools.combinations(
            aliases,
            size,
        ):

            ensemble_id = (
                "_".join(combination) + "_Equal"
            )

            component_predictions = np.column_stack([
                all_predictions[
                    model_aliases[alias]
                ]["Predicted_Price_INR"].to_numpy()

                for alias in combination
            ])

            predicted = component_predictions.mean(
                axis=1
            )

            ensemble = base[[
                "Training_Row_Index",
                "Fold",
                "Actual_Price_INR",
            ]].copy()

            ensemble["Model_ID"] = ensemble_id

            ensemble["Predicted_Price_INR"] = (
                predicted
            )

            ensemble["Residual_INR"] = (
                ensemble["Actual_Price_INR"]
                - predicted
            )

            ensemble["Absolute_Error_INR"] = (
                ensemble["Residual_INR"].abs()
            )

            ensemble["Percentage_Error"] = (
                ensemble["Absolute_Error_INR"]
                / ensemble["Actual_Price_INR"]
                * 100
            )

            summaries.append({
                **summarize_predictions(
                    ensemble_id,
                    ensemble,
                ),
                "Components": size,
                "Exploratory_Only": True,
            })

            prediction_frames.append(ensemble)

            for alias in combination:

                weight_records.append({
                    "Ensemble_ID": ensemble_id,
                    "Component_Model":
                        model_aliases[alias],
                    "Weight": 1 / size,
                })

    residuals = pd.DataFrame({
        alias: all_predictions[
            model_id
        ]["Residual_INR"].to_numpy()

        for alias, model_id
        in model_aliases.items()
    })

    return (
        pd.DataFrame(summaries)
        .sort_values("Mean_MAE_INR")
        .reset_index(drop=True),

        pd.concat(
            prediction_frames,
            ignore_index=True,
        ),

        pd.DataFrame(weight_records),

        residuals.corr(method="pearson"),
    )


# ============================================================
# 16. RESEARCH VISUALIZATIONS
# ============================================================

def create_figures(
    individual,
    candidates,
    effects,
    results,
    grouped_importance,
    segments,
    ensembles,
    residual_correlation,
    paired_folds,
):

    # Figure 1: Individual MAE

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=individual,
        x="Mean_MAE_INR",
        y="Model_ID",
        color="steelblue",
    )

    plt.title("Individual Model MAE Comparison")

    save_figure("01_individual_model_mae.png")

    # Figure 2: Individual RMSE

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=individual.sort_values(
            "Mean_RMSE_INR"
        ),
        x="Mean_RMSE_INR",
        y="Model_ID",
        color="teal",
    )

    plt.title("Individual Model RMSE Comparison")

    save_figure("02_individual_model_rmse.png")

    # Figure 3: Mean R2

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=individual.sort_values(
            "Mean_R2",
            ascending=False,
        ),
        x="Mean_R2",
        y="Model_ID",
        color="seagreen",
    )

    plt.title("Individual Model Mean R2")

    save_figure("03_individual_model_r2.png")

    # Figure 4: Top search candidates

    plt.figure(figsize=(11, 6))

    top = candidates.head(15).copy()

    top["Candidate"] = (
        top["Candidate_ID"].astype(str)
    )

    sns.barplot(
        data=top,
        x="Mean_Inner_MAE_INR",
        y="Candidate",
        color="slateblue",
    )

    plt.title("Top XGBoost Hyperparameter Candidates")

    save_figure("04_candidate_ranking.png")

    # Figure 5: Fold performance

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=results["folds"],
        x="Outer_Fold",
        y="MAE_INR",
        color="steelblue",
    )

    plt.title("Optimized XGBoost Outer Fold MAE")

    save_figure("05_outer_fold_mae.png")

    # Figure 6: Generalization gap

    training_validation = results["folds"].melt(
        id_vars="Outer_Fold",
        value_vars=[
            "Training_MAE_INR",
            "MAE_INR",
        ],
        var_name="Dataset",
        value_name="MAE",
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=training_validation,
        x="Outer_Fold",
        y="MAE",
        hue="Dataset",
    )

    plt.title("Training and Validation MAE")

    save_figure("06_generalization_gap.png")

    # Figure 7: Actual versus predicted

    predictions = results["predictions"]

    plt.figure(figsize=(8, 8))

    plt.scatter(
        predictions["Actual_Price_INR"],
        predictions["Predicted_Price_INR"],
        alpha=0.35,
        s=12,
    )

    lower = min(
        predictions["Actual_Price_INR"].min(),
        predictions["Predicted_Price_INR"].min(),
    )

    upper = max(
        predictions["Actual_Price_INR"].max(),
        predictions["Predicted_Price_INR"].max(),
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="red",
    )

    plt.xlabel("Actual price (INR)")
    plt.ylabel("Predicted price (INR)")
    plt.title("Actual vs Predicted Price")

    save_figure("07_actual_vs_predicted.png")

    # Figure 8: Residual distribution

    plt.figure(figsize=(10, 6))

    sns.histplot(
        predictions["Residual_INR"],
        bins=70,
        kde=True,
    )

    plt.axvline(0, color="red", linestyle="--")

    plt.title("OOF Residual Distribution")

    save_figure("08_residual_distribution.png")

    # Figure 9: Residual scatter

    plt.figure(figsize=(10, 6))

    plt.scatter(
        predictions["Predicted_Price_INR"],
        predictions["Residual_INR"],
        alpha=0.3,
        s=12,
    )

    plt.axhline(0, color="red", linestyle="--")

    plt.xlabel("Predicted price (INR)")
    plt.ylabel("Actual minus predicted (INR)")
    plt.title("Residuals vs Predicted Price")

    save_figure("09_residual_scatter.png")

    # Figure 10: Feature importance

    plt.figure(figsize=(11, 8))

    sns.barplot(
        data=grouped_importance.head(15),
        x="Importance_Percentage",
        y="Feature_Group",
        color="teal",
    )

    plt.title("Grouped XGBoost Gain Importance")

    save_figure("10_grouped_feature_importance.png")

    # Figure 11: Price segment MAE

    plt.figure(figsize=(15, 7))

    sns.barplot(
        data=segments,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID",
        order=PRICE_LABELS,
    )

    plt.xticks(rotation=20)

    plt.title("Price Segment Error Comparison")

    save_figure("11_price_segment_mae.png")

    # Figure 12: Learning curves

    plt.figure(figsize=(11, 6))

    sns.lineplot(
        data=results["learning"],
        x="Stage",
        y="Validation_MAE_INR",
        hue="Outer_Fold",
        palette="tab10",
    )

    plt.title(
        "Outer Validation Boosting Curves "
        "(Diagnostic Only)"
    )

    save_figure("12_boosting_learning_curves.png")

    # Figure 13: Residual correlation

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        residual_correlation,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=-1,
        vmax=1,
    )

    plt.title("Model Residual Correlation")

    save_figure("13_residual_correlation.png")

    # Figure 14: Ensemble comparison

    plt.figure(figsize=(11, 8))

    sns.barplot(
        data=ensembles,
        x="Mean_MAE_INR",
        y="Model_ID",
        color="seagreen",
    )

    plt.title("Exploratory Equal-Weight Ensembles")

    save_figure("14_ensemble_comparison.png")

    # Figure 15: Paired fold improvements

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=paired_folds,
        x="Fold",
        y="MAE_Improvement_Percentage",
        hue="Reference_Model",
    )

    plt.axhline(0, color="black")

    plt.title("Paired Fold MAE Improvement")

    save_figure("15_paired_fold_improvement.png")

    # Figure 16: Hyperparameter marginal effects

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(14, 17),
    )

    for ax, parameter in zip(
        axes.flat,
        PARAMETER_SPACE,
    ):

        subset = effects.loc[
            effects["Hyperparameter"]
            == parameter
        ].sort_values("Value")

        ax.plot(
            subset["Value"],
            subset["Mean_Inner_MAE_INR"],
            marker="o",
        )

        ax.set_title(parameter)
        ax.set_ylabel("Mean inner MAE")

    fig.suptitle(
        "Descriptive Hyperparameter Effects",
        fontsize=16,
    )

    save_figure("16_hyperparameter_effects.png")


# ============================================================
# 17. VALIDATION TESTS
# ============================================================

def validate_experiment(
    X,
    y,
    candidates,
    results,
    previous_integrity,
    manifest,
    individual,
    segments,
    paired_rows,
    paired_folds,
    candidate_summary,
    grouped_importance,
    ensembles,
    ensemble_predictions,
    ensemble_weights,
    residual_correlation,
    fold_assignments,
):

    predictions = results["predictions"]
    folds = results["folds"]
    search = results["search"]
    parameters = results["parameters"]

    original = individual.loc[
        individual["Model_ID"]
        == REFERENCE_MODEL
    ].iloc[0]

    tuned = individual.loc[
        individual["Model_ID"]
        == MODEL_ID
    ].iloc[0]

    previous_blend = ensembles.loc[
        ensembles["Model_ID"]
        == "Ridge_RF_GB_Equal"
    ].iloc[0]

    tests = {
        "Expected training records":
            len(X) == 5540,

        "Expected input features":
            X.shape[1] == 28,

        "Target positive":
            (y > 0).all(),

        "Target excluded from features":
            "selling_price" not in X.columns,

        "Previous source integrity":
            previous_integrity["Passed"].all(),

        "Current sources unchanged":
            verify_current_fingerprints(manifest),

        "Expected candidate count":
            len(candidates) == SEARCH_CANDIDATES,

        "Unique candidates":
            not candidates[
                list(PARAMETER_SPACE)
            ].duplicated().any(),

        "Original candidate included":
            candidates["Is_Original"].sum() == 1,

        "Expected outer folds":
            len(folds) == OUTER_FOLDS,

        "Expected inner audits":
            len(results["splits"])
            == OUTER_FOLDS * INNER_FOLDS,

        "Inner and outer isolation":
            results["splits"]["Passed"].all(),

        "Expected search records":
            len(search)
            == OUTER_FOLDS * SEARCH_CANDIDATES,

        "Complete candidates per outer fold":
            search.groupby("Outer_Fold").size()
            .eq(SEARCH_CANDIDATES).all(),

        "One selected candidate per fold":
            search.groupby("Outer_Fold")["Selected"]
            .sum().eq(1).all(),

        "Inner search no worse than original":
            (
                parameters["Selected_Inner_MAE_INR"]
                <= parameters["Original_Inner_MAE_INR"]
                + 1e-8
            ).all(),

        "Complete OOF predictions":
            len(predictions) == len(X),

        "Unique OOF positions":
            predictions["Training_Row_Index"]
            .is_unique,

        "OOF row alignment":
            np.array_equal(
                predictions["Training_Row_Index"],
                np.arange(len(X)),
            ),

        "Actual prices match":
            np.allclose(
                predictions["Actual_Price_INR"],
                y.to_numpy(),
            ),

        "Original fold assignments retained":
            np.array_equal(
                predictions["Fold"],
                fold_assignments,
            ),

        "Finite predictions":
            np.isfinite(
                predictions["Predicted_Price_INR"]
            ).all(),

        "Positive predictions":
            (
                predictions["Predicted_Price_INR"]
                > 0
            ).all(),

        "Residual reconstruction":
            np.allclose(
                predictions["Residual_INR"],
                predictions["Actual_Price_INR"]
                - predictions["Predicted_Price_INR"],
            ),

        "Absolute error reconstruction":
            np.allclose(
                predictions["Absolute_Error_INR"],
                predictions["Residual_INR"].abs(),
            ),

        "Mean and pooled MAE agreement":
            np.isclose(
                tuned["Mean_MAE_INR"],
                tuned["OOF_MAE_INR"],
            ),

        "Original XGBoost benchmark reproduced":
            np.isclose(
                original["Mean_MAE_INR"],
                86179.38391739056,
                atol=0.1,
                rtol=0,
            ),

        "Five individual models compared":
            len(individual) == 5,

        "Complete paired row comparisons":
            len(paired_rows) == len(X) * 4,

        "Complete paired fold comparisons":
            len(paired_folds) == 20,

        "Complete price segment coverage":
            len(segments) == 25,

        "Price segment records preserved":
            segments.groupby("Model_ID")["Records"]
            .sum().eq(len(X)).all(),

        "Candidate summary complete":
            len(candidate_summary)
            == SEARCH_CANDIDATES,

        "Candidate selection frequency":
            candidate_summary["Times_Selected"]
            .sum() == OUTER_FOLDS,

        "Finite feature importance":
            np.isfinite(
                results["importance"]["Importance"]
            ).all(),

        "Nonnegative feature importance":
            (
                results["importance"]["Importance"]
                >= 0
            ).all(),

        "Grouped importance normalization":
            np.isclose(
                grouped_importance[
                    "Importance_Percentage"
                ].sum(),
                100,
            ),

        "Expected fitted tree counts":
            np.array_equal(
                folds["Fitted_Stages"],
                folds["n_estimators"],
            ),

        "Learning curves diagnostic only":
            results["learning"]["Diagnostic_Only"]
            .all()
            and not results["learning"][
                "Used_For_Model_Selection"
            ].any(),

        "Eleven exploratory ensembles":
            len(ensembles) == 11,

        "Complete ensemble predictions":
            len(ensemble_predictions)
            == len(X) * 11,

        "Ensemble weights sum to one":
            np.allclose(
                ensemble_weights.groupby(
                    "Ensemble_ID"
                )["Weight"].sum(),
                1,
            ),

        "Finite residual correlations":
            np.isfinite(
                residual_correlation.to_numpy()
            ).all(),

        "Previous three-model blend reproduced":
            np.isclose(
                previous_blend["Mean_MAE_INR"],
                71748.56116235461,
                atol=0.1,
                rtol=0,
            ),
    }

    validation = pd.DataFrame([
        {
            "Test": name,
            "Passed": bool(passed),
        }
        for name, passed in tests.items()
    ])

    save_csv(
        validation,
        "optimization_validation.csv",
    )

    if not validation["Passed"].all():

        failed = validation.loc[
            ~validation["Passed"]
        ]

        raise AssertionError(
            f"Validation failures:\n{failed}"
        )

    return validation


# ============================================================
# 18. RESEARCH REPORT
# ============================================================

def generate_research_report(
    summary,
    individual,
    candidates,
    parameters,
    ensembles,
    validation,
):

    lines = [
        "# XGBoost Hyperparameter Optimization",
        "",
        "## Phase 7.1D",
        "",
        "## Methodology",
        "",
        "- Feature configuration: F5",
        "- Target transformation: natural logarithm",
        "- Dense encoded feature representation",
        "- Five outer and three inner folds",
        "- 25 fixed search candidates",
        "- 380 total model fits",
        "- Primary metric: MAE in INR",
        "- No early stopping using outer validation",
        "",
        "## Experiment Summary",
        "",
    ]

    for _, row in summary.iterrows():

        lines.append(
            f"- {row['Metric']}: {row['Value']}"
        )

    lines.extend([
        "",
        "## Individual Model Ranking",
        "",
    ])

    for _, row in individual.iterrows():

        lines.append(
            f"- {row['Model_ID']}: "
            f"MAE INR {row['Mean_MAE_INR']:,.2f}"
        )

    lines.extend([
        "",
        "## Best Aggregated Candidate",
        "",
        "```json",
        json.dumps(
            candidates.iloc[0].to_dict(),
            indent=4,
            default=str,
        ),
        "```",
        "",
        "## Selected Parameters by Fold",
        "",
    ])

    for _, row in parameters.iterrows():

        lines.append(
            f"- Fold {int(row['Outer_Fold'])}: "
            f"candidate "
            f"{int(row['Selected_Candidate_ID'])}, "
            f"outer MAE INR "
            f"{row['Outer_MAE_INR']:,.2f}"
        )

    lines.extend([
        "",
        "## Exploratory Ensemble Results",
        "",
    ])

    for _, row in ensembles.iterrows():

        lines.append(
            f"- {row['Model_ID']}: "
            f"MAE INR {row['Mean_MAE_INR']:,.2f}"
        )

    lines.extend([
        "",
        "## Validation",
        "",
        f"- Passed: "
        f"{validation['Passed'].sum()}"
        f"/{len(validation)}",
        "",
        "## Research Limitations",
        "",
        "- Candidate sampling is not exhaustive.",
        "- Earlier experiments informed model selection.",
        "- Outer folds have been reused across experiments.",
        "- Nested tuning does not remove all research-level "
        "model-selection optimism.",
        "- Boosting curves are diagnostic only.",
        "- Marginal hyperparameter effects are confounded.",
        "- Gain importance is not causal.",
        "- Equal-weight ensembles are exploratory.",
        "- Premium vehicles remain underrepresented.",
        "- Reserved test evaluation has not been performed.",
        "- Final production model has not been selected.",
    ])

    path = (
        REPORT_DIR
        / "XGBOOST_OPTIMIZATION_REPORT.md"
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 19. MAIN EXPERIMENT
# ============================================================

def main():

    start = time.perf_counter()

    print_section(
        "PHASE 7.1D: XGBOOST OPTIMIZATION"
    )

    print_section("SOURCE INTEGRITY VERIFICATION")

    previous_integrity = (
        verify_previous_manifest()
    )

    reference_paths = get_reference_paths()

    manifest = capture_fingerprints(
        reference_paths
    )

    save_csv(
        manifest,
        "optimization_source_manifest.csv",
    )

    print(
        f"Previous fingerprints verified: "
        f"{len(previous_integrity)}"
    )

    print(
        f"Current fingerprints captured: "
        f"{len(manifest)}"
    )

    print_section("LOADING TRAINING DATA")

    dataset = load_training_data()

    X, y = prepare_xy(
        dataset,
        configuration=FEATURE_CONFIGURATION,
    )

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    outer_splits = get_verified_cv_splits(X, y)

    fold_assignments = np.zeros(
        len(X),
        dtype=int,
    )

    for fold, (_, validation_index) in enumerate(
        outer_splits,
        start=1,
    ):

        fold_assignments[validation_index] = fold

    references = load_reference_predictions(
        reference_paths,
        y.to_numpy(),
        fold_assignments,
    )

    print(f"Training records: {len(X)}")
    print(f"Input features: {X.shape[1]}")

    print_section("GENERATING SEARCH CANDIDATES")

    candidates, search_grid = (
        generate_candidates()
    )

    search_space_size = int(
        np.prod([
            len(values)
            for values in PARAMETER_SPACE.values()
        ])
    )

    print(
        f"Full search space: "
        f"{search_space_size:,}"
    )

    print(
        f"Selected candidates: {len(candidates)}"
    )

    print(
        f"Total expected fits: "
        f"{OUTER_FOLDS * (SEARCH_CANDIDATES * INNER_FOLDS + 1)}"
    )

    print_section("NESTED MODEL OPTIMIZATION")

    results = run_nested_optimization(
        X,
        y,
        outer_splits,
        candidates,
        search_grid,
    )

    output_files = {
        "folds": "optimized_fold_results.csv",
        "predictions": "optimized_oof_predictions.csv",
        "search": "hyperparameter_search_results.csv",
        "parameters": "best_parameters_by_fold.csv",
        "splits": "nested_split_validation.csv",
        "warnings": "training_warnings.csv",
        "importance": "fold_feature_importance.csv",
        "learning": "boosting_learning_curves.csv",
    }

    for key, filename in output_files.items():

        save_csv(results[key], filename)

    print_section("PERFORMANCE COMPARISON")

    all_predictions = {
        **references,
        MODEL_ID: results["predictions"],
    }

    individual = pd.DataFrame([
        summarize_predictions(
            model_id,
            dataframe,
        )

        for model_id, dataframe
        in all_predictions.items()
    ]).sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    individual.insert(
        0,
        "Rank",
        np.arange(1, len(individual) + 1),
    )

    save_csv(
        individual,
        "individual_model_comparison.csv",
    )

    benchmark_metrics = (
        compare_benchmark_metrics(individual)
    )

    save_csv(
        benchmark_metrics,
        "benchmark_metric_comparison.csv",
    )

    paired_rows, paired_folds = (
        compare_paired_predictions(
            results["predictions"],
            references,
        )
    )

    save_csv(
        paired_rows,
        "paired_prediction_comparison.csv",
    )

    save_csv(
        paired_folds,
        "paired_fold_comparison.csv",
    )

    segments = analyze_price_segments(
        all_predictions
    )

    save_csv(
        segments,
        "price_segment_comparison.csv",
    )

    print_section("HYPERPARAMETER ANALYSIS")

    candidate_summary, effects = (
        analyze_candidates(
            results["search"]
        )
    )

    save_csv(
        candidate_summary,
        "candidate_performance_summary.csv",
    )

    save_csv(
        effects,
        "hyperparameter_effects.csv",
    )

    importance, grouped_importance = (
        summarize_feature_importance(
            results["importance"]
        )
    )

    save_csv(
        importance,
        "optimized_feature_importance.csv",
    )

    save_csv(
        grouped_importance,
        "grouped_feature_importance.csv",
    )

    learning_diagnostics = (
        summarize_learning_curves(
            results["learning"]
        )
    )

    save_csv(
        learning_diagnostics,
        "learning_curve_diagnostics.csv",
    )

    print_section("EXPLORATORY ENSEMBLE ANALYSIS")

    (
        ensembles,
        ensemble_predictions,
        ensemble_weights,
        residual_correlation,
    ) = analyze_ensembles(all_predictions)

    save_csv(
        ensembles,
        "exploratory_ensemble_analysis.csv",
    )

    save_csv(
        ensemble_predictions,
        "exploratory_ensemble_predictions.csv",
    )

    save_csv(
        ensemble_weights,
        "exploratory_ensemble_weights.csv",
    )

    residual_correlation.to_csv(
        REPORT_DIR / "residual_correlation.csv"
    )

    print_section("EXPERIMENT VALIDATION")

    validation = validate_experiment(
        X,
        y,
        candidates,
        results,
        previous_integrity,
        manifest,
        individual,
        segments,
        paired_rows,
        paired_folds,
        candidate_summary,
        grouped_importance,
        ensembles,
        ensemble_predictions,
        ensemble_weights,
        residual_correlation,
        fold_assignments,
    )

    print(
        f"Validation tests passed: "
        f"{validation['Passed'].sum()}"
        f"/{len(validation)}"
    )

    print_section("GENERATING RESEARCH FIGURES")

    create_figures(
        individual,
        candidate_summary,
        effects,
        results,
        grouped_importance,
        segments,
        ensembles,
        residual_correlation,
        paired_folds,
    )

    original = individual.loc[
        individual["Model_ID"]
        == REFERENCE_MODEL
    ].iloc[0]

    tuned = individual.loc[
        individual["Model_ID"]
        == MODEL_ID
    ].iloc[0]

    ridge = individual.loc[
        individual["Model_ID"]
        == "Ridge_F6_log_tuned"
    ].iloc[0]

    rf = individual.loc[
        individual["Model_ID"]
        == "Random_Forest_F6_log_tuned"
    ].iloc[0]

    gb = individual.loc[
        individual["Model_ID"]
        == "Gradient_Boosting_F5_log_tuned"
    ].iloc[0]

    original_comparison = benchmark_metrics.loc[
        benchmark_metrics["Reference_Model"]
        == REFERENCE_MODEL
    ]

    original_paired = paired_rows.loc[
        paired_rows["Reference_Model"]
        == REFERENCE_MODEL
    ]

    original_paired_folds = paired_folds.loc[
        paired_folds["Reference_Model"]
        == REFERENCE_MODEL
    ]

    best_ensemble = ensembles.iloc[0]

    summary_data = {
        "Experiment": EXPERIMENT_ID,
        "Model": MODEL_ID,
        "Training Records": len(X),
        "Input Features": X.shape[1],
        "Feature Configuration":
            FEATURE_CONFIGURATION,
        "Target Mode": TARGET_MODE,
        "Search Space Size": search_space_size,
        "Search Candidates": len(candidates),
        "Outer Folds": OUTER_FOLDS,
        "Inner Folds": INNER_FOLDS,
        "Inner Model Fits":
            OUTER_FOLDS
            * INNER_FOLDS
            * SEARCH_CANDIDATES,
        "Outer Refits": OUTER_FOLDS,
        "Total Model Fits":
            OUTER_FOLDS
            * (INNER_FOLDS * SEARCH_CANDIDATES + 1),
        "Search Result Records":
            len(results["search"]),
        "OOF Predictions":
            len(results["predictions"]),
        "Previous Source Fingerprints":
            len(previous_integrity),
        "Current Source Fingerprints":
            len(manifest),
        "Best Aggregated Candidate":
            int(
                candidate_summary.iloc[0][
                    "Candidate_ID"
                ]
            ),
        "Best Aggregated Inner MAE INR":
            candidate_summary.iloc[0][
                "Mean_Inner_MAE_INR"
            ],
        "Original XGBoost MAE INR":
            original["Mean_MAE_INR"],
        "Optimized XGBoost MAE INR":
            tuned["Mean_MAE_INR"],
        "Optimized XGBoost RMSE INR":
            tuned["Mean_RMSE_INR"],
        "Optimized XGBoost Mean R2":
            tuned["Mean_R2"],
        "Optimized XGBoost MAPE Percentage":
            tuned["OOF_MAPE_Percentage"],
        "Optimized Premium MAE INR":
            tuned["Premium_MAE_INR"],
        "Optimized Mean Error INR":
            tuned["Mean_Error_INR"],
        "Within 20 Percent":
            tuned["Within_20_Percent"],
        "Severe Error Percentage":
            tuned["Severe_Error_Percentage"],
        "Negative Predictions":
            tuned["Negative_Predictions"],
        "Training MAE INR":
            results["folds"][
                "Training_MAE_INR"
            ].mean(),
        "Generalization Gap INR":
            results["folds"][
                "MAE_Generalization_Gap_INR"
            ].mean(),
        "MAE Improvement Percentage":
            improvement_percentage(
                original["Mean_MAE_INR"],
                tuned["Mean_MAE_INR"],
            ),
        "Beats Original XGBoost":
            tuned["Mean_MAE_INR"]
            < original["Mean_MAE_INR"],
        "Beats Optimized Ridge":
            tuned["Mean_MAE_INR"]
            < ridge["Mean_MAE_INR"],
        "Beats Optimized Random Forest":
            tuned["Mean_MAE_INR"]
            < rf["Mean_MAE_INR"],
        "Beats Optimized Gradient Boosting":
            tuned["Mean_MAE_INR"]
            < gb["Mean_MAE_INR"],
        "Outer Folds Improved":
            int(
                original_paired_folds[
                    "Improved"
                ].sum()
            ),
        "Vehicles Improved Percentage":
            original_paired["Improved"].mean() * 100,
        "Benchmark Metrics Improved":
            int(
                (
                    original_comparison["Status"]
                    == "Improved"
                ).sum()
            ),
        "Benchmark Metrics Equal":
            int(
                (
                    original_comparison["Status"]
                    == "Equal"
                ).sum()
            ),
        "Benchmark Metrics Worse":
            int(
                (
                    original_comparison["Status"]
                    == "Worse"
                ).sum()
            ),
        "Learning Curve Records":
            len(results["learning"]),
        "Feature Importance Records":
            len(results["importance"]),
        "Exploratory Ensembles":
            len(ensembles),
        "Best Exploratory Ensemble":
            best_ensemble["Model_ID"],
        "Best Exploratory Ensemble MAE INR":
            best_ensemble["Mean_MAE_INR"],
        "Validation Tests Passed":
            int(validation["Passed"].sum()),
        "Training Warnings":
            len(results["warnings"]),
        "Research Figures Generated":
            len(list(FIGURE_DIR.glob("*.png"))),
        "Dataset Modified": False,
        "Previous Reports Modified": False,
        "Reserved Test Dataset Accessed": False,
        "Final Model Selected": False,
        "Final Ensemble Selected": False,
        "Production Model Saved": False,
        "Total Runtime Seconds":
            time.perf_counter() - start,
    }

    summary = pd.DataFrame(
        list(summary_data.items()),
        columns=["Metric", "Value"],
    )

    save_csv(
        summary,
        "optimization_experiment_summary.csv",
    )

    settings = {
        "experiment": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "feature_configuration":
            FEATURE_CONFIGURATION,
        "target_mode": TARGET_MODE,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "random_state": RANDOM_STATE,
        "search_candidates": SEARCH_CANDIDATES,
        "parameter_space": PARAMETER_SPACE,
        "original_parameters": ORIGINAL_PARAMETERS,
        "dense_features": True,
        "early_stopping": False,
        "primary_metric": "MAE_INR",
        "final_model_selected": False,
        "reserved_test_accessed": False,
    }

    (
        REPORT_DIR / "optimization_settings.json"
    ).write_text(
        json.dumps(
            settings,
            indent=4,
        ),
        encoding="utf-8",
    )

    generate_research_report(
        summary,
        individual,
        candidate_summary,
        results["parameters"],
        ensembles,
        validation,
    )

    print_section("FINAL EXPERIMENT SUMMARY")

    print(summary.to_string(index=False))

    print_section("INDIVIDUAL MODEL RANKING")

    print(
        individual[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2",
        ]].to_string(index=False)
    )

    print_section("EXPLORATORY ENSEMBLE RANKING")

    print(
        ensembles[[
            "Model_ID",
            "Mean_MAE_INR",
            "OOF_RMSE_INR",
            "OOF_R2",
        ]].to_string(index=False)
    )

    print_section("PHASE 7.1D COMPLETED")

    print(f"Reports saved to: {REPORT_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")

    print(
        "Reserved test dataset remains untouched."
    )


if __name__ == "__main__":

    main()
