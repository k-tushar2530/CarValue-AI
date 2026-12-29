
"""
INTELLIGENT USED CAR PRICE PREDICTION
Phase 7.1E: LightGBM Hyperparameter Optimization
Experiment: E05-LightGBM

Nested cross-validation:
    5 outer folds
    3 inner folds
    25 fixed candidates
    380 total model fits

The reserved test dataset must not be accessed.
"""

import hashlib
import json
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from lightgbm import LGBMRegressor

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    ParameterSampler
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
    build_preprocessor
)

from experiment_config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    CV_FOLDS
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENT_ID = "E05-LightGBM"

MODEL_ID = "LightGBM_F6_log_tuned"

REFERENCE_MODEL = "LightGBM_F6_log"

FEATURE_CONFIGURATION = "F6"

TARGET_MODE = "log"

INNER_FOLDS = 3

SEARCH_ITERATIONS = 25

N_JOBS = 1

DPI = 300

PREMIUM_THRESHOLD = 2_000_000

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "lightgbm"
)

FIGURE_DIR = REPORT_DIR / "figures"

CONSOLIDATED_DIR = (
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

sns.set_theme(style="whitegrid")


# ============================================================
# 2. HYPERPARAMETER SEARCH SPACE
# ============================================================

PARAMETER_SPACE = {
    "n_estimators": [400, 800, 1200, 1600],
    "learning_rate": [0.02, 0.05, 0.1],
    "max_depth": [3, 4, 5, 6],
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [5, 10, 20, 30],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.1, 1.0],
    "reg_lambda": [1.0, 5.0, 10.0]
}

BASELINE_PARAMETERS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "num_leaves": 8,
    "min_child_samples": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0
}

PARAMETER_PREFIX = "model__regressor__"

SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}


# ============================================================
# 3. GENERAL UTILITIES
# ============================================================

def save_csv(dataframe, filename):

    path = REPORT_DIR / filename

    dataframe.to_csv(path, index=False)

    return path


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()


def parameter_signature(parameters):

    return tuple(sorted(parameters.items()))


def clean_parameters(parameters):

    return {
        key.replace(PARAMETER_PREFIX, ""): value
        for key, value in parameters.items()
    }


# ============================================================
# 4. SOURCE INTEGRITY
# ============================================================

def verify_previous_manifest():

    manifest_path = (
        CONSOLIDATED_DIR
        / "ensemble_source_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    records = []

    for _, row in manifest.iterrows():

        path = PROJECT_ROOT / row["Relative_Path"]

        assert path.exists(), f"Missing source: {path}"

        current_hash = sha256_file(path)

        expected_hash = str(row["SHA256"])

        records.append({
            "Relative_Path": row["Relative_Path"],
            "Expected_SHA256": expected_hash,
            "Current_SHA256": current_hash,
            "Passed": current_hash == expected_hash
        })

    result = pd.DataFrame(records)

    assert result["Passed"].all(), (
        "Previous source integrity verification failed."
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

        PROJECT_ROOT
        / "src"
        / "preprocessing_pipeline.py",

        PROJECT_ROOT
        / "src"
        / "experiment_config.py",

        PROJECT_ROOT
        / "src"
        / "baseline_training.py",

        Path(__file__).resolve()
    ]

    # Standard optimization report structure.

    for folder in [
        "ridge",
        "random_forest",
        "gradient_boosting"
    ]:

        paths.extend([
            OPTIMIZATION_DIR
            / folder
            / "optimized_model_summary.csv",

            OPTIMIZATION_DIR
            / folder
            / "optimized_oof_predictions.csv"
        ])

    # XGBoost uses a different summary report structure.

    xgb_dir = OPTIMIZATION_DIR / "xgboost"

    paths.extend([
        xgb_dir / "individual_model_comparison.csv",

        xgb_dir / "optimized_oof_predictions.csv",

        xgb_dir / "optimization_experiment_summary.csv",

        xgb_dir / "optimization_validation.csv"
    ])

    records = []

    for path in paths:

        assert path.exists(), f"Missing source: {path}"

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "File_Size_Bytes": path.stat().st_size,
            "SHA256": sha256_file(path)
        })

    return pd.DataFrame(records)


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

        PROJECT_ROOT
        / "src"
        / "preprocessing_pipeline.py",

        PROJECT_ROOT
        / "src"
        / "experiment_config.py",

        PROJECT_ROOT
        / "src"
        / "baseline_training.py",

        Path(__file__).resolve()
    ]

    for folder in [
        "ridge",
        "random_forest",
        "gradient_boosting",
        "xgboost"
    ]:

        paths.extend([
            OPTIMIZATION_DIR
            / folder
            / "optimized_model_summary.csv",

            OPTIMIZATION_DIR
            / folder
            / "optimized_oof_predictions.csv"
        ])

    records = []

    for path in paths:

        assert path.exists(), f"Missing source: {path}"

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "File_Size_Bytes": path.stat().st_size,
            "SHA256": sha256_file(path)
        })

    return pd.DataFrame(records)


# ============================================================
# 5. DENSE FEATURE TRANSFORMATION
# ============================================================

class DenseFeatureTransformer(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        if hasattr(X, "toarray"):

            X = X.toarray()

        X = np.asarray(X, dtype=np.float64)

        assert np.isfinite(X).all()

        return X

    def get_feature_names_out(
        self,
        input_features=None
    ):

        if input_features is None:

            return np.asarray([
                f"x{i}"
                for i in range(self.n_features_in_)
            ])

        return np.asarray(input_features)


# ============================================================
# 6. FIXED SEARCH CANDIDATES
# ============================================================

def generate_search_candidates():

    sampled = ParameterSampler(
        PARAMETER_SPACE,
        n_iter=1000,
        random_state=RANDOM_STATE
    )

    candidates = [BASELINE_PARAMETERS.copy()]

    seen = {
        parameter_signature(BASELINE_PARAMETERS)
    }

    for parameters in sampled:

        if (
            parameters["num_leaves"]
            > 2 ** parameters["max_depth"]
        ):
            continue

        signature = parameter_signature(parameters)

        if signature in seen:

            continue

        candidates.append(dict(parameters))

        seen.add(signature)

        if len(candidates) == SEARCH_ITERATIONS:

            break

    assert len(candidates) == SEARCH_ITERATIONS

    candidate_table = pd.DataFrame([
        {
            "Candidate_ID": index + 1,
            **parameters,
            "Is_Original_Benchmark": index == 0
        }
        for index, parameters in enumerate(candidates)
    ])

    parameter_grid = [
        {
            PARAMETER_PREFIX + key: [value]
            for key, value in parameters.items()
        }
        for parameters in candidates
    ]

    candidate_lookup = {
        parameter_signature(parameters): index + 1
        for index, parameters in enumerate(candidates)
    }

    return (
        candidates,
        candidate_table,
        parameter_grid,
        candidate_lookup
    )


# ============================================================
# 7. BUILD LIGHTGBM PIPELINE
# ============================================================

def build_pipeline():

    preprocessor = build_preprocessor(
        configuration=FEATURE_CONFIGURATION,
        scale=False
    )

    estimator = LGBMRegressor(
        **BASELINE_PARAMETERS,
        objective="regression",
        boosting_type="gbdt",
        subsample_freq=1,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        deterministic=True,
        force_col_wise=True,
        zero_as_missing=False,
        verbosity=-1,
        importance_type="gain"
    )

    transformed_model = TransformedTargetRegressor(
        regressor=estimator,
        func=np.log,
        inverse_func=np.exp,
        check_inverse=True
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("dense", DenseFeatureTransformer()),
        ("model", transformed_model)
    ])

    assert (
        PARAMETER_PREFIX + "num_leaves"
        in pipeline.get_params()
    )

    return pipeline


# ============================================================
# 8. LOAD PREVIOUS BENCHMARKS
# ============================================================


def load_benchmarks():

    ranking = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_model_ranking.csv"
    )

    complete_oof = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_oof_predictions.csv"
    )

    original_summary = ranking.loc[
        ranking["Model_ID"] == REFERENCE_MODEL
    ].copy()

    assert len(original_summary) == 1

    original_predictions = complete_oof.loc[
        complete_oof["Model_ID"] == REFERENCE_MODEL
    ].copy()

    summaries = [original_summary]

    prediction_frames = {
        REFERENCE_MODEL: original_predictions
    }

    # --------------------------------------------------------
    # 1. Load standard optimization reports
    # --------------------------------------------------------

    for folder in [
        "ridge",
        "random_forest",
        "gradient_boosting"
    ]:

        directory = OPTIMIZATION_DIR / folder

        summary = pd.read_csv(
            directory / "optimized_model_summary.csv"
        )

        predictions = pd.read_csv(
            directory / "optimized_oof_predictions.csv"
        )

        assert len(summary) == 1

        model_id = summary.iloc[0]["Model_ID"]

        summaries.append(summary)

        prediction_frames[model_id] = predictions

    # --------------------------------------------------------
    # 2. Load XGBoost reports using their actual filenames
    # --------------------------------------------------------

    print("\nLoading optimized XGBoost benchmark...")

    xgb_dir = OPTIMIZATION_DIR / "xgboost"

    xgb_model_id = "XGBoost_F5_log_tuned"

    xgb_comparison = pd.read_csv(
        xgb_dir / "individual_model_comparison.csv"
    )

    assert "Model_ID" in xgb_comparison.columns, (
        "XGBoost comparison report is missing Model_ID."
    )

    xgb_summary = xgb_comparison.loc[
        xgb_comparison["Model_ID"] == xgb_model_id
    ].copy()

    assert len(xgb_summary) == 1, (
        "Expected exactly one optimized XGBoost row."
    )

    xgb_predictions = pd.read_csv(
        xgb_dir / "optimized_oof_predictions.csv"
    )

    required_columns = [
        "Training_Row_Index",
        "Fold",
        "Actual_Price_INR",
        "Predicted_Price_INR"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in xgb_predictions.columns
    ]

    assert not missing_columns, (
        f"Missing XGBoost prediction columns: "
        f"{missing_columns}"
    )

    assert len(xgb_predictions) == 5540

    assert xgb_predictions[
        "Training_Row_Index"
    ].is_unique

    # --------------------------------------------------------
    # 3. Verify XGBoost experiment validation
    # --------------------------------------------------------

    xgb_validation = pd.read_csv(
        xgb_dir / "optimization_validation.csv"
    )

    assert "Passed" in xgb_validation.columns

    validation_status = (
        xgb_validation["Passed"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    assert validation_status.eq("true").all(), (
        "Previous XGBoost validation contains failures."
    )

    # --------------------------------------------------------
    # 4. Reconstruct metrics from saved OOF predictions
    # --------------------------------------------------------

    actual = xgb_predictions[
        "Actual_Price_INR"
    ].to_numpy(dtype=float)

    predicted = xgb_predictions[
        "Predicted_Price_INR"
    ].to_numpy(dtype=float)

    assert np.isfinite(actual).all()

    assert np.isfinite(predicted).all()

    assert (actual > 0).all()

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    percentage_errors = (
        absolute_errors / actual * 100
    )

    premium = actual >= PREMIUM_THRESHOLD

    assert premium.any()

    fold_metrics = []

    for fold, group in xgb_predictions.groupby("Fold"):

        metrics = calculate_metrics(
            group["Actual_Price_INR"],
            group["Predicted_Price_INR"]
        )

        fold_metrics.append({
            "Fold": fold,
            **metrics
        })

    fold_metrics = pd.DataFrame(fold_metrics)

    assert len(fold_metrics) == CV_FOLDS

    reconstructed_metrics = {
        "CV_Folds": len(fold_metrics),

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

        "OOF_MAE_INR": absolute_errors.mean(),

        "OOF_RMSE_INR": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "OOF_R2": r2_score(actual, predicted),

        "OOF_MAPE_Percentage": (
            percentage_errors.mean()
        ),

        "Median_AE_INR": np.median(
            absolute_errors
        ),

        "Mean_Error_INR": errors.mean(),

        "Absolute_Mean_Bias_INR": abs(
            errors.mean()
        ),

        "Within_10_Percent": (
            (percentage_errors <= 10).mean() * 100
        ),

        "Within_20_Percent": (
            (percentage_errors <= 20).mean() * 100
        ),

        "Within_30_Percent": (
            (percentage_errors <= 30).mean() * 100
        ),

        "Severe_Error_Percentage": (
            (percentage_errors > 50).mean() * 100
        ),

        "Premium_Records": int(premium.sum()),

        "Premium_MAE_INR": (
            absolute_errors[premium].mean()
        ),

        "Premium_Mean_Error_INR": (
            errors[premium].mean()
        ),

        "Negative_Predictions": int(
            (predicted < 0).sum()
        ),

        "Zero_Predictions": int(
            (predicted == 0).sum()
        )
    }

    # Verify the principal metrics against the existing
    # XGBoost comparison report before normalization.

    for metric in [
        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Mean_R2"
    ]:

        assert metric in xgb_summary.columns, (
            f"Missing reported XGBoost metric: {metric}"
        )

        reported_value = float(
            xgb_summary.iloc[0][metric]
        )

        reconstructed_value = float(
            reconstructed_metrics[metric]
        )

        assert np.isclose(
            reported_value,
            reconstructed_value,
            rtol=1e-8,
            atol=1e-6
        ), (
            f"XGBoost metric mismatch: {metric}. "
            f"Reported={reported_value}, "
            f"Reconstructed={reconstructed_value}"
        )

    # Create a standardized summary in memory only.

    for metric, value in reconstructed_metrics.items():

        xgb_summary[metric] = value

    xgb_summary["Model_ID"] = xgb_model_id

    xgb_summary["Algorithm"] = "XGBoost"

    xgb_summary["Feature_Configuration"] = "F5"

    xgb_summary["Target_Mode"] = "log"

    xgb_predictions["Model_ID"] = xgb_model_id

    summaries.append(xgb_summary)

    prediction_frames[xgb_model_id] = xgb_predictions

    print(
        "XGBoost validation checks passed:",
        len(xgb_validation)
    )

    print(
        "Verified XGBoost MAE: "
        f"INR {reconstructed_metrics['Mean_MAE_INR']:,.2f}"
    )

    print(
        "Verified XGBoost RMSE: "
        f"INR {reconstructed_metrics['Mean_RMSE_INR']:,.2f}"
    )

    print(
        "Verified XGBoost R2: "
        f"{reconstructed_metrics['Mean_R2']:.6f}"
    )

    # --------------------------------------------------------
    # 5. Verify all benchmark prediction alignments
    # --------------------------------------------------------

    reference_actual = None

    reference_folds = None

    for model_id, frame in prediction_frames.items():

        frame = frame.sort_values(
            "Training_Row_Index"
        ).reset_index(drop=True)

        assert len(frame) == 5540

        assert frame["Training_Row_Index"].is_unique

        assert np.array_equal(
            frame["Training_Row_Index"].to_numpy(),
            np.arange(5540)
        )

        current_actual = frame[
            "Actual_Price_INR"
        ].to_numpy(dtype=float)

        current_folds = frame["Fold"].to_numpy()

        if reference_actual is None:

            reference_actual = current_actual

            reference_folds = current_folds

        else:

            assert np.array_equal(
                reference_actual,
                current_actual
            ), f"Actual price mismatch: {model_id}"

            assert np.array_equal(
                reference_folds,
                current_folds
            ), f"Fold assignment mismatch: {model_id}"

        prediction_frames[model_id] = frame

    benchmark_summary = pd.concat(
        summaries,
        ignore_index=True
    )

    assert len(benchmark_summary) == 5

    assert benchmark_summary["Model_ID"].is_unique

    print("\nAll five previous benchmarks loaded.")

    return benchmark_summary, prediction_frames


    ranking = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_model_ranking.csv"
    )

    complete_oof = pd.read_csv(
        CONSOLIDATED_DIR
        / "complete_oof_predictions.csv"
    )

    original_summary = ranking.loc[
        ranking["Model_ID"] == REFERENCE_MODEL
    ].copy()

    assert len(original_summary) == 1

    original_predictions = complete_oof.loc[
        complete_oof["Model_ID"] == REFERENCE_MODEL
    ].copy()

    summaries = [original_summary]

    prediction_frames = {
        REFERENCE_MODEL: original_predictions
    }

    for folder in [
        "ridge",
        "random_forest",
        "gradient_boosting",
        "xgboost"
    ]:

        directory = OPTIMIZATION_DIR / folder

        summary = pd.read_csv(
            directory
            / "optimized_model_summary.csv"
        )

        predictions = pd.read_csv(
            directory
            / "optimized_oof_predictions.csv"
        )

        assert len(summary) == 1

        model_id = summary.iloc[0]["Model_ID"]

        summaries.append(summary)

        prediction_frames[model_id] = predictions

    for model_id, frame in prediction_frames.items():

        frame = frame.sort_values(
            "Training_Row_Index"
        ).reset_index(drop=True)

        assert len(frame) == 5540

        assert frame["Training_Row_Index"].is_unique

        assert np.array_equal(
            frame["Training_Row_Index"].to_numpy(),
            np.arange(5540)
        )

        prediction_frames[model_id] = frame

    benchmark_summary = pd.concat(
        summaries,
        ignore_index=True
    )

    return benchmark_summary, prediction_frames


# ============================================================
# 9. NESTED CROSS-VALIDATION
# ============================================================

def run_nested_optimization(
    X,
    y,
    outer_splits,
    parameter_grid,
    candidate_lookup
):

    fold_records = []

    prediction_records = []

    search_records = []

    best_parameter_records = []

    split_records = []

    importance_records = []

    learning_records = []

    warning_records = []

    for fold, (train_idx, val_idx) in enumerate(
        outer_splits,
        start=1
    ):

        fold_start = time.perf_counter()

        print("\n" + "=" * 75)

        print(f"OUTER FOLD {fold}/{CV_FOLDS}")

        print("=" * 75)

        X_train = X.iloc[train_idx]

        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]

        y_val = y.iloc[val_idx]

        assert not set(train_idx).intersection(val_idx)

        inner_cv = KFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + fold
        )

        inner_splits = list(
            inner_cv.split(X_train, y_train)
        )

        for inner_fold, (
            inner_train,
            inner_val
        ) in enumerate(inner_splits, start=1):

            global_inner_train = train_idx[inner_train]

            global_inner_val = train_idx[inner_val]

            overlap = len(
                set(global_inner_train)
                .intersection(global_inner_val)
            )

            outer_overlap = len(
                set(global_inner_train)
                .union(global_inner_val)
                .intersection(val_idx)
            )

            split_records.append({
                "Outer_Fold": fold,
                "Inner_Fold": inner_fold,
                "Inner_Training_Records": len(inner_train),
                "Inner_Validation_Records": len(inner_val),
                "Inner_Overlap": overlap,
                "Outer_Validation_Overlap": outer_overlap,
                "Passed": (
                    overlap == 0
                    and outer_overlap == 0
                )
            })

        search = GridSearchCV(
            estimator=build_pipeline(),
            param_grid=parameter_grid,
            scoring=SCORING,
            refit="MAE",
            cv=inner_splits,
            n_jobs=N_JOBS,
            return_train_score=True,
            error_score="raise",
            verbose=1
        )

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            # LightGBM may emit this harmless sklearn
            # feature-name warning for dense arrays.
            warnings.filterwarnings(
                "ignore",
                message=(
                    "X does not have valid feature names, "
                    "but LGBMRegressor was fitted "
                    "with feature names"
                ),
                category=UserWarning
            )

            search.fit(X_train, y_train)

            best_pipeline = search.best_estimator_

            train_predictions = np.asarray(
                best_pipeline.predict(X_train),
                dtype=float
            )

            val_predictions = np.asarray(
                best_pipeline.predict(X_val),
                dtype=float
            )

        for warning in caught:

            warning_records.append({
                "Outer_Fold": fold,
                "Category": warning.category.__name__,
                "Message": str(warning.message)
            })

        best_parameters = clean_parameters(
            search.best_params_
        )

        selected_id = candidate_lookup[
            parameter_signature(best_parameters)
        ]

        fitted_preprocessor = (
            best_pipeline.named_steps["preprocessor"]
        )

        fitted_regressor = (
            best_pipeline
            .named_steps["model"]
            .regressor_
        )

        feature_names = (
            fitted_preprocessor.get_feature_names_out()
        )

        validation_metrics = calculate_metrics(
            y_val,
            val_predictions
        )

        training_metrics = calculate_metrics(
            y_train,
            train_predictions
        )

        generalization_gap = (
            validation_metrics["MAE_INR"]
            - training_metrics["MAE_INR"]
        )

        fold_records.append({
            "Experiment": EXPERIMENT_ID,
            "Model_ID": MODEL_ID,
            "Outer_Fold": fold,
            "Training_Records": len(train_idx),
            "Validation_Records": len(val_idx),
            "Encoded_Features": len(feature_names),
            "Selected_Candidate_ID": selected_id,
            **best_parameters,
            "Actual_Fitted_Trees": (
                fitted_regressor.booster_.num_trees()
            ),
            "Inner_Best_MAE_INR": -search.best_score_,
            **validation_metrics,
            "Training_MAE_INR": training_metrics["MAE_INR"],
            "Training_R2": training_metrics["R2"],
            "MAE_Generalization_Gap_INR": generalization_gap,
            "Runtime_Seconds": (
                time.perf_counter() - fold_start
            ),
            "Training_Warnings": len(caught)
        })

        cv_results = search.cv_results_

        for index, parameters in enumerate(
            cv_results["params"]
        ):

            parameters = clean_parameters(parameters)

            candidate_id = candidate_lookup[
                parameter_signature(parameters)
            ]

            record = {
                "Outer_Fold": fold,
                "Candidate_ID": candidate_id,
                **parameters,
                "Mean_Inner_MAE_INR": (
                    -cv_results["mean_test_MAE"][index]
                ),
                "SD_Inner_MAE_INR": (
                    cv_results["std_test_MAE"][index]
                ),
                "Mean_Inner_RMSE_INR": (
                    -cv_results["mean_test_RMSE"][index]
                ),
                "Mean_Inner_R2": (
                    cv_results["mean_test_R2"][index]
                ),
                "Mean_Inner_Training_MAE_INR": (
                    -cv_results["mean_train_MAE"][index]
                ),
                "Inner_Rank": (
                    cv_results["rank_test_MAE"][index]
                ),
                "Mean_Fit_Time_Seconds": (
                    cv_results["mean_fit_time"][index]
                ),
                "Selected": candidate_id == selected_id,
                "Is_Original_Benchmark": candidate_id == 1
            }

            for inner_fold in range(INNER_FOLDS):

                record[
                    f"Inner_Fold_{inner_fold + 1}_MAE"
                ] = -cv_results[
                    f"split{inner_fold}_test_MAE"
                ][index]

            search_records.append(record)

        baseline_index = next(
            index
            for index, parameters in enumerate(
                cv_results["params"]
            )
            if clean_parameters(parameters)
            == BASELINE_PARAMETERS
        )

        original_inner_mae = (
            -cv_results["mean_test_MAE"][baseline_index]
        )

        best_parameter_records.append({
            "Outer_Fold": fold,
            "Selected_Candidate_ID": selected_id,
            **best_parameters,
            "Original_Inner_MAE_INR": original_inner_mae,
            "Selected_Inner_MAE_INR": -search.best_score_,
            "Inner_MAE_Reduction_INR": (
                original_inner_mae + search.best_score_
            )
        })

        for position, actual, predicted in zip(
            val_idx,
            y_val.to_numpy(),
            val_predictions
        ):

            prediction_records.append({
                "Training_Row_Index": int(position),
                "Model_ID": MODEL_ID,
                "Fold": fold,
                "Actual_Price_INR": float(actual),
                "Predicted_Price_INR": float(predicted),
                "Residual_INR": float(actual - predicted),
                "Absolute_Error_INR": abs(
                    actual - predicted
                ),
                "Percentage_Error": (
                    abs(actual - predicted)
                    / actual * 100
                )
            })

        gain = fitted_regressor.booster_.feature_importance(
            importance_type="gain"
        )

        total_gain = gain.sum()

        normalized_gain = (
            gain / total_gain
            if total_gain > 0
            else np.zeros_like(gain, dtype=float)
        )

        for name, value, normalized in zip(
            feature_names,
            gain,
            normalized_gain
        ):

            importance_records.append({
                "Outer_Fold": fold,
                "Encoded_Feature": name,
                "Gain_Importance": float(value),
                "Normalized_Gain": float(normalized)
            })

        # Diagnostic only:
        # No outer-fold early stopping or model reselection.

        X_train_dense = (
            best_pipeline.named_steps["dense"].transform(
                fitted_preprocessor.transform(X_train)
            )
        )

        X_val_dense = (
            best_pipeline.named_steps["dense"].transform(
                fitted_preprocessor.transform(X_val)
            )
        )

        fitted_stages = (
            fitted_regressor.booster_.num_trees()
        )

        stages = sorted(set(
            [1, fitted_stages]
            + list(range(25, fitted_stages + 1, 25))
        ))

        for stage in stages:

            stage_train = np.exp(
                fitted_regressor.booster_.predict(
                    X_train_dense,
                    num_iteration=stage
                )
            )

            stage_val = np.exp(
                fitted_regressor.booster_.predict(
                    X_val_dense,
                    num_iteration=stage
                )
            )

            learning_records.append({
                "Outer_Fold": fold,
                "Boosting_Stage": stage,
                "Training_MAE_INR": mean_absolute_error(
                    y_train,
                    stage_train
                ),
                "Validation_MAE_INR": mean_absolute_error(
                    y_val,
                    stage_val
                ),
                "Diagnostic_Only": True,
                "Used_For_Model_Selection": False
            })

        print(f"Selected candidate: {selected_id}")

        print(
            f"Inner MAE: "
            f"INR {-search.best_score_:,.2f}"
        )

        print(
            f"Outer MAE: "
            f"INR {validation_metrics['MAE_INR']:,.2f}"
        )

        print(
            f"Outer R2: "
            f"{validation_metrics['R2']:.6f}"
        )

        print(
            f"Runtime: "
            f"{time.perf_counter() - fold_start:.2f}s"
        )

        # Progress snapshots are not resume checkpoints.

        save_csv(
            pd.DataFrame(fold_records),
            "progress_fold_results.csv"
        )

        save_csv(
            pd.DataFrame(search_records),
            "progress_search_results.csv"
        )

    return {
        "folds": pd.DataFrame(fold_records),
        "predictions": pd.DataFrame(
            prediction_records
        ).sort_values(
            "Training_Row_Index"
        ).reset_index(drop=True),
        "search": pd.DataFrame(search_records),
        "best_parameters": pd.DataFrame(
            best_parameter_records
        ),
        "splits": pd.DataFrame(split_records),
        "importance": pd.DataFrame(importance_records),
        "learning": pd.DataFrame(learning_records),
        "warnings": pd.DataFrame(
            warning_records,
            columns=[
                "Outer_Fold",
                "Category",
                "Message"
            ]
        )
    }


# ============================================================
# 10. MODEL PERFORMANCE SUMMARY
# ============================================================

def summarize_performance(folds, predictions):

    actual = predictions["Actual_Price_INR"].to_numpy()

    predicted = predictions[
        "Predicted_Price_INR"
    ].to_numpy()

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    percentage_errors = absolute_errors / actual * 100

    premium = actual >= PREMIUM_THRESHOLD

    summary = {
        "Model_ID": MODEL_ID,
        "Algorithm": "LightGBM",
        "Feature_Configuration": FEATURE_CONFIGURATION,
        "Target_Mode": TARGET_MODE,
        "CV_Folds": len(folds),

        "Mean_MAE_INR": folds["MAE_INR"].mean(),
        "SD_MAE_INR": folds["MAE_INR"].std(ddof=1),

        "Mean_RMSE_INR": folds["RMSE_INR"].mean(),
        "SD_RMSE_INR": folds["RMSE_INR"].std(ddof=1),

        "Mean_R2": folds["R2"].mean(),
        "SD_R2": folds["R2"].std(ddof=1),

        "OOF_MAE_INR": absolute_errors.mean(),

        "OOF_RMSE_INR": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "OOF_R2": r2_score(actual, predicted),

        "OOF_MAPE_Percentage": percentage_errors.mean(),

        "Median_AE_INR": np.median(absolute_errors),

        "Mean_Error_INR": errors.mean(),

        "Absolute_Mean_Bias_INR": abs(errors.mean()),

        "Within_10_Percent": (
            (percentage_errors <= 10).mean() * 100
        ),

        "Within_20_Percent": (
            (percentage_errors <= 20).mean() * 100
        ),

        "Within_30_Percent": (
            (percentage_errors <= 30).mean() * 100
        ),

        "Severe_Error_Percentage": (
            (percentage_errors > 50).mean() * 100
        ),

        "Premium_Records": int(premium.sum()),

        "Premium_MAE_INR": (
            absolute_errors[premium].mean()
        ),

        "Premium_Mean_Error_INR": (
            errors[premium].mean()
        ),

        "Negative_Predictions": int(
            (predicted < 0).sum()
        ),

        "Zero_Predictions": int(
            (predicted == 0).sum()
        ),

        "Mean_Training_MAE_INR": (
            folds["Training_MAE_INR"].mean()
        ),

        "Mean_MAE_Gap_INR": (
            folds["MAE_Generalization_Gap_INR"].mean()
        )
    }

    return pd.DataFrame([summary])


# ============================================================
# 11. BENCHMARK METRIC COMPARISON
# ============================================================

def compare_metrics(tuned_summary, benchmark_summary):

    tuned = tuned_summary.iloc[0]

    directions = {
        "Mean_MAE_INR": "lower",
        "Mean_RMSE_INR": "lower",
        "Mean_R2": "higher",
        "OOF_MAPE_Percentage": "lower",
        "Absolute_Mean_Bias_INR": "lower",
        "Premium_MAE_INR": "lower",
        "Within_20_Percent": "higher",
        "Severe_Error_Percentage": "lower",
        "Negative_Predictions": "lower"
    }

    records = []

    for _, reference in benchmark_summary.iterrows():

        for metric, direction in directions.items():

            reference_value = float(reference[metric])

            tuned_value = float(tuned[metric])

            if direction == "lower":

                improvement = reference_value - tuned_value

            else:

                improvement = tuned_value - reference_value

            if np.isclose(
                improvement,
                0,
                atol=1e-9,
                rtol=0
            ):

                status = "Equal"

            elif improvement > 0:

                status = "Improved"

            else:

                status = "Worse"

            records.append({
                "Reference_Model": reference["Model_ID"],
                "Metric": metric,
                "Reference_Value": reference_value,
                "Tuned_Value": tuned_value,
                "Improvement": improvement,
                "Status": status
            })

    return pd.DataFrame(records)


# ============================================================
# 12. PAIRED PREDICTION COMPARISON
# ============================================================

def compare_predictions(
    tuned_predictions,
    benchmark_predictions
):

    paired_frames = []

    fold_records = []

    for model_id, reference in (
        benchmark_predictions.items()
    ):

        paired = tuned_predictions.merge(
            reference[[
                "Training_Row_Index",
                "Fold",
                "Actual_Price_INR",
                "Predicted_Price_INR"
            ]],
            on="Training_Row_Index",
            suffixes=("_Tuned", "_Reference"),
            validate="one_to_one"
        )

        assert len(paired) == len(tuned_predictions)

        assert np.array_equal(
            paired["Fold_Tuned"],
            paired["Fold_Reference"]
        )

        assert np.allclose(
            paired["Actual_Price_INR_Tuned"],
            paired["Actual_Price_INR_Reference"]
        )

        paired["Reference_Model"] = model_id

        paired["Reference_Absolute_Error_INR"] = abs(
            paired["Actual_Price_INR_Reference"]
            - paired["Predicted_Price_INR_Reference"]
        )

        paired["Tuned_Absolute_Error_INR"] = abs(
            paired["Actual_Price_INR_Tuned"]
            - paired["Predicted_Price_INR_Tuned"]
        )

        paired["AE_Reduction_INR"] = (
            paired["Reference_Absolute_Error_INR"]
            - paired["Tuned_Absolute_Error_INR"]
        )

        paired["Improved"] = (
            paired["AE_Reduction_INR"] > 0
        )

        paired_frames.append(paired)

        for fold, group in paired.groupby("Fold_Tuned"):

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
                "MAE_Improvement_Percentage": (
                    (reference_mae - tuned_mae)
                    / reference_mae * 100
                ),
                "Improved": tuned_mae < reference_mae
            })

    return (
        pd.concat(paired_frames, ignore_index=True),
        pd.DataFrame(fold_records)
    )


# ============================================================
# 13. HYPERPARAMETER STABILITY
# ============================================================

def analyze_hyperparameters(search_results):

    parameter_names = list(BASELINE_PARAMETERS)

    candidate_summary = (
        search_results
        .groupby(
            ["Candidate_ID"] + parameter_names,
            as_index=False
        )
        .agg(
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
            Times_Selected=("Selected", "sum")
        )
        .sort_values("Mean_Inner_MAE_INR")
        .reset_index(drop=True)
    )

    candidate_summary.insert(
        0,
        "Rank",
        np.arange(1, len(candidate_summary) + 1)
    )

    effect_records = []

    for parameter in parameter_names:

        for value, group in search_results.groupby(
            parameter
        ):

            effect_records.append({
                "Hyperparameter": parameter,
                "Value": value,
                "Evaluations": len(group),
                "Mean_Inner_MAE_INR": group[
                    "Mean_Inner_MAE_INR"
                ].mean(),
                "Best_Inner_MAE_INR": group[
                    "Mean_Inner_MAE_INR"
                ].min(),
                "Times_Selected": int(
                    group["Selected"].sum()
                )
            })

    return (
        candidate_summary,
        pd.DataFrame(effect_records)
    )


# ============================================================
# 14. PRICE SEGMENT ANALYSIS
# ============================================================

def analyze_price_segments(prediction_frames):

    bins = [
        0,
        200_000,
        500_000,
        1_000_000,
        2_000_000,
        np.inf
    ]

    labels = [
        "Below 2 Lakh",
        "2-5 Lakh",
        "5-10 Lakh",
        "10-20 Lakh",
        "20 Lakh and Above"
    ]

    records = []

    for model_id, frame in prediction_frames.items():

        frame = frame.copy()

        frame["Price_Segment"] = pd.cut(
            frame["Actual_Price_INR"],
            bins=bins,
            labels=labels,
            right=False
        )

        for segment, group in frame.groupby(
            "Price_Segment",
            observed=True
        ):

            actual = group[
                "Actual_Price_INR"
            ].to_numpy()

            predicted = group[
                "Predicted_Price_INR"
            ].to_numpy()

            metrics = calculate_metrics(actual, predicted)

            records.append({
                "Model_ID": model_id,
                "Price_Segment": str(segment),
                "Records": len(group),
                **metrics
            })

    return pd.DataFrame(records)


# ============================================================
# 15. FEATURE IMPORTANCE ANALYSIS
# ============================================================

def identify_feature_group(encoded_name):

    raw_name = encoded_name.split("__", 1)[-1]

    # Longest prefixes first to distinguish brand_model
    # from brand and similarly named numerical features.

    feature_groups = [
        "missing_specification_count",
        "mileage_kmpl_applicable",
        "mileage_kmkg_applicable",
        "mileage_unit_unknown",
        "annual_km_estimate",
        "max_power_bhp",
        "log_km_driven",
        "torque_density",
        "power_density",
        "engine_litres",
        "torque_missing",
        "engine_missing",
        "power_missing",
        "mileage_missing",
        "seats_missing",
        "rpm_missing",
        "brand_model",
        "vehicle_age",
        "seller_type",
        "transmission",
        "rpm_midpoint",
        "rpm_range",
        "mileage_kmpl",
        "mileage_kmkg",
        "torque_nm",
        "brand",
        "owner",
        "fuel",
        "seats",
        "name"
    ]

    for feature in sorted(
        feature_groups,
        key=len,
        reverse=True
    ):

        if (
            raw_name == feature
            or raw_name.startswith(feature + "_")
        ):

            return feature

    return raw_name


def analyze_feature_importance(importance):

    importance = importance.copy()

    importance["Feature_Group"] = importance[
        "Encoded_Feature"
    ].apply(identify_feature_group)

    # Missing encoded columns in a fold contribute zero
    # to the cross-fold mean importance.

    encoded_matrix = importance.pivot_table(
        index="Encoded_Feature",
        columns="Outer_Fold",
        values="Normalized_Gain",
        aggfunc="sum",
        fill_value=0
    ).reindex(
        columns=range(1, CV_FOLDS + 1),
        fill_value=0
    )

    encoded_summary = pd.DataFrame({
        "Encoded_Feature": encoded_matrix.index,
        "Mean_Normalized_Gain": (
            encoded_matrix.mean(axis=1).to_numpy()
        ),
        "SD_Normalized_Gain": (
            encoded_matrix.std(axis=1).to_numpy()
        )
    })

    encoded_summary = encoded_summary.sort_values(
        "Mean_Normalized_Gain",
        ascending=False
    )

    grouped_matrix = importance.pivot_table(
        index="Feature_Group",
        columns="Outer_Fold",
        values="Normalized_Gain",
        aggfunc="sum",
        fill_value=0
    ).reindex(
        columns=range(1, CV_FOLDS + 1),
        fill_value=0
    )

    grouped_summary = pd.DataFrame({
        "Feature_Group": grouped_matrix.index,
        "Importance_Percentage": (
            grouped_matrix.mean(axis=1).to_numpy() * 100
        )
    }).sort_values(
        "Importance_Percentage",
        ascending=False
    )

    return importance, encoded_summary, grouped_summary


# ============================================================
# 16. LEARNING CURVE DIAGNOSTICS
# ============================================================

def analyze_learning_curves(learning):

    records = []

    for fold, group in learning.groupby("Outer_Fold"):

        group = group.sort_values("Boosting_Stage")

        best = group.loc[
            group["Validation_MAE_INR"].idxmin()
        ]

        final = group.iloc[-1]

        records.append({
            "Outer_Fold": fold,
            "Fitted_Stages": int(final["Boosting_Stage"]),
            "Diagnostic_Best_Stage": int(
                best["Boosting_Stage"]
            ),
            "Best_Stage_Validation_MAE_INR": (
                best["Validation_MAE_INR"]
            ),
            "Final_Stage_Validation_MAE_INR": (
                final["Validation_MAE_INR"]
            ),
            "Best_Stage_Is_Final": (
                best["Boosting_Stage"]
                == final["Boosting_Stage"]
            ),
            "Diagnostic_Only": True,
            "Used_For_Model_Selection": False
        })

    return pd.DataFrame(records)


# ============================================================
# 17. EXPLORATORY ENSEMBLE ANALYSIS
# ============================================================

def analyze_ensembles(prediction_frames):

    aliases = {
        "Ridge_F6_log_tuned": "Ridge",
        "Random_Forest_F6_log_tuned": "RF",
        "Gradient_Boosting_F5_log_tuned": "GB",
        "XGBoost_F5_log_tuned": "XGB",
        MODEL_ID: "LGBM"
    }

    matrix = pd.DataFrame()

    actual = None

    fold_values = None

    for model_id, alias in aliases.items():

        frame = prediction_frames[model_id].sort_values(
            "Training_Row_Index"
        ).reset_index(drop=True)

        current_actual = frame[
            "Actual_Price_INR"
        ].to_numpy()

        current_folds = frame["Fold"].to_numpy()

        if actual is None:

            actual = current_actual

            fold_values = current_folds

        else:

            assert np.allclose(actual, current_actual)

            assert np.array_equal(
                fold_values,
                current_folds
            )

        matrix[alias] = frame[
            "Predicted_Price_INR"
        ].to_numpy()

    residuals = matrix.rsub(actual, axis=0)

    correlation = residuals.corr(method="pearson")

    spearman = residuals.corr(method="spearman")

    ensemble_records = []

    ensemble_predictions = []

    names = list(matrix.columns)

    premium = actual >= PREMIUM_THRESHOLD

    for size in range(2, len(names) + 1):

        for members in combinations(names, size):

            predicted = matrix[
                list(members)
            ].mean(axis=1).to_numpy()

            ensemble_id = "_".join(members) + "_Equal"

            errors = predicted - actual

            absolute_errors = np.abs(errors)

            percentage_errors = (
                absolute_errors / actual * 100
            )

            fold_maes = [
                absolute_errors[
                    fold_values == fold
                ].mean()
                for fold in sorted(set(fold_values))
            ]

            ensemble_records.append({
                "Model_ID": ensemble_id,
                "Members": ",".join(members),
                "Number_Of_Models": size,
                "Weight_Per_Model": 1 / size,
                "Weight_Sum": size * (1 / size),
                "Mean_MAE_INR": np.mean(fold_maes),
                "OOF_MAE_INR": absolute_errors.mean(),
                "OOF_RMSE_INR": np.sqrt(
                    mean_squared_error(actual, predicted)
                ),
                "OOF_R2": r2_score(actual, predicted),
                "OOF_MAPE_Percentage": (
                    percentage_errors.mean()
                ),
                "Mean_Error_INR": errors.mean(),
                "Premium_MAE_INR": (
                    absolute_errors[premium].mean()
                ),
                "Within_20_Percent": (
                    (percentage_errors <= 20).mean() * 100
                ),
                "Severe_Error_Percentage": (
                    (percentage_errors > 50).mean() * 100
                ),
                "Exploratory_Only": True,
                "Weights_Optimized": False,
                "Final_Ensemble_Selected": False
            })

            ensemble_predictions.append(pd.DataFrame({
                "Training_Row_Index": np.arange(len(actual)),
                "Model_ID": ensemble_id,
                "Fold": fold_values,
                "Actual_Price_INR": actual,
                "Predicted_Price_INR": predicted,
                "Absolute_Error_INR": absolute_errors
            }))

    ensemble_summary = pd.DataFrame(
        ensemble_records
    ).sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    ensemble_summary.insert(
        0,
        "Rank",
        np.arange(1, len(ensemble_summary) + 1)
    )

    return (
        ensemble_summary,
        pd.concat(
            ensemble_predictions,
            ignore_index=True
        ),
        correlation,
        spearman
    )


# ============================================================
# 18. RESEARCH VISUALIZATIONS
# ============================================================

def create_figures(
    individual_comparison,
    folds,
    predictions,
    candidates,
    effects,
    paired_folds,
    segments,
    importance,
    learning,
    ensembles,
    correlation,
    spearman
):

    # Figure 1: Individual model MAE

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=individual_comparison,
        x="Mean_MAE_INR",
        y="Model_ID",
        color="steelblue"
    )

    plt.title("Individual Model MAE Comparison")

    save_figure("01_individual_model_mae.png")

    # Figure 2: Individual model RMSE

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=individual_comparison,
        x="Mean_RMSE_INR",
        y="Model_ID",
        color="steelblue"
    )

    plt.title("Individual Model RMSE Comparison")

    save_figure("02_individual_model_rmse.png")

    # Figure 3: Mean CV R2

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=individual_comparison,
        x="Mean_R2",
        y="Model_ID",
        color="steelblue"
    )

    plt.title("Mean Cross-Validation R2")

    save_figure("03_individual_model_r2.png")

    # Figure 4: Top hyperparameter candidates

    plt.figure(figsize=(12, 7))

    top = candidates.head(15).copy()

    top["Candidate"] = (
        top["Candidate_ID"].astype(str)
    )

    sns.barplot(
        data=top,
        x="Mean_Inner_MAE_INR",
        y="Candidate",
        color="steelblue"
    )

    plt.title("Top LightGBM Search Candidates")

    save_figure("04_top_candidates.png")

    # Figure 5: Candidate selection stability

    plt.figure(figsize=(12, 5))

    sns.barplot(
        data=candidates,
        x="Candidate_ID",
        y="Times_Selected",
        color="steelblue"
    )

    plt.title("Hyperparameter Selection Frequency")

    save_figure("05_candidate_stability.png")

    # Figure 6: Training and validation MAE

    plt.figure(figsize=(10, 6))

    plt.plot(
        folds["Outer_Fold"],
        folds["Training_MAE_INR"],
        marker="o",
        label="Training"
    )

    plt.plot(
        folds["Outer_Fold"],
        folds["MAE_INR"],
        marker="o",
        label="Validation"
    )

    plt.xlabel("Outer fold")

    plt.ylabel("MAE (INR)")

    plt.title("Training and Validation Generalization Gap")

    plt.legend()

    save_figure("06_generalization_gap.png")

    # Figure 7: Paired fold comparison

    plt.figure(figsize=(13, 7))

    sns.lineplot(
        data=paired_folds,
        x="Fold",
        y="MAE_Improvement_Percentage",
        hue="Reference_Model",
        marker="o"
    )

    plt.axhline(0, linestyle="--", color="black")

    plt.title("Paired Fold MAE Improvement")

    save_figure("07_paired_fold_comparison.png")

    # Figure 8: Actual versus predicted prices

    plt.figure(figsize=(8, 8))

    plt.scatter(
        predictions["Actual_Price_INR"],
        predictions["Predicted_Price_INR"],
        alpha=0.35,
        s=12
    )

    maximum = max(
        predictions["Actual_Price_INR"].max(),
        predictions["Predicted_Price_INR"].max()
    )

    plt.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
        color="black"
    )

    plt.xlabel("Actual price (INR)")

    plt.ylabel("Predicted price (INR)")

    plt.title("LightGBM OOF Predictions")

    save_figure("08_actual_vs_predicted.png")

    # Figure 9: Residual distribution

    plt.figure(figsize=(11, 6))

    sns.histplot(
        predictions["Residual_INR"],
        bins=70
    )

    plt.axvline(0, color="black", linestyle="--")

    plt.title("LightGBM Residual Distribution")

    save_figure("09_residual_distribution.png")

    # Figure 10: Price segment comparison

    plt.figure(figsize=(15, 7))

    sns.barplot(
        data=segments,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID"
    )

    plt.xticks(rotation=20)

    plt.title("Price Segment MAE Comparison")

    save_figure("10_price_segment_comparison.png")

    # Figure 11: Grouped feature importance

    plt.figure(figsize=(11, 8))

    sns.barplot(
        data=importance.head(20),
        x="Importance_Percentage",
        y="Feature_Group",
        color="steelblue"
    )

    plt.title("Grouped Normalized LightGBM Gain")

    save_figure("11_grouped_feature_importance.png")

    # Figure 12: Learning curves

    plt.figure(figsize=(12, 7))

    sns.lineplot(
        data=learning,
        x="Boosting_Stage",
        y="Validation_MAE_INR",
        hue="Outer_Fold",
        palette="tab10",
        legend="full"
    )

    plt.title("Diagnostic Validation Learning Curves")

    save_figure("12_learning_curves.png")

    # Figure 13: Hyperparameter effects

    plt.figure(figsize=(11, 6))

    tree_effects = effects.loc[
        effects["Hyperparameter"] == "n_estimators"
    ]

    sns.lineplot(
        data=tree_effects,
        x="Value",
        y="Mean_Inner_MAE_INR",
        marker="o"
    )

    plt.title("Descriptive Effect of Number of Trees")

    save_figure("13_tree_count_effect.png")

    # Figure 14: Exploratory ensemble ranking

    plt.figure(figsize=(13, 9))

    sns.barplot(
        data=ensembles.head(15),
        x="Mean_MAE_INR",
        y="Model_ID",
        color="steelblue"
    )

    plt.title("Top Exploratory Equal-Weight Ensembles")

    save_figure("14_ensemble_ranking.png")

    # Figure 15: Pearson residual correlation

    plt.figure(figsize=(8, 7))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.title("Residual Pearson Correlation")

    save_figure("15_residual_pearson.png")

    # Figure 16: Spearman residual correlation

    plt.figure(figsize=(8, 7))

    sns.heatmap(
        spearman,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.title("Residual Spearman Correlation")

    save_figure("16_residual_spearman.png")


# ============================================================
# 19. EXPERIMENT VALIDATION
# ============================================================

def validate_results(
    X,
    y,
    results,
    candidates,
    previous_integrity,
    fingerprints_before,
    fingerprints_after,
    summary,
    individual_comparison,
    paired,
    paired_folds,
    segments,
    candidate_summary,
    grouped_importance,
    learning_diagnostics,
    ensembles,
    ensemble_predictions,
    correlation
):

    folds = results["folds"]

    predictions = results["predictions"]

    search = results["search"]

    selected = results["best_parameters"]

    original = individual_comparison.loc[
        individual_comparison["Model_ID"]
        == REFERENCE_MODEL
    ].iloc[0]

    old_blend = ensembles.loc[
        ensembles["Model_ID"]
        == "Ridge_GB_XGB_Equal"
    ].iloc[0]

    checks = {
        "Expected training records": len(X) == 5540,

        "Expected input features": X.shape[1] == 29,

        "Positive target": bool((y > 0).all()),

        "Target excluded": "selling_price" not in X.columns,

        "Previous source integrity": bool(
            previous_integrity["Passed"].all()
        ),

        "Current sources unchanged": (
            fingerprints_before.equals(fingerprints_after)
        ),

        "Expected candidate count": (
            len(candidates) == SEARCH_ITERATIONS
        ),

        "Unique candidates": (
            len({
                parameter_signature(c)
                for c in candidates
            }) == SEARCH_ITERATIONS
        ),

        "Original candidate included": (
            BASELINE_PARAMETERS in candidates
        ),

        "Valid leaf depth constraints": all(
            c["num_leaves"] <= 2 ** c["max_depth"]
            for c in candidates
        ),

        "Expected outer folds": len(folds) == CV_FOLDS,

        "Expected inner audits": (
            len(results["splits"])
            == CV_FOLDS * INNER_FOLDS
        ),

        "Nested split isolation": bool(
            results["splits"]["Passed"].all()
        ),

        "Expected search records": (
            len(search) == CV_FOLDS * SEARCH_ITERATIONS
        ),

        "Complete candidates per fold": bool(
            (
                search.groupby("Outer_Fold").size()
                == SEARCH_ITERATIONS
            ).all()
        ),

        "One selected candidate per fold": bool(
            (
                search.groupby("Outer_Fold")[
                    "Selected"
                ].sum() == 1
            ).all()
        ),

        "Inner search no worse than baseline": bool(
            (
                selected["Inner_MAE_Reduction_INR"]
                >= -1e-6
            ).all()
        ),

        "Complete OOF predictions": (
            len(predictions) == len(X)
        ),

        "Unique OOF positions": bool(
            predictions["Training_Row_Index"].is_unique
        ),

        "OOF row alignment": np.array_equal(
            predictions["Training_Row_Index"],
            np.arange(len(X))
        ),

        "Actual prices match": np.allclose(
            predictions["Actual_Price_INR"],
            y.to_numpy()
        ),

        "Finite predictions": bool(
            np.isfinite(
                predictions["Predicted_Price_INR"]
            ).all()
        ),

        "Positive predictions": bool(
            (
                predictions["Predicted_Price_INR"] > 0
            ).all()
        ),

        "Residual reconstruction": np.allclose(
            predictions["Residual_INR"],
            predictions["Actual_Price_INR"]
            - predictions["Predicted_Price_INR"]
        ),

        "Absolute error reconstruction": np.allclose(
            predictions["Absolute_Error_INR"],
            abs(predictions["Residual_INR"])
        ),

        "Mean and pooled MAE agreement": np.isclose(
            summary.iloc[0]["Mean_MAE_INR"],
            summary.iloc[0]["OOF_MAE_INR"],
            rtol=1e-10
        ),

        "Original LightGBM benchmark reproduced": np.isclose(
            original["Mean_MAE_INR"],
            86255.37208577828,
            rtol=1e-9
        ),

        "Six individual models compared": (
            len(individual_comparison) == 6
        ),

        "Complete paired row comparisons": (
            len(paired) == len(X) * 5
        ),

        "Complete paired fold comparisons": (
            len(paired_folds) == CV_FOLDS * 5
        ),

        "Complete price segment coverage": (
            len(segments) == 30
        ),

        "Price segment records preserved": bool(
            (
                segments.groupby("Model_ID")[
                    "Records"
                ].sum() == len(X)
            ).all()
        ),

        "Candidate summary complete": (
            len(candidate_summary) == SEARCH_ITERATIONS
        ),

        "Candidate selection frequency": (
            candidate_summary["Times_Selected"].sum()
            == CV_FOLDS
        ),

        "Finite feature importance": bool(
            np.isfinite(
                results["importance"]["Gain_Importance"]
            ).all()
        ),

        "Nonnegative feature importance": bool(
            (
                results["importance"]["Gain_Importance"]
                >= 0
            ).all()
        ),

        "Grouped importance normalization": np.isclose(
            grouped_importance[
                "Importance_Percentage"
            ].sum(),
            100
        ),

        "Valid fitted tree counts": bool(
            (
                folds["Actual_Fitted_Trees"] > 0
            ).all()
            and (
                folds["Actual_Fitted_Trees"]
                <= folds["n_estimators"]
            ).all()
        ),

        "Learning curves diagnostic only": bool(
            learning_diagnostics["Diagnostic_Only"].all()
            and not learning_diagnostics[
                "Used_For_Model_Selection"
            ].any()
        ),

        "Twenty-six exploratory ensembles": (
            len(ensembles) == 26
        ),

        "Complete ensemble predictions": (
            len(ensemble_predictions) == len(X) * 26
        ),

        "Ensemble weights sum to one": np.allclose(
            ensembles["Weight_Sum"],
            1
        ),

        "Finite residual correlations": bool(
            np.isfinite(correlation.to_numpy()).all()
        ),

        "Previous best blend reproduced": np.isclose(
            old_blend["Mean_MAE_INR"],
            71686.65370508772,
            rtol=1e-8
        ),

        "Original fold assignments retained": np.array_equal(
            predictions["Fold"].to_numpy(),
            pd.read_csv(
                PROJECT_ROOT
                / "reports"
                / "experiments"
                / "cv_fold_assignments.csv"
            )["Validation_Fold"].to_numpy()
        )
    }

    validation = pd.DataFrame([
        {
            "Test": name,
            "Passed": bool(passed)
        }
        for name, passed in checks.items()
    ])

    save_csv(
        validation,
        "optimization_validation.csv"
    )

    failed = validation.loc[
        ~validation["Passed"]
    ]

    if not failed.empty:

        print("\nFAILED VALIDATION TESTS")

        print(failed.to_string(index=False))

        raise AssertionError(
            "LightGBM experiment validation failed."
        )

    return validation


# ============================================================
# 20. RESEARCH REPORT
# ============================================================

def generate_research_report(
    experiment_summary,
    individual_comparison,
    candidates,
    selected,
    ensembles,
    validation
):

    lines = [
        "# LightGBM Hyperparameter Optimization",
        "",
        "## Phase 7.1E",
        "",
        "## Methodology",
        "",
        "- Feature configuration: F6",
        "- Target transformation: natural logarithm",
        "- Dense encoded feature representation",
        "- Five outer and three inner folds",
        "- Twenty-five fixed search candidates",
        "- 380 total model fits",
        "- Primary metric: MAE in INR",
        "- Controlled leaf-wise tree growth",
        "- No outer-validation early stopping",
        "",
        "## Experiment Summary",
        ""
    ]

    for _, row in experiment_summary.iterrows():

        lines.append(
            f"- {row['Metric']}: {row['Value']}"
        )

    lines.extend([
        "",
        "## Individual Model Ranking",
        ""
    ])

    for _, row in individual_comparison.iterrows():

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
            default=str
        ),
        "```",
        "",
        "## Selected Parameters by Fold",
        ""
    ])

    for _, row in selected.iterrows():

        lines.append(
            f"- Fold {row['Outer_Fold']}: "
            f"candidate {row['Selected_Candidate_ID']}"
        )

    lines.extend([
        "",
        "## Exploratory Ensemble Results",
        ""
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
        f"- Passed: {validation['Passed'].sum()}"
        f"/{len(validation)}",
        "",
        "## Research Limitations",
        "",
        "- Candidate sampling is not exhaustive.",
        "- Earlier experiments informed model selection.",
        "- Outer folds have been reused across experiments.",
        "- Research-level selection optimism remains possible.",
        "- Learning curves are diagnostic only.",
        "- Marginal parameter effects are confounded.",
        "- Gain importance is not causal.",
        "- Equal-weight ensembles are exploratory.",
        "- Premium vehicles remain underrepresented.",
        "- Reserved test evaluation has not been performed.",
        "- No production model has been selected."
    ])

    (
        REPORT_DIR
        / "LIGHTGBM_OPTIMIZATION_REPORT.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ============================================================
# 21. MAIN EXPERIMENT
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 80)

    print("INTELLIGENT USED CAR PRICE PREDICTION")

    print("PHASE 7.1E: LIGHTGBM OPTIMIZATION")

    print("=" * 80)

    print("\nVerifying previous experiment sources...")

    previous_integrity = verify_previous_manifest()

    fingerprints_before = capture_source_fingerprints()

    print(
        "Previous source fingerprints:",
        len(previous_integrity)
    )

    print(
        "Current source fingerprints:",
        len(fingerprints_before)
    )

    dataset = load_training_data()

    X, y = prepare_xy(
        dataset,
        configuration=FEATURE_CONFIGURATION
    )

    X = X.reset_index(drop=True)

    y = y.reset_index(drop=True)

    print("\nTraining records:", len(X))

    print("Input features:", X.shape[1])

    outer_splits = get_verified_cv_splits(X, y)

    (
        candidates,
        candidate_table,
        parameter_grid,
        candidate_lookup
    ) = generate_search_candidates()

    save_csv(
        candidate_table,
        "fixed_search_candidates.csv"
    )

    benchmark_summary, benchmark_predictions = (
        load_benchmarks()
    )

    print("\nSearch candidates:", len(candidates))

    print("Expected inner fits:", 375)

    print("Expected outer refits:", 5)

    print("Expected total fits:", 380)

    results = run_nested_optimization(
        X,
        y,
        outer_splits,
        parameter_grid,
        candidate_lookup
    )

    summary = summarize_performance(
        results["folds"],
        results["predictions"]
    )

    individual_comparison = pd.concat(
        [benchmark_summary, summary],
        ignore_index=True
    ).sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    if "Rank" in individual_comparison.columns:

        individual_comparison = (
            individual_comparison.drop(columns="Rank")
        )

    individual_comparison.insert(
        0,
        "Rank",
        np.arange(1, len(individual_comparison) + 1)
    )

    metric_comparison = compare_metrics(
        summary,
        benchmark_summary
    )

    paired, paired_folds = compare_predictions(
        results["predictions"],
        benchmark_predictions
    )

    candidate_summary, effects = (
        analyze_hyperparameters(results["search"])
    )

    prediction_frames = {
        **benchmark_predictions,
        MODEL_ID: results["predictions"]
    }

    segments = analyze_price_segments(
        prediction_frames
    )

    (
        fold_importance,
        encoded_importance,
        grouped_importance
    ) = analyze_feature_importance(
        results["importance"]
    )

    learning_diagnostics = analyze_learning_curves(
        results["learning"]
    )

    (
        ensembles,
        ensemble_predictions,
        correlation,
        spearman
    ) = analyze_ensembles(prediction_frames)

    fingerprints_after = capture_source_fingerprints()

    validation = validate_results(
        X,
        y,
        results,
        candidates,
        previous_integrity,
        fingerprints_before,
        fingerprints_after,
        summary,
        individual_comparison,
        paired,
        paired_folds,
        segments,
        candidate_summary,
        grouped_importance,
        learning_diagnostics,
        ensembles,
        ensemble_predictions,
        correlation
    )

    # Save all research outputs.

    outputs = {
        "optimized_model_summary.csv": summary,

        "optimized_fold_results.csv": results["folds"],

        "optimized_oof_predictions.csv": (
            results["predictions"]
        ),

        "hyperparameter_search_results.csv": (
            results["search"]
        ),

        "best_parameters_by_fold.csv": (
            results["best_parameters"]
        ),

        "nested_split_validation.csv": results["splits"],

        "training_warnings.csv": results["warnings"],

        "individual_model_comparison.csv": (
            individual_comparison
        ),

        "benchmark_metric_comparison.csv": (
            metric_comparison
        ),

        "paired_prediction_comparison.csv": paired,

        "paired_fold_comparison.csv": paired_folds,

        "candidate_performance_summary.csv": (
            candidate_summary
        ),

        "hyperparameter_effects.csv": effects,

        "price_segment_comparison.csv": segments,

        "fold_feature_importance.csv": fold_importance,

        "optimized_feature_importance.csv": (
            encoded_importance
        ),

        "grouped_feature_importance.csv": (
            grouped_importance
        ),

        "learning_curve_records.csv": results["learning"],

        "learning_curve_diagnostics.csv": (
            learning_diagnostics
        ),

        "exploratory_ensemble_analysis.csv": ensembles,

        "exploratory_ensemble_predictions.csv": (
            ensemble_predictions
        ),

        "previous_source_integrity.csv": (
            previous_integrity
        ),

        "optimization_source_manifest.csv": (
            fingerprints_before
        ),

        "optimization_validation.csv": validation
    }

    for filename, dataframe in outputs.items():

        save_csv(dataframe, filename)

    correlation.to_csv(
        REPORT_DIR / "residual_correlation.csv"
    )

    spearman.to_csv(
        REPORT_DIR / "residual_spearman_correlation.csv"
    )

    create_figures(
        individual_comparison,
        results["folds"],
        results["predictions"],
        candidate_summary,
        effects,
        paired_folds,
        segments,
        grouped_importance,
        results["learning"],
        ensembles,
        correlation,
        spearman
    )

    tuned = summary.iloc[0]

    original = benchmark_summary.loc[
        benchmark_summary["Model_ID"] == REFERENCE_MODEL
    ].iloc[0]

    original_mae = float(original["Mean_MAE_INR"])

    tuned_mae = float(tuned["Mean_MAE_INR"])

    mae_improvement = (
        (original_mae - tuned_mae)
        / original_mae * 100
    )

    original_metrics = metric_comparison.loc[
        metric_comparison["Reference_Model"]
        == REFERENCE_MODEL
    ]

    original_pairs = paired.loc[
        paired["Reference_Model"] == REFERENCE_MODEL
    ]

    original_fold_pairs = paired_folds.loc[
        paired_folds["Reference_Model"] == REFERENCE_MODEL
    ]

    def beats(model_id):

        reference_mae = benchmark_summary.loc[
            benchmark_summary["Model_ID"] == model_id,
            "Mean_MAE_INR"
        ].iloc[0]

        return tuned_mae < reference_mae

    best_ensemble = ensembles.iloc[0]

    experiment_metrics = {
        "Experiment": EXPERIMENT_ID,

        "Model": MODEL_ID,

        "Training Records": len(X),

        "Input Features": X.shape[1],

        "Feature Configuration": FEATURE_CONFIGURATION,

        "Target Mode": TARGET_MODE,

        "Search Candidates": len(candidates),

        "Outer Folds": CV_FOLDS,

        "Inner Folds": INNER_FOLDS,

        "Inner Model Fits": (
            CV_FOLDS * INNER_FOLDS * len(candidates)
        ),

        "Outer Refits": CV_FOLDS,

        "Total Model Fits": (
            CV_FOLDS * INNER_FOLDS * len(candidates)
            + CV_FOLDS
        ),

        "Search Result Records": len(results["search"]),

        "OOF Predictions": len(results["predictions"]),

        "Previous Source Fingerprints": (
            len(previous_integrity)
        ),

        "Current Source Fingerprints": (
            len(fingerprints_before)
        ),

        "Best Aggregated Candidate": (
            candidate_summary.iloc[0]["Candidate_ID"]
        ),

        "Best Aggregated Inner MAE INR": (
            candidate_summary.iloc[0]["Mean_Inner_MAE_INR"]
        ),

        "Original LightGBM MAE INR": original_mae,

        "Optimized LightGBM MAE INR": tuned_mae,

        "Optimized LightGBM RMSE INR": (
            tuned["Mean_RMSE_INR"]
        ),

        "Optimized LightGBM Mean R2": tuned["Mean_R2"],

        "Optimized LightGBM MAPE Percentage": (
            tuned["OOF_MAPE_Percentage"]
        ),

        "Optimized Premium MAE INR": (
            tuned["Premium_MAE_INR"]
        ),

        "Optimized Mean Error INR": (
            tuned["Mean_Error_INR"]
        ),

        "Within 20 Percent": tuned["Within_20_Percent"],

        "Severe Error Percentage": (
            tuned["Severe_Error_Percentage"]
        ),

        "Negative Predictions": (
            tuned["Negative_Predictions"]
        ),

        "Training MAE INR": (
            tuned["Mean_Training_MAE_INR"]
        ),

        "Generalization Gap INR": (
            tuned["Mean_MAE_Gap_INR"]
        ),

        "MAE Improvement Percentage": mae_improvement,

        "Beats Original LightGBM": tuned_mae < original_mae,

        "Beats Optimized Ridge": beats(
            "Ridge_F6_log_tuned"
        ),

        "Beats Optimized Random Forest": beats(
            "Random_Forest_F6_log_tuned"
        ),

        "Beats Optimized Gradient Boosting": beats(
            "Gradient_Boosting_F5_log_tuned"
        ),

        "Beats Optimized XGBoost": beats(
            "XGBoost_F5_log_tuned"
        ),

        "Outer Folds Improved": int(
            original_fold_pairs["Improved"].sum()
        ),

        "Vehicles Improved Percentage": (
            original_pairs["Improved"].mean() * 100
        ),

        "Benchmark Metrics Improved": int(
            (original_metrics["Status"] == "Improved").sum()
        ),

        "Benchmark Metrics Equal": int(
            (original_metrics["Status"] == "Equal").sum()
        ),

        "Benchmark Metrics Worse": int(
            (original_metrics["Status"] == "Worse").sum()
        ),

        "Learning Curve Records": len(results["learning"]),

        "Feature Importance Records": len(fold_importance),

        "Exploratory Ensembles": len(ensembles),

        "Best Exploratory Ensemble": (
            best_ensemble["Model_ID"]
        ),

        "Best Exploratory Ensemble MAE INR": (
            best_ensemble["Mean_MAE_INR"]
        ),

        "Validation Tests Passed": int(
            validation["Passed"].sum()
        ),

        "Training Warnings": len(results["warnings"]),

        "Research Figures Generated": len(
            list(FIGURE_DIR.glob("*.png"))
        ),

        "Dataset Modified": False,

        "Previous Reports Modified": False,

        "Reserved Test Dataset Accessed": False,

        "Final Model Selected": False,

        "Final Ensemble Selected": False,

        "Production Model Saved": False,

        "Total Runtime Seconds": (
            time.perf_counter() - start
        )
    }

    experiment_summary = pd.DataFrame([
        {
            "Metric": key,
            "Value": value
        }
        for key, value in experiment_metrics.items()
    ])

    save_csv(
        experiment_summary,
        "optimization_experiment_summary.csv"
    )

    settings = {
        "experiment": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "feature_configuration": FEATURE_CONFIGURATION,
        "target_mode": TARGET_MODE,
        "random_state": RANDOM_STATE,
        "outer_folds": CV_FOLDS,
        "inner_folds": INNER_FOLDS,
        "search_candidates": SEARCH_ITERATIONS,
        "primary_metric": "MAE_INR",
        "baseline_parameters": BASELINE_PARAMETERS,
        "parameter_space": PARAMETER_SPACE,
        "fixed_candidates": candidates,
        "outer_early_stopping": False,
        "subsample_freq": 1,
        "reserved_test_accessed": False,
        "final_model_selected": False
    }

    (
        REPORT_DIR / "optimization_settings.json"
    ).write_text(
        json.dumps(settings, indent=4),
        encoding="utf-8"
    )

    generate_research_report(
        experiment_summary,
        individual_comparison,
        candidate_summary,
        results["best_parameters"],
        ensembles,
        validation
    )

    print("\n" + "=" * 80)

    print("LIGHTGBM OPTIMIZATION COMPLETED")

    print("=" * 80)

    print(experiment_summary.to_string(index=False))

    print("\nINDIVIDUAL MODEL RANKING")

    print(
        individual_comparison[[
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

    print("\nReserved test dataset remains untouched.")


if __name__ == "__main__":

    main()
