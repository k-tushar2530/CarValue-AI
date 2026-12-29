
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 7.1C:
Gradient Boosting Hyperparameter Optimization

Experiment: E05-Gradient-Boosting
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

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import (
    KFold,
    ParameterSampler,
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

EXPERIMENT_ID = "E05-Gradient-Boosting"

MODEL_ID = "Gradient_Boosting_F5_log_tuned"

ORIGINAL_MODEL_ID = "Gradient_Boosting_F5_log"

RIDGE_MODEL_ID = "Ridge_F6_log_tuned"

RF_MODEL_ID = "Random_Forest_F6_log_tuned"

FEATURE_CONFIGURATION = "F5"

TARGET_MODE = "log"

INNER_FOLDS = 3

N_CANDIDATES = 25

N_JOBS = 1

DPI = 300

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "gradient_boosting"
)

FIGURE_DIR = REPORT_DIR / "figures"

ORIGINAL_DIR = (
    PROJECT_ROOT
    / "reports"
    / "gradient_boosting"
)

RIDGE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "ridge"
)

RF_DIR = (
    PROJECT_ROOT
    / "reports"
    / "optimization"
    / "random_forest"
)

PARAMETER_SPACE = {
    "n_estimators": [200, 400, 600, 1000],
    "learning_rate": [0.02, 0.05, 0.1],
    "max_depth": [2, 3, 4, 5],
    "min_samples_leaf": [2, 5, 10],
    "subsample": [0.7, 0.85, 1.0],
}

ORIGINAL_PARAMETERS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 1,
    "subsample": 1.0,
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

    manifest_path = (
        PROJECT_ROOT
        / "reports"
        / "ensemble_research"
        / "ensemble_source_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    records = []

    for row in manifest.itertuples(index=False):

        path = PROJECT_ROOT / row.Relative_Path

        current = (
            sha256_file(path)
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
        "previous_source_integrity.csv",
    )

    assert result["Passed"].all(), (
        "Previous experiment source integrity failed."
    )

    return result


def capture_source_manifest():

    paths = [
        PROJECT_ROOT
        / "data"
        / "processed"
        / "train_physics_validated_features.csv",

        PROJECT_ROOT
        / "reports"
        / "experiments"
        / "cv_fold_assignments.csv",

        ORIGINAL_DIR
        / "gradient_boosting_oof_predictions.csv",

        ORIGINAL_DIR
        / "gradient_boosting_model_comparison.csv",

        RIDGE_DIR
        / "optimized_oof_predictions.csv",

        RIDGE_DIR
        / "optimized_model_summary.csv",

        RF_DIR
        / "optimized_oof_predictions.csv",

        RF_DIR
        / "optimized_model_summary.csv",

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
        / "gradient_boosting_optimization.py",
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
            "File_Size_Bytes": path.stat().st_size,
            "SHA256": sha256_file(path),
        })

    return pd.DataFrame(records)


# ============================================================
# 3. GENERATE FIXED SEARCH CANDIDATES
# ============================================================

def generate_candidates():

    sampled = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=N_CANDIDATES - 1,
            random_state=RANDOM_STATE,
        )
    )

    candidates = [
        ORIGINAL_PARAMETERS.copy()
    ] + sampled

    assert len(candidates) == N_CANDIDATES

    unique = {
        json.dumps(candidate, sort_keys=True)
        for candidate in candidates
    }

    assert len(unique) == N_CANDIDATES

    records = []

    for index, parameters in enumerate(
        candidates,
        start=1,
    ):

        records.append({
            "Candidate_ID": index,
            "Is_Original_Configuration": index == 1,
            **parameters,
        })

    return candidates, pd.DataFrame(records)


# ============================================================
# 4. BUILD MODEL PIPELINE
# ============================================================

def create_pipeline():

    estimator = GradientBoostingRegressor(
        **ORIGINAL_PARAMETERS,
        random_state=RANDOM_STATE,
        loss="squared_error",
        n_iter_no_change=None,
    )

    definition = {
        "estimator": estimator,
        "scale": False,
        "category": "Boosting",
    }

    return build_experiment_pipeline(
        model_definition=definition,
        feature_configuration=FEATURE_CONFIGURATION,
        target_mode=TARGET_MODE,
    )


def create_parameter_grid(candidates):

    return [
        {
            f"model__regressor__{key}": [value]

            for key, value in candidate.items()
        }

        for candidate in candidates
    ]


def extract_parameters(parameters):

    return {
        key.replace(
            "model__regressor__",
            "",
        ): value

        for key, value in parameters.items()
    }


# ============================================================
# 5. LOAD AND ALIGN BENCHMARK PREDICTIONS
# ============================================================

def load_reference_predictions(
    path,
    model_id,
    dataset,
    outer_splits,
    filter_original=False,
):

    data = pd.read_csv(path)

    if filter_original:

        if "Model_ID" in data.columns:

            data = data[
                data["Model_ID"] == model_id
            ]

        else:

            data = data[
                (
                    data["Feature_Configuration"]
                    == FEATURE_CONFIGURATION
                )
                & (
                    data["Target_Mode"]
                    == TARGET_MODE
                )
            ]

    data = data.sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    assert len(data) == len(dataset)

    assert data["Training_Row_Index"].is_unique

    assert np.array_equal(
        data["Training_Row_Index"],
        np.arange(len(dataset)),
    )

    assert np.array_equal(
        data["Actual_Price_INR"],
        dataset["selling_price"].to_numpy(),
    )

    expected_folds = np.zeros(
        len(dataset),
        dtype=int,
    )

    for fold, (_, validation_index) in enumerate(
        outer_splits,
        start=1,
    ):

        expected_folds[validation_index] = fold

    assert np.array_equal(
        data["Fold"],
        expected_folds,
    )

    assert np.isfinite(
        data["Predicted_Price_INR"]
    ).all()

    data["Model_ID"] = model_id

    data["Residual_INR"] = (
        data["Actual_Price_INR"]
        - data["Predicted_Price_INR"]
    )

    data["Absolute_Error_INR"] = (
        data["Residual_INR"].abs()
    )

    data["Percentage_Error"] = (
        data["Absolute_Error_INR"]
        / data["Actual_Price_INR"]
        * 100
    )

    return data


# ============================================================
# 6. INNER FOLD VALIDATION
# ============================================================

def create_inner_splits(
    outer_fold,
    outer_train,
    outer_validation,
):

    splitter = KFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = list(
        splitter.split(outer_train)
    )

    records = []

    validation_counts = np.zeros(
        len(outer_train),
        dtype=int,
    )

    for inner_fold, (train, validation) in enumerate(
        splits,
        start=1,
    ):

        global_train = outer_train[train]

        global_validation = outer_train[validation]

        train_validation_overlap = len(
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
                outer_validation,
            )
        )

        validation_counts[validation] += 1

        passed = (
            train_validation_overlap == 0
            and outer_overlap == 0
        )

        records.append({
            "Outer_Fold": outer_fold,
            "Inner_Fold": inner_fold,
            "Training_Records": len(train),
            "Validation_Records": len(validation),
            "Inner_Overlap": train_validation_overlap,
            "Outer_Validation_Overlap": outer_overlap,
            "Passed": passed,
        })

    assert np.all(validation_counts == 1)

    audit = pd.DataFrame(records)

    assert audit["Passed"].all()

    return splits, audit


# ============================================================
# 7. NESTED HYPERPARAMETER OPTIMIZATION
# ============================================================

def run_nested_optimization(
    X,
    y,
    outer_splits,
    candidates,
):

    fold_records = []

    prediction_records = []

    search_records = []

    parameter_records = []

    importance_records = []

    learning_records = []

    warning_records = []

    audit_frames = []

    oof_counts = np.zeros(
        len(X),
        dtype=int,
    )

    grid = create_parameter_grid(candidates)

    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }

    for outer_fold, (
        train_index,
        validation_index,
    ) in enumerate(outer_splits, start=1):

        print("\n" + "=" * 75)

        print(
            f"OUTER FOLD {outer_fold}/{CV_FOLDS}"
        )

        print("=" * 75)

        X_train = X.iloc[train_index]

        X_validation = X.iloc[validation_index]

        y_train = y.iloc[train_index]

        y_validation = y.iloc[validation_index]

        inner_splits, audit = create_inner_splits(
            outer_fold,
            train_index,
            validation_index,
        )

        audit_frames.append(audit)

        search = GridSearchCV(
            estimator=create_pipeline(),
            param_grid=grid,
            scoring=scoring,
            refit="MAE",
            cv=inner_splits,
            n_jobs=N_JOBS,
            return_train_score=True,
            error_score="raise",
            verbose=1,
        )

        start = time.perf_counter()

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            search.fit(X_train, y_train)

        fit_seconds = (
            time.perf_counter() - start
        )

        for warning in captured:

            warning_records.append({
                "Outer_Fold": outer_fold,
                "Category": warning.category.__name__,
                "Message": str(warning.message),
            })

        results = search.cv_results_

        best_pipeline = search.best_estimator_

        selected_parameters = extract_parameters(
            search.best_params_
        )

        for index, parameters in enumerate(
            results["params"]
        ):

            row = {
                "Outer_Fold": outer_fold,
                "Candidate_ID": index + 1,

                "Is_Original_Configuration":
                    index == 0,

                **extract_parameters(parameters),

                "Mean_Inner_MAE_INR":
                    -results["mean_test_MAE"][index],

                "SD_Inner_MAE_INR":
                    results["std_test_MAE"][index],

                "Mean_Inner_RMSE_INR":
                    -results["mean_test_RMSE"][index],

                "Mean_Inner_R2":
                    results["mean_test_R2"][index],

                "Mean_Training_MAE_INR":
                    -results["mean_train_MAE"][index],

                "Mean_Fit_Time_Seconds":
                    results["mean_fit_time"][index],

                "Inner_Rank":
                    results["rank_test_MAE"][index],

                "Selected":
                    index == search.best_index_,
            }

            for inner_fold in range(INNER_FOLDS):

                row[
                    f"Inner_Fold_{inner_fold + 1}_MAE"
                ] = -results[
                    f"split{inner_fold}_test_MAE"
                ][index]

            search_records.append(row)

        prediction_start = time.perf_counter()

        predictions = best_pipeline.predict(
            X_validation
        )

        prediction_seconds = (
            time.perf_counter() - prediction_start
        )

        training_predictions = best_pipeline.predict(
            X_train
        )

        assert np.isfinite(predictions).all()

        assert np.all(predictions > 0)

        metrics = calculate_metrics(
            y_validation,
            predictions,
        )

        training_metrics = calculate_metrics(
            y_train,
            training_predictions,
        )

        preprocessor = best_pipeline.named_steps[
            "preprocessor"
        ]

        target_model = best_pipeline.named_steps[
            "model"
        ]

        fitted_model = target_model.regressor_

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        original_inner_mae = (
            -results["mean_test_MAE"][0]
        )

        selected_inner_mae = -search.best_score_

        fold_records.append({
            "Experiment": EXPERIMENT_ID,
            "Model_ID": MODEL_ID,
            "Outer_Fold": outer_fold,
            "Training_Records": len(train_index),
            "Validation_Records": len(validation_index),
            "Encoded_Features": len(feature_names),

            **selected_parameters,
            **metrics,

            "Training_MAE_INR":
                training_metrics["MAE_INR"],

            "Training_R2":
                training_metrics["R2"],

            "MAE_Generalization_Gap_INR":
                metrics["MAE_INR"]
                - training_metrics["MAE_INR"],

            "Fit_Time_Seconds": fit_seconds,

            "Prediction_Time_Seconds":
                prediction_seconds,

            "Fitted_Trees":
                fitted_model.n_estimators_,
        })

        parameter_records.append({
            "Outer_Fold": outer_fold,
            "Selected_Candidate_ID":
                search.best_index_ + 1,

            **selected_parameters,

            "Original_Inner_MAE_INR":
                original_inner_mae,

            "Selected_Inner_MAE_INR":
                selected_inner_mae,

            "Inner_MAE_Reduction_INR":
                original_inner_mae
                - selected_inner_mae,

            "Outer_MAE_INR":
                metrics["MAE_INR"],

            "Outer_RMSE_INR":
                metrics["RMSE_INR"],

            "Outer_R2":
                metrics["R2"],
        })

        for position, actual, predicted in zip(
            validation_index,
            y_validation.to_numpy(),
            predictions,
        ):

            residual = actual - predicted

            prediction_records.append({
                "Training_Row_Index": position,
                "Model_ID": MODEL_ID,
                "Fold": outer_fold,
                "Actual_Price_INR": actual,
                "Predicted_Price_INR": predicted,
                "Residual_INR": residual,
                "Absolute_Error_INR": abs(residual),
                "Percentage_Error":
                    abs(residual) / actual * 100,
            })

        oof_counts[validation_index] += 1

        for feature, importance in zip(
            feature_names,
            fitted_model.feature_importances_,
        ):

            importance_records.append({
                "Outer_Fold": outer_fold,
                "Encoded_Feature": feature,
                "Importance": importance,
            })

        # ----------------------------------------------------
        # Diagnostic learning curves.
        # Outer validation curves are not used for selection.
        # ----------------------------------------------------

        transformed_train = preprocessor.transform(
            X_train
        )

        transformed_validation = (
            preprocessor.transform(X_validation)
        )

        train_stages = fitted_model.staged_predict(
            transformed_train
        )

        validation_stages = (
            fitted_model.staged_predict(
                transformed_validation
            )
        )

        for stage, (
            train_log,
            validation_log,
        ) in enumerate(
            zip(train_stages, validation_stages),
            start=1,
        ):

            train_price = np.exp(train_log)

            validation_price = np.exp(validation_log)

            train_mae = np.mean(
                np.abs(
                    y_train.to_numpy()
                    - train_price
                )
            )

            validation_mae = np.mean(
                np.abs(
                    y_validation.to_numpy()
                    - validation_price
                )
            )

            learning_records.append({
                "Outer_Fold": outer_fold,
                "Stage": stage,
                "Training_MAE_INR": train_mae,
                "Validation_MAE_INR": validation_mae,
                "Diagnostic_Only": True,
            })

        assert np.allclose(
            validation_price,
            predictions,
        )

        print("\nSelected parameters:")

        print(selected_parameters)

        print(
            f"Original inner MAE: "
            f"INR {original_inner_mae:,.2f}"
        )

        print(
            f"Selected inner MAE: "
            f"INR {selected_inner_mae:,.2f}"
        )

        print(
            f"Outer validation MAE: "
            f"INR {metrics['MAE_INR']:,.2f}"
        )

        print(
            f"Outer validation R2: "
            f"{metrics['R2']:.6f}"
        )

        print(
            f"Search runtime: "
            f"{fit_seconds:.2f} seconds"
        )

        # Save completed folds during execution.

        save_csv(
            pd.DataFrame(fold_records),
            "progress_fold_results.csv",
        )

        save_csv(
            pd.DataFrame(search_records),
            "progress_search_results.csv",
        )

    assert np.all(oof_counts == 1)

    predictions = pd.DataFrame(
        prediction_records
    ).sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    return {
        "folds": pd.DataFrame(fold_records),
        "predictions": predictions,
        "search": pd.DataFrame(search_records),
        "parameters": pd.DataFrame(parameter_records),
        "importance": pd.DataFrame(importance_records),
        "learning": pd.DataFrame(learning_records),
        "audit": pd.concat(
            audit_frames,
            ignore_index=True,
        ),
        "warnings": pd.DataFrame(
            warning_records,
            columns=[
                "Outer_Fold",
                "Category",
                "Message",
            ],
        ),
    }


# ============================================================
# 8. PERFORMANCE SUMMARIZATION
# ============================================================

def summarize_predictions(data):

    actual = data["Actual_Price_INR"].to_numpy()

    predicted = data["Predicted_Price_INR"].to_numpy()

    pooled = calculate_metrics(actual, predicted)

    fold_metrics = []

    for fold, group in data.groupby("Fold"):

        fold_metrics.append(
            calculate_metrics(
                group["Actual_Price_INR"],
                group["Predicted_Price_INR"],
            )
        )

    folds = pd.DataFrame(fold_metrics)

    premium = data[
        data["Actual_Price_INR"] >= 2000000
    ]

    return {
        "Model_ID": data["Model_ID"].iloc[0],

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

        "Mean_Error_INR":
            pooled["Mean_Error_INR"],

        "Absolute_Mean_Bias_INR":
            abs(pooled["Mean_Error_INR"]),

        "Median_AE_INR":
            pooled["Median_AE_INR"],

        "Within_20_Percent":
            data["Percentage_Error"]
            .le(20).mean() * 100,

        "Severe_Error_Percentage":
            data["Percentage_Error"]
            .gt(50).mean() * 100,

        "Premium_Records": len(premium),

        "Premium_MAE_INR":
            premium["Absolute_Error_INR"].mean(),

        "Premium_Mean_Error_INR":
            -premium["Residual_INR"].mean(),

        "Negative_Predictions":
            pooled["Negative_Predictions"],

        "Zero_Predictions":
            pooled["Zero_Predictions"],
    }


# ============================================================
# 9. CANDIDATE PERFORMANCE ANALYSIS
# ============================================================

def summarize_candidates(search):

    parameter_columns = list(
        ORIGINAL_PARAMETERS.keys()
    )

    summary = search.groupby(
        ["Candidate_ID"] + parameter_columns,
        as_index=False,
    ).agg(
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
            "Mean_Training_MAE_INR",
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

    summary = summary.sort_values(
        "Mean_Inner_MAE_INR"
    ).reset_index(drop=True)

    summary.insert(
        0,
        "Rank",
        np.arange(1, len(summary) + 1),
    )

    return summary


def analyze_parameter_effects(search):

    records = []

    for parameter in PARAMETER_SPACE:

        for value, group in search.groupby(parameter):

            records.append({
                "Hyperparameter": parameter,
                "Value": value,
                "Evaluations": len(group),
                "Mean_Inner_MAE_INR":
                    group["Mean_Inner_MAE_INR"].mean(),
                "Best_Inner_MAE_INR":
                    group["Mean_Inner_MAE_INR"].min(),
                "Times_Selected":
                    group["Selected"].sum(),
            })

    return pd.DataFrame(records)


# ============================================================
# 10. PAIRED BENCHMARK COMPARISON
# ============================================================

def compare_predictions(tuned, reference):

    assert np.array_equal(
        tuned["Training_Row_Index"],
        reference["Training_Row_Index"],
    )

    assert np.array_equal(
        tuned["Actual_Price_INR"],
        reference["Actual_Price_INR"],
    )

    assert np.array_equal(
        tuned["Fold"],
        reference["Fold"],
    )

    reference_id = reference["Model_ID"].iloc[0]

    paired = tuned[[
        "Training_Row_Index",
        "Fold",
        "Actual_Price_INR",
    ]].copy()

    paired["Reference_Model"] = reference_id

    paired["Reference_Prediction_INR"] = (
        reference["Predicted_Price_INR"]
    )

    paired["Tuned_Prediction_INR"] = (
        tuned["Predicted_Price_INR"]
    )

    paired["Reference_AE_INR"] = (
        reference["Absolute_Error_INR"]
    )

    paired["Tuned_AE_INR"] = (
        tuned["Absolute_Error_INR"]
    )

    paired["AE_Reduction_INR"] = (
        paired["Reference_AE_INR"]
        - paired["Tuned_AE_INR"]
    )

    folds = paired.groupby(
        "Fold",
        as_index=False,
    ).agg(
        Reference_MAE_INR=(
            "Reference_AE_INR",
            "mean",
        ),
        Tuned_MAE_INR=(
            "Tuned_AE_INR",
            "mean",
        ),
    )

    folds["Reference_Model"] = reference_id

    folds["MAE_Reduction_INR"] = (
        folds["Reference_MAE_INR"]
        - folds["Tuned_MAE_INR"]
    )

    folds["MAE_Improvement_Percentage"] = (
        folds["MAE_Reduction_INR"]
        / folds["Reference_MAE_INR"]
        * 100
    )

    folds["Improved"] = (
        folds["MAE_Reduction_INR"] > 1e-5
    )

    return paired, folds


def compare_metrics(tuned, reference):

    directions = {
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

    records = []

    for metric, direction in directions.items():

        original = reference[metric]

        optimized = tuned[metric]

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
                atol=1e-8,
            )
            else (
                "Improved"
                if improvement > 0
                else "Worse"
            )
        )

        records.append({
            "Metric": metric,
            "Reference_Model": reference["Model_ID"],
            "Reference_Value": original,
            "Tuned_Value": optimized,
            "Improvement": improvement,
            "Status": status,
        })

    return pd.DataFrame(records)


# ============================================================
# 11. PRICE SEGMENT ANALYSIS
# ============================================================

def analyze_price_segments(prediction_frames):

    records = []

    for data in prediction_frames:

        working = data.copy()

        working["Price_Segment"] = pd.cut(
            working["Actual_Price_INR"],
            bins=PRICE_BINS,
            labels=PRICE_LABELS,
            right=False,
        )

        for segment, group in working.groupby(
            "Price_Segment",
            observed=True,
        ):

            records.append({
                "Model_ID":
                    group["Model_ID"].iloc[0],

                "Price_Segment": str(segment),

                "Records": len(group),

                "MAE_INR":
                    group["Absolute_Error_INR"].mean(),

                "MAPE_Percentage":
                    group["Percentage_Error"].mean(),

                "Mean_Error_INR":
                    -group["Residual_INR"].mean(),

                "Within_20_Percent":
                    group["Percentage_Error"]
                    .le(20).mean() * 100,
            })

    return pd.DataFrame(records)


# ============================================================
# 12. FEATURE IMPORTANCE STABILITY
# ============================================================

def summarize_importance(importance):

    matrix = importance.pivot(
        index="Encoded_Feature",
        columns="Outer_Fold",
        values="Importance",
    )

    presence = matrix.notna().sum(axis=1)

    # Absent encoded features receive zero importance
    # for the cross-fold aggregate.

    matrix = matrix.fillna(0)

    summary = pd.DataFrame({
        "Encoded_Feature": matrix.index,
        "Mean_Importance": matrix.mean(axis=1).values,
        "SD_Importance": matrix.std(axis=1).values,
        "Folds_Present": presence.values,
    })

    summary["Mean_Importance_Percentage"] = (
        summary["Mean_Importance"] * 100
    )

    return summary.sort_values(
        "Mean_Importance",
        ascending=False,
    ).reset_index(drop=True)


def group_feature_importance(summary):

    groups = [
        "brand_model",
        "seller_type",
        "transmission",
        "owner",
        "brand",
        "fuel",
    ]

    def identify(feature):

        name = feature.split("__", 1)[-1]

        for group in groups:

            if (
                name == group
                or name.startswith(group + "_")
            ):

                return group

        return name

    result = summary.copy()

    result["Feature_Group"] = (
        result["Encoded_Feature"].map(identify)
    )

    return result.groupby(
        "Feature_Group",
        as_index=False,
    ).agg(
        Importance_Percentage=(
            "Mean_Importance_Percentage",
            "sum",
        )
    ).sort_values(
        "Importance_Percentage",
        ascending=False,
    )


# ============================================================
# 13. EXPLORATORY ENSEMBLE ANALYSIS
# ============================================================

def analyze_ensembles(
    ridge,
    rf,
    gb,
):

    frames = {
        "Ridge": ridge,
        "Random_Forest": rf,
        "Gradient_Boosting": gb,
    }

    residuals = pd.DataFrame({
        name: data["Residual_INR"].to_numpy()

        for name, data in frames.items()
    })

    correlations = residuals.corr()

    configurations = [
        (
            "Ridge_RF_Equal",
            {"Ridge": 0.5, "Random_Forest": 0.5},
        ),
        (
            "Ridge_GB_Equal",
            {"Ridge": 0.5, "Gradient_Boosting": 0.5},
        ),
        (
            "RF_GB_Equal",
            {
                "Random_Forest": 0.5,
                "Gradient_Boosting": 0.5,
            },
        ),
        (
            "Ridge_RF_GB_Equal",
            {
                "Ridge": 1 / 3,
                "Random_Forest": 1 / 3,
                "Gradient_Boosting": 1 / 3,
            },
        ),
    ]

    summaries = []

    prediction_frames = []

    for name, weights in configurations:

        assert np.isclose(
            sum(weights.values()),
            1.0,
        )

        predicted = np.zeros(len(ridge))

        for model, weight in weights.items():

            predicted += (
                frames[model]["Predicted_Price_INR"]
                .to_numpy()
                * weight
            )

        blend = ridge[[
            "Training_Row_Index",
            "Fold",
            "Actual_Price_INR",
        ]].copy()

        blend["Model_ID"] = name

        blend["Predicted_Price_INR"] = predicted

        blend["Residual_INR"] = (
            blend["Actual_Price_INR"]
            - predicted
        )

        blend["Absolute_Error_INR"] = (
            blend["Residual_INR"].abs()
        )

        blend["Percentage_Error"] = (
            blend["Absolute_Error_INR"]
            / blend["Actual_Price_INR"]
            * 100
        )

        summary = summarize_predictions(blend)

        summary["Ridge_Weight"] = (
            weights.get("Ridge", 0)
        )

        summary["RF_Weight"] = (
            weights.get("Random_Forest", 0)
        )

        summary["GB_Weight"] = (
            weights.get("Gradient_Boosting", 0)
        )

        summary["Exploratory_Only"] = True

        summary["Weights_Optimized"] = False

        summaries.append(summary)

        prediction_frames.append(blend)

    return (
        pd.DataFrame(summaries).sort_values(
            "Mean_MAE_INR"
        ),
        correlations,
        pd.concat(
            prediction_frames,
            ignore_index=True,
        ),
    )


# ============================================================
# 14. LEARNING CURVE DIAGNOSTICS
# ============================================================

def analyze_learning_curves(learning):

    records = []

    for fold, group in learning.groupby(
        "Outer_Fold"
    ):

        best = group.loc[
            group["Validation_MAE_INR"].idxmin()
        ]

        final = group.iloc[-1]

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

            "Used_For_Model_Selection": False,
        })

    return pd.DataFrame(records)


# ============================================================
# 15. RESEARCH VISUALIZATIONS
# ============================================================

def create_figures(
    results,
    candidates,
    comparison,
    paired_folds,
    segments,
    importance,
    grouped_importance,
    ensembles,
    correlations,
    references,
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

    # Figure 1: candidate ranking

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.barplot(
        data=candidates,
        x="Mean_Inner_MAE_INR",
        y="Candidate_ID",
        order=candidates["Candidate_ID"].tolist(),
        orient="h",
        ax=ax,
    )

    ax.set_title("Hyperparameter Candidate Ranking")

    save(fig, "01_candidate_ranking.png")

    # Figure 2: candidate heatmap

    matrix = results["search"].pivot(
        index="Candidate_ID",
        columns="Outer_Fold",
        values="Mean_Inner_MAE_INR",
    )

    fig, ax = plt.subplots(figsize=(10, 12))

    sns.heatmap(
        matrix / 1000,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
    )

    ax.set_title("Inner MAE (Thousands of INR)")

    save(fig, "02_candidate_heatmap.png")

    # Figure 3: model MAE

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=comparison,
        x="Mean_MAE_INR",
        y="Model_ID",
        ax=ax,
    )

    ax.set_title("Individual Model MAE Comparison")

    save(fig, "03_model_mae.png")

    # Figure 4: model RMSE

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=comparison,
        x="Mean_RMSE_INR",
        y="Model_ID",
        ax=ax,
    )

    ax.set_title("Individual Model RMSE Comparison")

    save(fig, "04_model_rmse.png")

    # Figure 5: model R2

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=comparison,
        x="Mean_R2",
        y="Model_ID",
        ax=ax,
    )

    ax.set_title("Mean Cross-Validation R2")

    save(fig, "05_model_r2.png")

    # Figure 6: paired folds

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=paired_folds,
        x="Fold",
        y="MAE_Improvement_Percentage",
        hue="Reference_Model",
        ax=ax,
    )

    ax.axhline(0, linestyle="--")

    ax.set_title("Paired Fold MAE Improvement")

    save(fig, "06_paired_fold_improvement.png")

    # Figure 7: generalization

    fig, ax = plt.subplots(figsize=(10, 6))

    results["folds"].set_index(
        "Outer_Fold"
    )[[
        "Training_MAE_INR",
        "MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_title("Training and Validation MAE")

    save(fig, "07_generalization_gap.png")

    # Figure 8: learning curves

    fig, ax = plt.subplots(figsize=(12, 7))

    for fold, group in results["learning"].groupby(
        "Outer_Fold"
    ):

        ax.plot(
            group["Stage"],
            group["Validation_MAE_INR"],
            label=f"Outer Fold {fold}",
        )

    ax.set_xlabel("Boosting Stage")

    ax.set_ylabel("Validation MAE (INR)")

    ax.set_title("Diagnostic Outer Learning Curves")

    ax.legend()

    save(fig, "08_learning_curves.png")

    # Figure 9: encoded feature importance

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.barplot(
        data=importance.head(20),
        x="Mean_Importance_Percentage",
        y="Encoded_Feature",
        ax=ax,
    )

    ax.set_title("Top Encoded Feature Importances")

    save(fig, "09_encoded_feature_importance.png")

    # Figure 10: grouped feature importance

    fig, ax = plt.subplots(figsize=(11, 8))

    sns.barplot(
        data=grouped_importance.head(20),
        x="Importance_Percentage",
        y="Feature_Group",
        ax=ax,
    )

    ax.set_title("Grouped Feature Importance")

    save(fig, "10_grouped_feature_importance.png")

    # Figure 11: price segments

    fig, ax = plt.subplots(figsize=(14, 7))

    sns.barplot(
        data=segments,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID",
        order=PRICE_LABELS,
        ax=ax,
    )

    ax.tick_params(axis="x", rotation=20)

    ax.set_title("Price Segment MAE Comparison")

    save(fig, "11_price_segment_mae.png")

    # Figure 12: actual versus predicted

    predictions = results["predictions"]

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        predictions["Actual_Price_INR"],
        predictions["Predicted_Price_INR"],
        s=12,
        alpha=0.35,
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

    ax.set_title("Optimized GB Predictions")

    save(fig, "12_actual_vs_predicted.png")

    # Figure 13: residual distributions

    fig, ax = plt.subplots(figsize=(11, 6))

    for data in [
        references[0],
        predictions,
    ]:

        sns.histplot(
            data["Residual_INR"],
            bins=70,
            element="step",
            fill=False,
            label=data["Model_ID"].iloc[0],
            ax=ax,
        )

    ax.axvline(0, linestyle="--")

    ax.legend()

    ax.set_title("Original and Tuned GB Residuals")

    save(fig, "13_residual_comparison.png")

    # Figure 14: residual correlations

    fig, ax = plt.subplots(figsize=(8, 7))

    sns.heatmap(
        correlations,
        annot=True,
        fmt=".3f",
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        ax=ax,
    )

    ax.set_title("Model Residual Correlation")

    save(fig, "14_residual_correlation.png")

    # Figure 15: ensemble comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=ensembles,
        x="Mean_MAE_INR",
        y="Model_ID",
        ax=ax,
    )

    ax.set_title("Exploratory Equal-Weight Ensembles")

    save(fig, "15_ensemble_comparison.png")

    # Figure 16: prediction reliability

    fig, ax = plt.subplots(figsize=(11, 6))

    thresholds = np.arange(0, 101, 5)

    for data in references + [predictions]:

        reliability = [
            data["Percentage_Error"]
            .le(threshold).mean() * 100

            for threshold in thresholds
        ]

        ax.plot(
            thresholds,
            reliability,
            label=data["Model_ID"].iloc[0],
        )

    ax.set_xlabel("Percentage Error Threshold")

    ax.set_ylabel("Vehicles Within Threshold (%)")

    ax.set_title("Prediction Reliability")

    ax.legend()

    save(fig, "16_prediction_reliability.png")

    return generated


# ============================================================
# 16. EXPERIMENT VALIDATION
# ============================================================

def validate_results(
    dataset,
    original_dataset,
    y,
    outer_splits,
    results,
    candidate_table,
    candidate_summary,
    comparison,
    paired_folds,
    segments,
    importance,
    grouped_importance,
    ensembles,
    correlations,
    ensemble_predictions,
    learning_diagnostics,
    integrity,
    manifest_before,
    manifest_after,
):

    checks = []

    def check(name, passed):

        checks.append({
            "Test": name,
            "Passed": bool(passed),
        })

    predictions = results["predictions"]

    search = results["search"]

    folds = results["folds"]

    parameters = results["parameters"]

    expected_folds = np.zeros(
        len(dataset),
        dtype=int,
    )

    for fold, (_, validation_index) in enumerate(
        outer_splits,
        start=1,
    ):

        expected_folds[validation_index] = fold

    check(
        "Training records",
        len(dataset) == 5540,
    )

    check(
        "Training dataset unchanged",
        dataset.equals(original_dataset),
    )

    check(
        "Previous source integrity",
        integrity["Passed"].all(),
    )

    check(
        "Current source files unchanged",
        manifest_before.equals(manifest_after),
    )

    check(
        "Expected candidate count",
        len(candidate_table) == N_CANDIDATES,
    )

    check(
        "Unique candidate IDs",
        candidate_table["Candidate_ID"].is_unique,
    )

    check(
        "Original candidate included",
        candidate_table[
            "Is_Original_Configuration"
        ].sum() == 1,
    )

    check(
        "Expected outer folds",
        len(folds) == CV_FOLDS,
    )

    check(
        "Expected inner audits",
        len(results["audit"])
        == CV_FOLDS * INNER_FOLDS,
    )

    check(
        "Inner and outer fold isolation",
        results["audit"]["Passed"].all(),
    )

    check(
        "Expected search records",
        len(search) == CV_FOLDS * N_CANDIDATES,
    )

    check(
        "Complete candidates per outer fold",
        search.groupby("Outer_Fold")[
            "Candidate_ID"
        ].nunique().eq(N_CANDIDATES).all(),
    )

    check(
        "One selected candidate per fold",
        search.groupby("Outer_Fold")[
            "Selected"
        ].sum().eq(1).all(),
    )

    check(
        "Original configuration in every fold",
        search.groupby("Outer_Fold")[
            "Is_Original_Configuration"
        ].sum().eq(1).all(),
    )

    check(
        "Inner MAE not worse than original candidate",
        parameters["Inner_MAE_Reduction_INR"]
        .ge(-1e-5).all(),
    )

    check(
        "Candidate summary complete",
        len(candidate_summary) == N_CANDIDATES,
    )

    check(
        "Candidate selection frequency complete",
        candidate_summary["Times_Selected"].sum()
        == CV_FOLDS,
    )

    check(
        "Complete OOF predictions",
        len(predictions) == len(dataset),
    )

    check(
        "Unique OOF positions",
        predictions["Training_Row_Index"].is_unique,
    )

    check(
        "OOF row alignment",
        np.array_equal(
            predictions["Training_Row_Index"],
            np.arange(len(dataset)),
        ),
    )

    check(
        "Actual prices match",
        np.array_equal(
            predictions["Actual_Price_INR"],
            y.to_numpy(),
        ),
    )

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
        "Pooled and mean fold MAE agreement",
        np.isclose(
            folds["MAE_INR"].mean(),
            predictions["Absolute_Error_INR"].mean(),
        ),
    )

    check(
        "Four individual models compared",
        len(comparison) == 4
        and comparison["Model_ID"].is_unique,
    )

    check(
        "Paired fold comparison coverage",
        len(paired_folds) == CV_FOLDS * 3,
    )

    check(
        "Complete price segment coverage",
        segments.groupby("Model_ID")[
            "Records"
        ].sum().eq(len(dataset)).all()
        and segments["Model_ID"].nunique() == 4,
    )

    check(
        "Finite feature importances",
        np.isfinite(
            importance["Mean_Importance"]
        ).all(),
    )

    check(
        "Nonnegative feature importances",
        importance["Mean_Importance"].ge(0).all(),
    )

    check(
        "Feature importance normalization",
        np.isclose(
            importance["Mean_Importance"].sum(),
            1.0,
        ),
    )

    check(
        "Grouped importance normalization",
        np.isclose(
            grouped_importance[
                "Importance_Percentage"
            ].sum(),
            100,
        ),
    )

    check(
        "Learning stage coverage",
        len(results["learning"])
        == folds["Fitted_Trees"].sum(),
    )

    check(
        "Expected fitted tree counts",
        np.array_equal(
            folds["Fitted_Trees"],
            folds["n_estimators"],
        ),
    )

    check(
        "Learning curves diagnostic only",
        not learning_diagnostics[
            "Used_For_Model_Selection"
        ].any(),
    )

    check(
        "Four exploratory ensembles",
        len(ensembles) == 4,
    )

    check(
        "Complete ensemble predictions",
        len(ensemble_predictions)
        == len(dataset) * 4,
    )

    check(
        "Ensemble weights sum to one",
        np.allclose(
            ensembles[[
                "Ridge_Weight",
                "RF_Weight",
                "GB_Weight",
            ]].sum(axis=1),
            1,
        ),
    )

    check(
        "No ensemble weight optimization",
        not ensembles["Weights_Optimized"].any(),
    )

    check(
        "Finite residual correlations",
        np.isfinite(
            correlations.to_numpy()
        ).all(),
    )

    check(
        "Previous equal-weight blend reproduced",
        np.isclose(
            ensembles.loc[
                ensembles["Model_ID"]
                == "Ridge_RF_Equal",
                "Mean_MAE_INR",
            ].iloc[0],
            72941.20235996082,
            rtol=1e-8,
        ),
    )

    validation = pd.DataFrame(checks)

    save_csv(
        validation,
        "optimization_validation.csv",
    )

    assert validation["Passed"].all(), (
        "Optimization validation failed."
    )

    return validation


# ============================================================
# 17. RESEARCH REPORT
# ============================================================

def generate_research_report(
    tuned,
    original,
    ridge,
    rf,
    parameters,
    ensembles,
    validation,
):

    improvement = (
        original["Mean_MAE_INR"]
        - tuned["Mean_MAE_INR"]
    ) / original["Mean_MAE_INR"] * 100

    lines = [
        "# Gradient Boosting Optimization",
        "",
        "## Phase 7.1C",
        "",
        "## Methodology",
        "",
        "- Feature configuration: F5",
        "- Target transformation: natural logarithm",
        "- Fixed sampled candidates: 24",
        "- Original configuration included: Yes",
        "- Total candidates: 25",
        "- Outer folds: 5",
        "- Inner folds: 3",
        "- Total model fits: 380",
        "- Primary metric: MAE in INR",
        "",
        "## Individual Model Results",
        "",
        f"- Original GB MAE: INR "
        f"{original['Mean_MAE_INR']:,.2f}",

        f"- Tuned GB MAE: INR "
        f"{tuned['Mean_MAE_INR']:,.2f}",

        f"- MAE improvement: {improvement:.4f}%",

        f"- Tuned GB RMSE: INR "
        f"{tuned['Mean_RMSE_INR']:,.2f}",

        f"- Tuned GB mean R2: "
        f"{tuned['Mean_R2']:.6f}",

        f"- Tuned Ridge MAE: INR "
        f"{ridge['Mean_MAE_INR']:,.2f}",

        f"- Tuned RF MAE: INR "
        f"{rf['Mean_MAE_INR']:,.2f}",

        "",
        "## Selected Hyperparameters",
        "",
    ]

    for row in parameters.itertuples(index=False):

        lines.append(
            f"- Fold {row.Outer_Fold}: "
            f"trees={row.n_estimators}, "
            f"learning_rate={row.learning_rate}, "
            f"depth={row.max_depth}, "
            f"min_samples_leaf={row.min_samples_leaf}, "
            f"subsample={row.subsample}, "
            f"MAE=INR {row.Outer_MAE_INR:,.2f}"
        )

    lines.extend([
        "",
        "## Exploratory Ensemble Results",
        "",
    ])

    for row in ensembles.itertuples(index=False):

        lines.append(
            f"- {row.Model_ID}: "
            f"MAE=INR {row.Mean_MAE_INR:,.2f}"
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
        "- Candidate selection is not exhaustive.",
        "- Earlier experiments informed model "
        "and feature configuration selection.",
        "- Outer validation curves are diagnostic.",
        "- Hyperparameter marginal effects are "
        "descriptive and potentially confounded.",
        "- Impurity importance is not causal.",
        "- Equal-weight ensembles are exploratory.",
        "- Final production model not selected.",
        "- Reserved test evaluation not performed.",
    ])

    (
        REPORT_DIR
        / "GRADIENT_BOOSTING_OPTIMIZATION_REPORT.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 18. MAIN EXPERIMENT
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
        "PHASE 7.1C: GRADIENT BOOSTING OPTIMIZATION"
    )

    print("=" * 75)

    integrity = verify_previous_manifest()

    manifest_before = capture_source_manifest()

    save_csv(
        manifest_before,
        "optimization_source_manifest.csv",
    )

    dataset = load_training_data()

    original_dataset = dataset.copy(deep=True)

    X, y = prepare_xy(
        dataset,
        FEATURE_CONFIGURATION,
    )

    outer_splits = get_verified_cv_splits(X, y)

    original_predictions = load_reference_predictions(
        ORIGINAL_DIR
        / "gradient_boosting_oof_predictions.csv",
        ORIGINAL_MODEL_ID,
        dataset,
        outer_splits,
        filter_original=True,
    )

    ridge_predictions = load_reference_predictions(
        RIDGE_DIR
        / "optimized_oof_predictions.csv",
        RIDGE_MODEL_ID,
        dataset,
        outer_splits,
    )

    rf_predictions = load_reference_predictions(
        RF_DIR
        / "optimized_oof_predictions.csv",
        RF_MODEL_ID,
        dataset,
        outer_splits,
    )

    original = summarize_predictions(
        original_predictions
    )

    ridge = summarize_predictions(
        ridge_predictions
    )

    rf = summarize_predictions(
        rf_predictions
    )

    # Verify expected benchmark reproduction.

    assert np.isclose(
        original["Mean_MAE_INR"],
        85612.64360995017,
        rtol=1e-8,
    )

    assert np.isclose(
        ridge["Mean_MAE_INR"],
        77134.90478663542,
        rtol=1e-8,
    )

    assert np.isclose(
        rf["Mean_MAE_INR"],
        78082.22646279757,
        rtol=1e-8,
    )

    candidates, candidate_table = generate_candidates()

    save_csv(
        candidate_table,
        "search_candidates.csv",
    )

    print(f"Training records: {len(dataset):,}")

    print(f"Input features: {X.shape[1]}")

    print(f"Search candidates: {len(candidates)}")

    print(
        f"Original GB MAE: "
        f"INR {original['Mean_MAE_INR']:,.2f}"
    )

    print(
        f"Optimized Ridge MAE: "
        f"INR {ridge['Mean_MAE_INR']:,.2f}"
    )

    results = run_nested_optimization(
        X,
        y,
        outer_splits,
        candidates,
    )

    tuned = summarize_predictions(
        results["predictions"]
    )

    tuned["Mean_Training_MAE_INR"] = (
        results["folds"]["Training_MAE_INR"].mean()
    )

    tuned["Mean_MAE_Gap_INR"] = (
        results["folds"][
            "MAE_Generalization_Gap_INR"
        ].mean()
    )

    improvement = (
        original["Mean_MAE_INR"]
        - tuned["Mean_MAE_INR"]
    ) / original["Mean_MAE_INR"] * 100

    tuned["MAE_Improvement_Percentage"] = improvement

    comparison = pd.DataFrame([
        original,
        ridge,
        rf,
        tuned,
    ]).sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "Rank",
        np.arange(1, len(comparison) + 1),
    )

    candidate_summary = summarize_candidates(
        results["search"]
    )

    parameter_effects = analyze_parameter_effects(
        results["search"]
    )

    references = [
        original_predictions,
        ridge_predictions,
        rf_predictions,
    ]

    paired_frames = []

    paired_fold_frames = []

    for reference in references:

        paired, paired_folds = compare_predictions(
            results["predictions"],
            reference,
        )

        paired_frames.append(paired)

        paired_fold_frames.append(paired_folds)

    paired = pd.concat(
        paired_frames,
        ignore_index=True,
    )

    paired_folds = pd.concat(
        paired_fold_frames,
        ignore_index=True,
    )

    metric_comparison = pd.concat([
        compare_metrics(tuned, reference)

        for reference in [original, ridge, rf]
    ], ignore_index=True)

    segments = analyze_price_segments(
        references + [results["predictions"]]
    )

    importance = summarize_importance(
        results["importance"]
    )

    grouped_importance = group_feature_importance(
        importance
    )

    (
        ensembles,
        correlations,
        ensemble_predictions,
    ) = analyze_ensembles(
        ridge_predictions,
        rf_predictions,
        results["predictions"],
    )

    learning_diagnostics = analyze_learning_curves(
        results["learning"]
    )

    manifest_after = capture_source_manifest()

    validation = validate_results(
        dataset,
        original_dataset,
        y,
        outer_splits,
        results,
        candidate_table,
        candidate_summary,
        comparison,
        paired_folds,
        segments,
        importance,
        grouped_importance,
        ensembles,
        correlations,
        ensemble_predictions,
        learning_diagnostics,
        integrity,
        manifest_before,
        manifest_after,
    )

    reports = {
        "optimized_model_summary.csv":
            pd.DataFrame([tuned]),

        "optimized_fold_results.csv":
            results["folds"],

        "optimized_oof_predictions.csv":
            results["predictions"],

        "hyperparameter_search_results.csv":
            results["search"],

        "best_parameters_by_fold.csv":
            results["parameters"],

        "candidate_performance_summary.csv":
            candidate_summary,

        "hyperparameter_effects.csv":
            parameter_effects,

        "inner_split_validation.csv":
            results["audit"],

        "training_warnings.csv":
            results["warnings"],

        "individual_model_comparison.csv":
            comparison,

        "benchmark_metric_comparison.csv":
            metric_comparison,

        "paired_prediction_comparison.csv":
            paired,

        "paired_fold_comparison.csv":
            paired_folds,

        "price_segment_comparison.csv":
            segments,

        "fold_feature_importance.csv":
            results["importance"],

        "feature_importance_stability.csv":
            importance,

        "grouped_feature_importance.csv":
            grouped_importance,

        "learning_curve_records.csv":
            results["learning"],

        "learning_curve_diagnostics.csv":
            learning_diagnostics,

        "exploratory_ensemble_analysis.csv":
            ensembles,

        "exploratory_ensemble_predictions.csv":
            ensemble_predictions,
    }

    for filename, dataframe in reports.items():

        save_csv(dataframe, filename)

    correlations.to_csv(
        REPORT_DIR / "residual_correlation.csv"
    )

    figures = create_figures(
        results,
        candidate_summary,
        comparison,
        paired_folds,
        segments,
        importance,
        grouped_importance,
        ensembles,
        correlations,
        references,
    )

    generate_research_report(
        tuned,
        original,
        ridge,
        rf,
        results["parameters"],
        ensembles,
        validation,
    )

    settings = {
        "experiment": EXPERIMENT_ID,
        "model_id": MODEL_ID,
        "feature_configuration": FEATURE_CONFIGURATION,
        "target_mode": TARGET_MODE,
        "parameter_space": PARAMETER_SPACE,
        "original_parameters": ORIGINAL_PARAMETERS,
        "random_sampled_candidates": 24,
        "total_candidates": N_CANDIDATES,
        "outer_folds": CV_FOLDS,
        "inner_folds": INNER_FOLDS,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
        "primary_metric": "MAE_INR",
        "early_stopping": False,
        "final_parameters_frozen": False,
        "final_model_selected": False,
        "ensemble_weights_optimized": False,
        "reserved_test_dataset_accessed": False,
        "production_model_saved": False,
    }

    with open(
        REPORT_DIR / "optimization_settings.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(settings, file, indent=4)

    original_pairs = paired[
        paired["Reference_Model"]
        == ORIGINAL_MODEL_ID
    ]

    original_folds = paired_folds[
        paired_folds["Reference_Model"]
        == ORIGINAL_MODEL_ID
    ]

    original_metrics = metric_comparison[
        metric_comparison["Reference_Model"]
        == ORIGINAL_MODEL_ID
    ]

    best_candidate = candidate_summary.iloc[0]

    best_ensemble = ensembles.iloc[0]

    runtime = time.perf_counter() - start

    summary_records = [
        ("Experiment", EXPERIMENT_ID),
        ("Model", MODEL_ID),
        ("Training Records", len(dataset)),
        ("Input Features", X.shape[1]),
        ("Feature Configuration", FEATURE_CONFIGURATION),
        ("Target Mode", TARGET_MODE),
        ("Search Candidates", N_CANDIDATES),
        ("Outer Folds", CV_FOLDS),
        ("Inner Folds", INNER_FOLDS),

        ("Inner Model Fits",
         CV_FOLDS * INNER_FOLDS * N_CANDIDATES),

        ("Outer Refits", CV_FOLDS),

        ("Total Model Fits",
         CV_FOLDS * (INNER_FOLDS * N_CANDIDATES + 1)),

        ("Search Result Records",
         len(results["search"])),

        ("OOF Predictions",
         len(results["predictions"])),

        ("Previous Source Fingerprints",
         len(integrity)),

        ("Current Source Fingerprints",
         len(manifest_before)),

        ("Best Aggregated Candidate",
         best_candidate["Candidate_ID"]),

        ("Best Aggregated Inner MAE INR",
         best_candidate["Mean_Inner_MAE_INR"]),

        ("Original GB MAE INR",
         original["Mean_MAE_INR"]),

        ("Optimized GB MAE INR",
         tuned["Mean_MAE_INR"]),

        ("Optimized GB RMSE INR",
         tuned["Mean_RMSE_INR"]),

        ("Optimized GB Mean R2",
         tuned["Mean_R2"]),

        ("Optimized GB MAPE Percentage",
         tuned["OOF_MAPE_Percentage"]),

        ("Optimized Premium MAE INR",
         tuned["Premium_MAE_INR"]),

        ("Optimized Mean Error INR",
         tuned["Mean_Error_INR"]),

        ("Within 20 Percent",
         tuned["Within_20_Percent"]),

        ("Severe Error Percentage",
         tuned["Severe_Error_Percentage"]),

        ("Negative Predictions",
         tuned["Negative_Predictions"]),

        ("Training MAE INR",
         tuned["Mean_Training_MAE_INR"]),

        ("Generalization Gap INR",
         tuned["Mean_MAE_Gap_INR"]),

        ("MAE Improvement Percentage",
         improvement),

        ("Beats Original GB",
         tuned["Mean_MAE_INR"]
         < original["Mean_MAE_INR"]),

        ("Beats Optimized Ridge",
         tuned["Mean_MAE_INR"]
         < ridge["Mean_MAE_INR"]),

        ("Beats Optimized Random Forest",
         tuned["Mean_MAE_INR"]
         < rf["Mean_MAE_INR"]),

        ("Outer Folds Improved",
         original_folds["Improved"].sum()),

        ("Vehicles Improved Percentage",
         original_pairs["AE_Reduction_INR"]
         .gt(1e-5).mean() * 100),

        ("Benchmark Metrics Improved",
         original_metrics["Status"]
         .eq("Improved").sum()),

        ("Benchmark Metrics Equal",
         original_metrics["Status"]
         .eq("Equal").sum()),

        ("Benchmark Metrics Worse",
         original_metrics["Status"]
         .eq("Worse").sum()),

        ("Learning Curve Records",
         len(results["learning"])),

        ("Feature Importance Records",
         len(results["importance"])),

        ("Best Exploratory Ensemble",
         best_ensemble["Model_ID"]),

        ("Best Exploratory Ensemble MAE INR",
         best_ensemble["Mean_MAE_INR"]),

        ("Validation Tests Passed",
         validation["Passed"].sum()),

        ("Training Warnings",
         len(results["warnings"])),

        ("Research Figures Generated",
         len(figures)),

        ("Dataset Modified", False),

        ("Previous Reports Modified", False),

        ("Reserved Test Dataset Accessed", False),

        ("Final Model Selected", False),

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

    print("\nTOP 10 HYPERPARAMETER CANDIDATES")

    print(
        candidate_summary.head(10)
        .to_string(index=False)
    )

    print("\nSELECTED PARAMETERS")

    print(
        results["parameters"].to_string(index=False)
    )

    print("\nINDIVIDUAL MODEL COMPARISON")

    print(
        comparison[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2",
        ]].to_string(index=False)
    )

    print("\nEXPLORATORY ENSEMBLE COMPARISON")

    print(
        ensembles[[
            "Model_ID",
            "Mean_MAE_INR",
            "OOF_RMSE_INR",
            "OOF_R2",
        ]].to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")

    print(summary.to_string(index=False))

    print("\nReports saved to:", REPORT_DIR)

    print("\nFigures saved to:", FIGURE_DIR)

    print(
        "\nPHASE 7.1C COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":

    main()
