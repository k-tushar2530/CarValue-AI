"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 7.2C:
LEAKAGE-CONTROLLED STACKING ENSEMBLE REGRESSION

Experiment: E06-C

Objectives:
    1. Reuse verified inner OOF base predictions.
    2. Train five fixed meta-learning algorithms.
    3. Evaluate ten ensemble feature configurations.
    4. Preserve outer cross-validation isolation.
    5. Compare stacking against existing ensembles.
    6. Preserve the reserved test dataset.

No additional base-model training is performed.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import argparse
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    HuberRegressor
)

from sklearn.ensemble import (
    GradientBoostingRegressor
)

from sklearn.preprocessing import (
    StandardScaler
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import optimized_ensemble_consolidation as ec


# ============================================================
# 2. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

WEIGHTED_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "weighted_optimization"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "stacking_optimization"
)

FIGURE_DIR = REPORT_DIR / "figures"

OPTIMIZATION_DIR = (
    ROOT
    / "reports"
    / "optimization"
)

TRAINING_PATH = (
    ROOT
    / "data"
    / "processed"
    / "train_physics_validated_features.csv"
)

EXPECTED_RECORDS = 5540

EXPECTED_OUTER_FOLDS = 5

EXPECTED_INNER_FOLDS = 3

EXPECTED_INNER_RECORDS = 4432

EXPECTED_VALIDATION_RECORDS = 1108

EXPECTED_BASE_MODELS = 8

EXPECTED_CONFIGURATIONS = 10

EXPECTED_META_MODELS = 5

EXPECTED_META_FITS = 250

EXPECTED_STACKING_CANDIDATES = 50

EXPECTED_INNER_PREDICTIONS = 177280

EXPECTED_STACKING_PREDICTIONS = 277000

RANDOM_STATE = 42

PRICE_SCALE = 100000.0

MINIMUM_PRICE = 1.0

PREMIUM_THRESHOLD = 2000000.0

REFERENCE_LEADER = (
    "Ridge_GB_GBRawF2_CBNative_Equal"
)

REFERENCE_MAE = 71305.47147525185

REFERENCE_RMSE = 147223.61381278382

REFERENCE_PREMIUM_MAE = 584278.8815551819

BEST_INDIVIDUAL_MAE = 74244.79012628451

ROW = "Training_Row_Index"

ACTUAL = "Actual_Price_INR"

PREDICTED = "Predicted_Price_INR"


BASE_MODELS = {
    "Ridge": (
        "ridge",
        "Ridge_F6_log_tuned",
        77134.90478663542
    ),

    "RF": (
        "random_forest",
        "Random_Forest_F6_log_tuned",
        78082.22646279757
    ),

    "GB": (
        "gradient_boosting",
        "Gradient_Boosting_F5_log_tuned",
        74244.79012628451
    ),

    "XGB": (
        "xgboost",
        "XGBoost_F5_log_tuned",
        74849.44940207581
    ),

    "LGBM": (
        "lightgbm",
        "LightGBM_F6_log_tuned",
        75445.50137233321
    ),

    "GBRaw": (
        "gradient_boosting_raw_f5",
        "Gradient_Boosting_F5_raw_tuned",
        76528.49544349557
    ),

    "GBRawF2": (
        "gradient_boosting_raw_f2",
        "Gradient_Boosting_F2_raw_tuned",
        77201.11996098685
    ),

    "CBNative": (
        "catboost_native",
        "CatBoost_Native_F6_log_tuned",
        74438.57337923945
    )
}


META_MODEL_NAMES = [
    "Linear",
    "Ridge",
    "PositiveLinear",
    "Huber",
    "GradientBoosting"
]


PRICE_SEGMENTS = [
    "Below 2 Lakh",
    "2-5 Lakh",
    "5-10 Lakh",
    "10-20 Lakh",
    "20 Lakh and Above"
]


VALIDATION_RECORDS = []


# ============================================================
# 3. VALIDATION UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def check(name, condition):

    passed = bool(condition)

    VALIDATION_RECORDS.append({
        "Test": name,
        "Passed": passed
    })

    if not passed:

        raise RuntimeError(
            f"Validation failed: {name}"
        )


def save_csv(frame, filename):

    frame.to_csv(
        REPORT_DIR / filename,
        index=False
    )


def save_json(content, filename):

    path = REPORT_DIR / filename

    with path.open(
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            content,
            handle,
            indent=2,
            allow_nan=False
        )


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def fingerprints(paths):

    return {
        str(path.relative_to(ROOT)): (
            sha256_file(path)
        )
        for path in sorted(
            set(paths)
        )
    }


def csv_validation_passed(path):

    frame = pd.read_csv(path)

    require(
        "Passed" in frame.columns,
        f"Missing Passed column: {path}"
    )

    values = (
        frame["Passed"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return (
        len(frame) > 0
        and values.eq("true").all()
    )


def numeric_integers(values, description):

    array = pd.to_numeric(
        values,
        errors="raise"
    ).to_numpy(dtype=float)

    require(
        np.isfinite(array).all(),
        f"Non-finite values: {description}"
    )

    require(
        np.equal(array, np.floor(array)).all(),
        f"Non-integer values: {description}"
    )

    return array.astype(int)


def close_values(a, b, atol=0.01):

    return np.allclose(
        a,
        b,
        atol=atol,
        rtol=1e-10
    )


# ============================================================
# 4. SOURCE FILE DISCOVERY
# ============================================================

def locate_base_oof(directory):

    candidates = [
        directory / "optimized_oof_predictions.csv",
        directory / "tuned_oof_predictions.csv",
        directory / "ridge_oof_predictions.csv"
    ]

    for path in candidates:

        if path.exists():

            return path

    raise FileNotFoundError(
        f"Base OOF source missing: {directory}"
    )


def collect_sources():

    base_sources = {}

    for alias, specification in BASE_MODELS.items():

        directory = (
            OPTIMIZATION_DIR
            / specification[0]
        )

        base_sources[alias] = (
            locate_base_oof(directory)
        )

    paths = [
        TRAINING_PATH,

        Path(__file__).resolve(),

        ROOT
        / "src"
        / "optimized_ensemble_consolidation.py",

        ROOT
        / "src"
        / "weighted_ensemble_optimization.py",

        ROOT
        / "src"
        / "weighted_ensemble_recovery.py",

        ROOT
        / "src"
        / "preprocessing_pipeline.py",

        WEIGHTED_DIR
        / "weighted_experiment_summary.csv",

        WEIGHTED_DIR
        / "weighted_validation.csv",

        WEIGHTED_DIR
        / "weighted_recovery_validation.csv",

        WEIGHTED_DIR
        / "weighted_recovery_manifest.json",

        WEIGHTED_DIR
        / "prediction_recovery_records.csv",

        WEIGHTED_DIR
        / "prediction_recovery_split_audit.csv",

        WEIGHTED_DIR
        / "weighted_model_ranking.csv",

        WEIGHTED_DIR
        / "weighted_oof_predictions.csv",

        WEIGHTED_DIR
        / "base_inner_oof_predictions.csv"
    ]

    paths.extend(
        base_sources.values()
    )

    # Preserve all completed base-model checkpoints.

    checkpoint_paths = sorted(
        (
            WEIGHTED_DIR / "checkpoints"
        ).glob("*.json")
    )

    check(
        "Forty completed base-model checkpoints available",
        len(checkpoint_paths) == 40
    )

    paths.extend(
        checkpoint_paths
    )

    # Include existing experiment design files.

    experiment_dir = (
        ROOT
        / "reports"
        / "experiments"
    )

    if experiment_dir.exists():

        paths.extend(
            experiment_dir.glob("*.csv")
        )

        paths.extend(
            experiment_dir.glob("*.json")
        )

    for path in paths:

        require(
            path.exists(),
            f"Missing source file: {path}"
        )

    return (
        base_sources,
        sorted(set(paths))
    )


# ============================================================
# 5. PREVIOUS EXPERIMENT VALIDATION
# ============================================================

def validate_previous_experiment():

    check(
        "Previous weighted experiment validation passed",
        csv_validation_passed(
            WEIGHTED_DIR
            / "weighted_validation.csv"
        )
    )

    check(
        "Previous recovery validation passed",
        csv_validation_passed(
            WEIGHTED_DIR
            / "weighted_recovery_validation.csv"
        )
    )

    frame = pd.read_csv(
        WEIGHTED_DIR
        / "weighted_experiment_summary.csv"
    )

    summary = dict(
        zip(
            frame["Metric"],
            frame["Value"]
        )
    )

    check(
        "Previous training record count reproduced",
        int(float(summary["Training Records"]))
        == EXPECTED_RECORDS
    )

    check(
        "Previous base-model completion verified",
        int(
            float(
                summary["Completed Base Model Fits"]
            )
        ) == 120
    )

    check(
        "Previous ensemble candidate count reproduced",
        int(
            float(
                summary["Total Ensemble Candidates"]
            )
        ) == 50
    )

    check(
        "Previous reserved test dataset untouched",
        str(
            summary["Reserved Test Dataset Accessed"]
        ).lower() == "false"
    )

    check(
        "Previous ensemble MAE reproduced",
        close_values(
            float(
                summary["Current Overall MAE INR"]
            ),
            REFERENCE_MAE
        )
    )

    print(
        "[PASS] Previous experiment verified"
    )


# ============================================================
# 6. LOAD VERIFIED TRAINING DATA
# ============================================================

def load_training_reference():

    y, folds = ec.load_verified_training()

    y = np.asarray(
        y,
        dtype=float
    ).reshape(-1)

    folds = np.asarray(
        folds,
        dtype=int
    ).reshape(-1)

    check(
        "Expected training record count",
        len(y) == EXPECTED_RECORDS
    )

    check(
        "Expected fold assignment count",
        len(folds) == EXPECTED_RECORDS
    )

    check(
        "Finite positive training targets",
        np.isfinite(y).all()
        and (y > 0).all()
    )

    check(
        "Five historical outer folds",
        set(folds) == set(range(1, 6))
    )

    for fold in range(1, 6):

        check(
            f"Outer fold {fold}: validation size",
            int(
                (folds == fold).sum()
            ) == EXPECTED_VALIDATION_RECORDS
        )

    return y, folds


# ============================================================
# 7. NORMALIZE HISTORICAL OOF PREDICTIONS
# ============================================================

def normalize_outer_predictions(
    frame,
    model_id,
    y,
    folds
):

    frame = frame.copy()

    if "Model_ID" in frame.columns:

        frame = frame.loc[
            frame["Model_ID"] == model_id
        ].copy()

    if ROW not in frame.columns:

        if "Row_Position" in frame.columns:

            frame = frame.rename(
                columns={
                    "Row_Position": ROW
                }
            )

    elif "Row_Position" in frame.columns:

        require(
            np.array_equal(
                numeric_integers(
                    frame[ROW],
                    model_id
                ),
                numeric_integers(
                    frame["Row_Position"],
                    model_id
                )
            ),
            f"Inconsistent row identifiers: {model_id}"
        )

    if "Fold" not in frame.columns:

        if "Outer_Fold" in frame.columns:

            frame = frame.rename(
                columns={
                    "Outer_Fold": "Fold"
                }
            )

    required = [
        ROW,
        "Fold",
        ACTUAL,
        PREDICTED
    ]

    require(
        set(required).issubset(frame.columns),
        f"Invalid OOF schema: {model_id}"
    )

    frame = frame[required].copy()

    frame[ROW] = numeric_integers(
        frame[ROW],
        model_id
    )

    frame["Fold"] = numeric_integers(
        frame["Fold"],
        model_id
    )

    frame = frame.sort_values(
        ROW
    ).reset_index(drop=True)

    require(
        len(frame) == EXPECTED_RECORDS,
        f"Incorrect OOF record count: {model_id}"
    )

    require(
        np.array_equal(
            frame[ROW].to_numpy(),
            np.arange(EXPECTED_RECORDS)
        ),
        f"Incorrect OOF row alignment: {model_id}"
    )

    require(
        np.array_equal(
            frame["Fold"].to_numpy(),
            folds
        ),
        f"Incorrect OOF fold alignment: {model_id}"
    )

    require(
        close_values(
            frame[ACTUAL].to_numpy(dtype=float),
            y
        ),
        f"Incorrect OOF target alignment: {model_id}"
    )

    predictions = frame[
        PREDICTED
    ].to_numpy(dtype=float)

    require(
        np.isfinite(predictions).all()
        and (predictions > 0).all(),
        f"Invalid historical predictions: {model_id}"
    )

    return predictions


# ============================================================
# 8. LOAD OUTER BASE PREDICTIONS
# ============================================================

def load_outer_base_predictions(
    base_sources,
    y,
    folds
):

    predictions = {}

    audits = []

    for alias, specification in BASE_MODELS.items():

        _, model_id, expected_mae = specification

        frame = pd.read_csv(
            base_sources[alias]
        )

        p = normalize_outer_predictions(
            frame,
            model_id,
            y,
            folds
        )

        observed_mae = mean_absolute_error(
            y,
            p
        )

        passed = close_values(
            observed_mae,
            expected_mae
        )

        check(
            f"Base benchmark reproduced: {alias}",
            passed
        )

        predictions[alias] = p

        audits.append({
            "Alias": alias,

            "Model_ID": model_id,

            "Records": len(p),

            "Expected_MAE_INR": (
                expected_mae
            ),

            "Observed_MAE_INR": (
                observed_mae
            ),

            "Absolute_Difference": abs(
                observed_mae - expected_mae
            ),

            "Passed": passed
        })

        print(
            f"[PASS] {model_id}: "
            f"MAE INR {observed_mae:,.2f}"
        )

    return (
        predictions,
        pd.DataFrame(audits)
    )


# ============================================================
# 9. LOAD INNER OOF META-TRAINING MATRICES
# ============================================================

def load_inner_matrices(
    y,
    folds
):

    frame = pd.read_csv(
        WEIGHTED_DIR
        / "base_inner_oof_predictions.csv"
    )

    required = [
        "Outer_Fold",
        "Inner_Fold",
        "Alias",
        "Model_ID",
        ROW,
        ACTUAL,
        PREDICTED
    ]

    check(
        "Inner prediction schema verified",
        set(required).issubset(frame.columns)
    )

    check(
        "Expected inner prediction count",
        len(frame)
        == EXPECTED_INNER_PREDICTIONS
    )

    for column in [
        "Outer_Fold",
        "Inner_Fold",
        ROW
    ]:

        frame[column] = numeric_integers(
            frame[column],
            column
        )

    check(
        "All eight inner base-model aliases available",
        set(frame["Alias"]) == set(BASE_MODELS)
    )

    for alias, specification in BASE_MODELS.items():

        check(
            f"Inner model identifier verified: {alias}",
            set(
                frame.loc[
                    frame["Alias"] == alias,
                    "Model_ID"
                ]
            ) == {specification[1]}
        )

    check(
        "Unique outer-fold base-model row combinations",
        not frame.duplicated([
            "Outer_Fold",
            "Alias",
            ROW
        ]).any()
    )

    check(
        "Finite positive inner base predictions",
        np.isfinite(
            frame[PREDICTED]
        ).all()
        and (frame[PREDICTED] > 0).all()
    )

    recovery = pd.read_csv(
        WEIGHTED_DIR
        / "prediction_recovery_records.csv"
    )

    check(
        "Four documented raw prediction corrections",
        len(recovery) == 4
    )

    for item in recovery.itertuples(index=False):

        recovered = frame.loc[
            (
                frame["Outer_Fold"]
                == item.Outer_Fold
            )
            & (
                frame["Alias"]
                == item.Alias
            )
            & (
                frame[ROW]
                == item.Training_Row_Index
            )
        ]

        require(
            len(recovered) == 1,
            "Recovery record alignment mismatch."
        )

        require(
            close_values(
                recovered[PREDICTED].iloc[0],
                item.Corrected_Prediction_INR
            ),
            "Recovery output value mismatch."
        )

    check(
        "Historical correction records verified",
        True
    )

    matrices = {}

    split_audits = []

    for fold in range(1, 6):

        selected = frame.loc[
            frame["Outer_Fold"] == fold
        ].copy()

        expected_train = np.flatnonzero(
            folds != fold
        )

        expected_validation = np.flatnonzero(
            folds == fold
        )

        check(
            f"Outer {fold}: complete inner prediction matrix",
            len(selected)
            == EXPECTED_INNER_RECORDS * 8
        )

        inner_predictions = selected.pivot(
            index=ROW,
            columns="Alias",
            values=PREDICTED
        )

        inner_targets = selected.pivot(
            index=ROW,
            columns="Alias",
            values=ACTUAL
        )

        inner_assignments = selected.pivot(
            index=ROW,
            columns="Alias",
            values="Inner_Fold"
        )

        inner_predictions = (
            inner_predictions.reindex(
                index=expected_train,
                columns=list(BASE_MODELS)
            )
        )

        inner_targets = inner_targets.reindex(
            index=expected_train,
            columns=list(BASE_MODELS)
        )

        inner_assignments = (
            inner_assignments.reindex(
                index=expected_train,
                columns=list(BASE_MODELS)
            )
        )

        check(
            f"Outer {fold}: complete meta features",
            not inner_predictions.isna().any().any()
        )

        check(
            f"Outer {fold}: identical targets across models",
            close_values(
                inner_targets.to_numpy(),
                np.repeat(
                    y[expected_train, None],
                    8,
                    axis=1
                )
            )
        )

        assignments = (
            inner_assignments.to_numpy()
        )

        check(
            f"Outer {fold}: identical inner fold assignments",
            np.equal(
                assignments,
                assignments[:, [0]]
            ).all()
        )

        check(
            f"Outer {fold}: three inner folds",
            set(assignments[:, 0])
            == {1, 2, 3}
        )

        overlap = len(
            np.intersect1d(
                expected_train,
                expected_validation
            )
        )

        check(
            f"Outer {fold}: no meta-train validation overlap",
            overlap == 0
        )

        matrices[fold] = {
            "Train_Positions": expected_train,

            "Validation_Positions": (
                expected_validation
            ),

            "Inner_Matrix": inner_predictions
        }

        for inner_fold in range(1, 4):

            split_audits.append({
                "Outer_Fold": fold,

                "Inner_Fold": inner_fold,

                "Meta_Training_Records": int(
                    (
                        assignments[:, 0]
                        == inner_fold
                    ).sum()
                ),

                "Outer_Validation_Overlap": (
                    overlap
                ),

                "Passed": True
            })

        print(
            f"[PASS] Outer fold {fold}: "
            f"{len(expected_train)} meta-training rows"
        )

    return (
        matrices,
        pd.DataFrame(split_audits)
    )


# ============================================================
# 10. LOAD PREVIOUS ENSEMBLE CONTROLS
# ============================================================

def load_reference_ensembles(
    y,
    folds,
    outer_base
):

    previous_ranking = pd.read_csv(
        WEIGHTED_DIR
        / "weighted_model_ranking.csv"
    )

    previous_oof = pd.read_csv(
        WEIGHTED_DIR
        / "weighted_oof_predictions.csv"
    )

    check(
        "Fifty previous ensemble configurations",
        len(previous_ranking) == 50
    )

    check(
        "Previous ensemble prediction count",
        len(previous_oof) == 277000
    )

    check(
        "Unique previous model-row combinations",
        not previous_oof.duplicated(
            ["Model_ID", ROW]
        ).any()
    )

    previous_predictions = {}

    for model_id, selected in previous_oof.groupby(
        "Model_ID"
    ):

        predictions = normalize_outer_predictions(
            selected,
            model_id,
            y,
            folds
        )

        previous_predictions[model_id] = (
            predictions
        )

    check(
        "Fifty complete previous OOF prediction arrays",
        len(previous_predictions) == 50
    )

    for record in previous_ranking.itertuples(
        index=False
    ):

        observed_mae = mean_absolute_error(
            y,
            previous_predictions[record.Model_ID]
        )

        require(
            close_values(
                observed_mae,
                record.Mean_MAE_INR
            ),
            (
                f"Previous ranking MAE mismatch: "
                f"{record.Model_ID}"
            )
        )

    check(
        "All previous ensemble MAEs reproduced",
        True
    )

    equal_ids = sorted(
        previous_oof.loc[
            previous_oof[
                "Weighting_Method"
            ] == "Equal",
            "Model_ID"
        ].unique()
    )

    check(
        "Ten equal-weight configurations available",
        len(equal_ids)
        == EXPECTED_CONFIGURATIONS
    )

    configurations = {}

    for model_id in equal_ids:

        require(
            model_id.endswith("_Equal"),
            f"Invalid ensemble identifier: {model_id}"
        )

        components = model_id[
            :-len("_Equal")
        ].split("_")

        require(
            set(components).issubset(BASE_MODELS),
            f"Unknown ensemble component: {model_id}"
        )

        require(
            len(components) == len(set(components)),
            f"Repeated ensemble component: {model_id}"
        )

        reproduced = np.column_stack([
            outer_base[alias]
            for alias in components
        ]).mean(axis=1)

        check(
            f"Equal-weight reproduction: {model_id}",
            close_values(
                reproduced,
                previous_predictions[model_id]
            )
        )

        configurations[model_id] = (
            components
        )

    check(
        "Leading reference ensemble reproduced",
        close_values(
            mean_absolute_error(
                y,
                previous_predictions[
                    REFERENCE_LEADER
                ]
            ),
            REFERENCE_MAE
        )
    )

    return (
        configurations,
        previous_predictions,
        previous_ranking
    )


# ============================================================
# 11. PERFORMANCE METRICS
# ============================================================

def metrics(y, predictions):

    y = np.asarray(
        y,
        dtype=float
    )

    p = np.asarray(
        predictions,
        dtype=float
    )

    error = p - y

    absolute = np.abs(error)

    percentage = (
        absolute / y * 100
    )

    premium = y >= PREMIUM_THRESHOLD

    return {
        "Records": len(y),

        "MAE_INR": float(
            mean_absolute_error(y, p)
        ),

        "RMSE_INR": float(
            np.sqrt(
                mean_squared_error(y, p)
            )
        ),

        "R2": float(
            r2_score(y, p)
        ),

        "MAPE_Percentage": float(
            percentage.mean()
        ),

        "Median_AE_INR": float(
            np.median(absolute)
        ),

        "Mean_Error_INR": float(
            error.mean()
        ),

        "Absolute_Mean_Bias_INR": float(
            abs(error.mean())
        ),

        "Within_10_Percent": float(
            (percentage <= 10).mean() * 100
        ),

        "Within_20_Percent": float(
            (percentage <= 20).mean() * 100
        ),

        "Within_30_Percent": float(
            (percentage <= 30).mean() * 100
        ),

        "Severe_Error_Percentage": float(
            (percentage > 50).mean() * 100
        ),

        "Underprediction_Percentage": float(
            (error < 0).mean() * 100
        ),

        "Premium_Records": int(
            premium.sum()
        ),

        "Premium_MAE_INR": (
            float(absolute[premium].mean())
            if premium.any()
            else np.nan
        ),

        "Premium_Mean_Error_INR": (
            float(error[premium].mean())
            if premium.any()
            else np.nan
        ),

        "Negative_Predictions": int(
            (p < 0).sum()
        ),

        "Zero_Predictions": int(
            (p == 0).sum()
        )
    }


# ============================================================
# 12. FIXED META-MODEL FACTORIES
# ============================================================

def create_meta_model(name):

    if name == "Linear":

        return LinearRegression()

    if name == "Ridge":

        return Ridge(
            alpha=1.0,
            solver="lsqr"
        )

    if name == "PositiveLinear":

        return LinearRegression(
            positive=True,
            fit_intercept=True
        )

    if name == "Huber":

        return HuberRegressor(
            epsilon=1.35,
            alpha=0.0001,
            max_iter=2000,
            tol=1e-5
        )

    if name == "GradientBoosting":

        return GradientBoostingRegressor(
            n_estimators=100,

            learning_rate=0.05,

            max_depth=2,

            min_samples_leaf=30,

            subsample=1.0,

            loss="squared_error",

            random_state=RANDOM_STATE
        )

    raise ValueError(
        f"Unknown meta-model: {name}"
    )


# ============================================================
# 13. META-PREDICTION VALIDITY POLICY
# ============================================================

def validate_meta_predictions(p):

    p = np.asarray(
        p,
        dtype=float
    ).reshape(-1)

    require(
        np.isfinite(p).all(),
        "Non-finite meta-model predictions."
    )

    corrected = p.copy()

    correction_mask = corrected <= 0

    corrected[
        correction_mask
    ] = MINIMUM_PRICE

    require(
        (corrected > 0).all(),
        "Invalid corrected meta predictions."
    )

    return (
        corrected,
        correction_mask
    )


# ============================================================
# 14. TRAIN A SINGLE META-MODEL
# ============================================================

def fit_meta_model(
    model_id,
    method,
    components,
    fold,
    X_train,
    y_train,
    X_validation
):

    started = time.perf_counter()

    estimator = create_meta_model(
        method
    )

    X_train = np.asarray(
        X_train,
        dtype=float
    ) / PRICE_SCALE

    X_validation = np.asarray(
        X_validation,
        dtype=float
    ) / PRICE_SCALE

    scaled_y = (
        y_train / PRICE_SCALE
    )

    require(
        np.isfinite(X_train).all()
        and np.isfinite(X_validation).all(),
        "Invalid meta-model input matrix."
    )

    # Fit the scaler only on outer training
    # OOF features. Never fit using outer validation.

    scaler = None

    if method != "GradientBoosting":

        scaler = StandardScaler()

        train_matrix = (
            scaler.fit_transform(
                X_train
            )
        )

        validation_matrix = (
            scaler.transform(
                X_validation
            )
        )

    else:

        train_matrix = X_train

        validation_matrix = (
            X_validation
        )

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter("always")

        estimator.fit(
            train_matrix,
            scaled_y
        )

        raw_validation_predictions = (
            estimator.predict(
                validation_matrix
            ) * PRICE_SCALE
        )

        raw_train_predictions = (
            estimator.predict(
                train_matrix
            ) * PRICE_SCALE
        )

    predictions, correction_mask = (
        validate_meta_predictions(
            raw_validation_predictions
        )
    )

    train_predictions, train_mask = (
        validate_meta_predictions(
            raw_train_predictions
        )
    )

    coefficient_rows = []

    importance_rows = []

    if hasattr(estimator, "coef_"):

        standardized = np.asarray(
            estimator.coef_,
            dtype=float
        ).reshape(-1)

        effective = (
            standardized / scaler.scale_
        )

        effective_intercept = (
            PRICE_SCALE
            * (
                float(estimator.intercept_)
                - np.sum(
                    standardized
                    * scaler.mean_
                    / scaler.scale_
                )
            )
        )

        require(
            np.isfinite(effective).all(),
            "Non-finite meta-model coefficients."
        )

        if method == "PositiveLinear":

            require(
                (effective >= -1e-10).all(),
                "Negative positive-linear coefficient."
            )

        for alias, weight, standardized_weight in zip(
            components,
            effective,
            standardized
        ):

            coefficient_rows.append({
                "Model_ID": model_id,

                "Outer_Fold": fold,

                "Meta_Model": method,

                "Alias": alias,

                "Component_Model_ID": (
                    BASE_MODELS[alias][1]
                ),

                "Effective_Coefficient": (
                    float(weight)
                ),

                "Standardized_Coefficient": (
                    float(standardized_weight)
                ),

                "Intercept_INR": (
                    float(effective_intercept)
                )
            })

    if hasattr(
        estimator,
        "feature_importances_"
    ):

        for alias, importance in zip(
            components,
            estimator.feature_importances_
        ):

            importance_rows.append({
                "Model_ID": model_id,

                "Outer_Fold": fold,

                "Meta_Model": method,

                "Alias": alias,

                "Importance": float(
                    importance
                )
            })

    warning_rows = []

    for item in captured:

        warning_rows.append({
            "Model_ID": model_id,

            "Outer_Fold": fold,

            "Meta_Model": method,

            "Category": (
                item.category.__name__
            ),

            "Message": str(
                item.message
            )
        })

    return {
        "Predictions": predictions,

        "Raw_Predictions": (
            np.asarray(
                raw_validation_predictions,
                dtype=float
            ).reshape(-1)
        ),

        "Correction_Mask": (
            correction_mask
        ),

        "Training_MAE_INR": float(
            mean_absolute_error(
                y_train,
                train_predictions
            )
        ),

        "Training_Corrections": int(
            train_mask.sum()
        ),

        "Fit_Time_Seconds": (
            time.perf_counter() - started
        ),

        "Coefficients": coefficient_rows,

        "Importances": importance_rows,

        "Warnings": warning_rows
    }


# ============================================================
# 15. RUN STACKING EXPERIMENT
# ============================================================

def run_stacking(
    configurations,
    matrices,
    outer_base,
    y,
    folds
):

    all_predictions = []

    all_fold_results = []

    all_coefficients = []

    all_importances = []

    all_warnings = []

    all_corrections = []

    fit_count = 0

    for fold in range(1, 6):

        print("\n" + "=" * 72)

        print(
            f"OUTER FOLD {fold}/5"
        )

        print("=" * 72)

        data = matrices[fold]

        train_positions = data[
            "Train_Positions"
        ]

        validation_positions = data[
            "Validation_Positions"
        ]

        for base_id, components in (
            configurations.items()
        ):

            X_train = data[
                "Inner_Matrix"
            ][components].to_numpy(
                dtype=float
            )

            X_validation = np.column_stack([
                outer_base[alias][
                    validation_positions
                ]
                for alias in components
            ])

            y_train = y[
                train_positions
            ]

            y_validation = y[
                validation_positions
            ]

            require(
                len(X_train) == 4432,
                "Incorrect meta-training size."
            )

            require(
                len(X_validation) == 1108,
                "Incorrect meta-validation size."
            )

            for method in META_MODEL_NAMES:

                model_id = (
                    base_id[:-len("_Equal")]
                    + "_Stack_"
                    + method
                )

                result = fit_meta_model(
                    model_id,
                    method,
                    components,
                    fold,
                    X_train,
                    y_train,
                    X_validation
                )

                p = result[
                    "Predictions"
                ]

                raw = result[
                    "Raw_Predictions"
                ]

                corrected = result[
                    "Correction_Mask"
                ]

                score = metrics(
                    y_validation,
                    p
                )

                fold_result = {
                    "Model_ID": model_id,

                    "Base_Ensemble_ID": (
                        base_id
                    ),

                    "Meta_Model": method,

                    "Outer_Fold": fold,

                    "Component_Count": len(
                        components
                    ),

                    "Training_Records": len(
                        train_positions
                    ),

                    "Validation_Records": len(
                        validation_positions
                    ),

                    "Training_MAE_INR": (
                        result[
                            "Training_MAE_INR"
                        ]
                    ),

                    "Generalization_Gap_INR": (
                        score["MAE_INR"]
                        - result[
                            "Training_MAE_INR"
                        ]
                    ),

                    "Training_Corrections": (
                        result[
                            "Training_Corrections"
                        ]
                    ),

                    "Outer_Corrections": int(
                        corrected.sum()
                    ),

                    "Fit_Time_Seconds": (
                        result[
                            "Fit_Time_Seconds"
                        ]
                    ),

                    **score
                }

                all_fold_results.append(
                    fold_result
                )

                error = p - y_validation

                rows = pd.DataFrame({
                    "Model_ID": model_id,

                    "Base_Ensemble_ID": (
                        base_id
                    ),

                    "Meta_Model": method,

                    ROW: validation_positions,

                    "Fold": fold,

                    ACTUAL: y_validation,

                    "Raw_Predicted_Price_INR": (
                        raw
                    ),

                    PREDICTED: p,

                    "Prediction_Floor_Applied": (
                        corrected
                    ),

                    "Residual_INR": -error,

                    "Error_INR": error,

                    "Absolute_Error_INR": (
                        np.abs(error)
                    ),

                    "Percentage_Error": (
                        np.abs(error)
                        / y_validation
                        * 100
                    )
                })

                all_predictions.append(
                    rows
                )

                for position in np.flatnonzero(
                    corrected
                ):

                    all_corrections.append({
                        "Model_ID": model_id,

                        "Outer_Fold": fold,

                        ROW: int(
                            validation_positions[
                                position
                            ]
                        ),

                        "Original_Prediction_INR": (
                            float(raw[position])
                        ),

                        "Corrected_Prediction_INR": (
                            float(p[position])
                        )
                    })

                all_coefficients.extend(
                    result["Coefficients"]
                )

                all_importances.extend(
                    result["Importances"]
                )

                all_warnings.extend(
                    result["Warnings"]
                )

                fit_count += 1

                print(
                    f"[{fit_count:03d}/250] "
                    f"{model_id} | "
                    f"MAE INR "
                    f"{score['MAE_INR']:,.2f}"
                )

    return {
        "Predictions": pd.concat(
            all_predictions,
            ignore_index=True
        ),

        "Fold_Results": pd.DataFrame(
            all_fold_results
        ),

        "Coefficients": pd.DataFrame(
            all_coefficients
        ),

        "Importances": pd.DataFrame(
            all_importances
        ),

        "Warnings": pd.DataFrame(
            all_warnings,
            columns=[
                "Model_ID",
                "Outer_Fold",
                "Meta_Model",
                "Category",
                "Message"
            ]
        ),

        "Corrections": pd.DataFrame(
            all_corrections,
            columns=[
                "Model_ID",
                "Outer_Fold",
                ROW,
                "Original_Prediction_INR",
                "Corrected_Prediction_INR"
            ]
        ),

        "Fit_Count": fit_count
    }


# ============================================================
# 16. CREATE MODEL RANKING
# ============================================================

def summarize_stacking(
    results,
    y,
    folds
):

    predictions = results[
        "Predictions"
    ]

    fold_results = results[
        "Fold_Results"
    ]

    rows = []

    stacked_predictions = {}

    for model_id, selected in predictions.groupby(
        "Model_ID"
    ):

        p = normalize_outer_predictions(
            selected,
            model_id,
            y,
            folds
        )

        stacked_predictions[model_id] = p

        pooled = metrics(y, p)

        candidate_folds = fold_results.loc[
            fold_results["Model_ID"]
            == model_id
        ]

        first = selected.iloc[0]

        mean_mae = float(
            candidate_folds[
                "MAE_INR"
            ].mean()
        )

        require(
            close_values(
                mean_mae,
                pooled["MAE_INR"]
            ),
            f"Mean and pooled MAE mismatch: {model_id}"
        )

        rows.append({
            "Model_ID": model_id,

            "Base_Ensemble_ID": first[
                "Base_Ensemble_ID"
            ],

            "Meta_Model": first[
                "Meta_Model"
            ],

            "CV_Folds": len(
                candidate_folds
            ),

            "Mean_MAE_INR": mean_mae,

            "SD_MAE_INR": float(
                candidate_folds[
                    "MAE_INR"
                ].std(ddof=1)
            ),

            "Mean_RMSE_INR": float(
                candidate_folds[
                    "RMSE_INR"
                ].mean()
            ),

            "Mean_R2": float(
                candidate_folds[
                    "R2"
                ].mean()
            ),

            "OOF_MAE_INR": pooled[
                "MAE_INR"
            ],

            "OOF_RMSE_INR": pooled[
                "RMSE_INR"
            ],

            "OOF_R2": pooled[
                "R2"
            ],

            "OOF_MAPE_Percentage": pooled[
                "MAPE_Percentage"
            ],

            "Median_AE_INR": pooled[
                "Median_AE_INR"
            ],

            "Mean_Error_INR": pooled[
                "Mean_Error_INR"
            ],

            "Absolute_Mean_Bias_INR": pooled[
                "Absolute_Mean_Bias_INR"
            ],

            "Within_10_Percent": pooled[
                "Within_10_Percent"
            ],

            "Within_20_Percent": pooled[
                "Within_20_Percent"
            ],

            "Within_30_Percent": pooled[
                "Within_30_Percent"
            ],

            "Severe_Error_Percentage": pooled[
                "Severe_Error_Percentage"
            ],

            "Premium_Records": pooled[
                "Premium_Records"
            ],

            "Premium_MAE_INR": pooled[
                "Premium_MAE_INR"
            ],

            "Premium_Mean_Error_INR": pooled[
                "Premium_Mean_Error_INR"
            ],

            "Negative_Predictions": pooled[
                "Negative_Predictions"
            ],

            "Zero_Predictions": pooled[
                "Zero_Predictions"
            ],

            "Outer_Price_Corrections": int(
                selected[
                    "Prediction_Floor_Applied"
                ].sum()
            ),

            "Mean_Training_MAE_INR": float(
                candidate_folds[
                    "Training_MAE_INR"
                ].mean()
            ),

            "Mean_Generalization_Gap_INR": float(
                candidate_folds[
                    "Generalization_Gap_INR"
                ].mean()
            ),

            "Total_Fit_Time_Seconds": float(
                candidate_folds[
                    "Fit_Time_Seconds"
                ].sum()
            ),

            "Improvement_vs_Best_Equal_Percentage": (
                100
                * (REFERENCE_MAE - mean_mae)
                / REFERENCE_MAE
            ),

            "Beats_Current_MAE_Benchmark": (
                mean_mae < REFERENCE_MAE
            )
        })

    ranking = pd.DataFrame(rows)

    ranking = ranking.sort_values(
        ["Mean_MAE_INR", "Model_ID"]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "Rank",
        np.arange(1, len(ranking) + 1)
    )

    return (
        ranking,
        stacked_predictions
    )


# ============================================================
# 17. PAIRED ENSEMBLE COMPARISON
# ============================================================

def paired_comparisons(
    ranking,
    stacked_predictions,
    previous_predictions,
    y,
    folds
):

    rows = []

    fold_rows = []

    for record in ranking.itertuples(
        index=False
    ):

        model_id = record.Model_ID

        reference_id = record.Base_Ensemble_ID

        p = stacked_predictions[
            model_id
        ]

        reference = previous_predictions[
            reference_id
        ]

        stack_ae = np.abs(
            y - p
        )

        reference_ae = np.abs(
            y - reference
        )

        reduction = (
            reference_ae - stack_ae
        )

        improved_folds = 0

        for fold in range(1, 6):

            mask = folds == fold

            improvement = float(
                reduction[mask].mean()
            )

            improved_folds += int(
                improvement > 0
            )

            fold_rows.append({
                "Model_ID": model_id,

                "Reference_Model": (
                    reference_id
                ),

                "Fold": fold,

                "Reference_MAE_INR": float(
                    reference_ae[mask].mean()
                ),

                "Stacking_MAE_INR": float(
                    stack_ae[mask].mean()
                ),

                "MAE_Reduction_INR": (
                    improvement
                ),

                "Improved": (
                    improvement > 0
                )
            })

        reference_mae = float(
            reference_ae.mean()
        )

        premium = y >= PREMIUM_THRESHOLD

        rows.append({
            "Model_ID": model_id,

            "Reference_Model": reference_id,

            "Reference_MAE_INR": (
                reference_mae
            ),

            "Stacking_MAE_INR": float(
                stack_ae.mean()
            ),

            "Mean_AE_Reduction_INR": float(
                reduction.mean()
            ),

            "MAE_Improvement_Percentage": (
                100
                * reduction.mean()
                / reference_mae
            ),

            "Vehicles_Improved_Percentage": (
                100 * (reduction > 0).mean()
            ),

            "Folds_Improved": improved_folds,

            "Premium_MAE_Reduction_INR": float(
                reduction[premium].mean()
            )
        })

    paired = pd.DataFrame(rows)

    paired = paired.sort_values(
        "Mean_AE_Reduction_INR",
        ascending=False
    )

    return (
        paired,
        pd.DataFrame(fold_rows)
    )


# ============================================================
# 18. PRICE SEGMENT ANALYSIS
# ============================================================

def price_segment_analysis(
    predictions,
    y
):

    segments = np.select(
        [
            y < 200000,

            y < 500000,

            y < 1000000,

            y < 2000000
        ],

        PRICE_SEGMENTS[:-1],

        default=PRICE_SEGMENTS[-1]
    )

    rows = []

    for model_id, p in (
        predictions.items()
    ):

        for segment in PRICE_SEGMENTS:

            mask = (
                segments == segment
            )

            score = metrics(
                y[mask],
                p[mask]
            )

            rows.append({
                "Model_ID": model_id,

                "Price_Segment": segment,

                "Records": int(
                    mask.sum()
                ),

                "MAE_INR": score[
                    "MAE_INR"
                ],

                "RMSE_INR": score[
                    "RMSE_INR"
                ],

                "MAPE_Percentage": score[
                    "MAPE_Percentage"
                ],

                "Mean_Error_INR": score[
                    "Mean_Error_INR"
                ],

                "Within_20_Percent": score[
                    "Within_20_Percent"
                ],

                "Severe_Error_Percentage": score[
                    "Severe_Error_Percentage"
                ]
            })

    return pd.DataFrame(rows)


# ============================================================
# 19. COMBINE HISTORICAL AND STACKING RESULTS
# ============================================================

def combined_ranking(
    stacking_ranking,
    previous_ranking,
    previous_predictions,
    y
):

    previous = (
        previous_ranking.copy()
    )

    if "Rank" in previous.columns:

        previous = previous.drop(
            columns="Rank"
        )

    previous["Candidate_Type"] = (
        "Previous_Ensemble"
    )

    # Rebuild selected pooled metrics to ensure
    # a consistent comparison schema.

    for index, record in previous.iterrows():

        score = metrics(
            y,
            previous_predictions[
                record["Model_ID"]
            ]
        )

        previous.loc[
            index,
            "OOF_RMSE_INR"
        ] = score["RMSE_INR"]

        previous.loc[
            index,
            "OOF_R2"
        ] = score["R2"]

        previous.loc[
            index,
            "OOF_MAPE_Percentage"
        ] = score["MAPE_Percentage"]

        previous.loc[
            index,
            "Premium_MAE_INR"
        ] = score["Premium_MAE_INR"]

        previous.loc[
            index,
            "Mean_Error_INR"
        ] = score["Mean_Error_INR"]

        previous.loc[
            index,
            "Within_20_Percent"
        ] = score["Within_20_Percent"]

        previous.loc[
            index,
            "Severe_Error_Percentage"
        ] = score[
            "Severe_Error_Percentage"
        ]

    stacking = stacking_ranking.drop(
        columns="Rank"
    ).copy()

    stacking["Candidate_Type"] = (
        "Stacking"
    )

    combined = pd.concat(
        [previous, stacking],
        ignore_index=True,
        sort=False
    )

    combined = combined.sort_values(
        ["Mean_MAE_INR", "Model_ID"]
    ).reset_index(drop=True)

    combined.insert(
        0,
        "Rank",
        np.arange(1, len(combined) + 1)
    )

    return combined


# ============================================================
# 20. META-MODEL METHOD ANALYSIS
# ============================================================

def method_summary(
    ranking,
    paired
):

    rows = []

    for method, group in ranking.groupby(
        "Meta_Model"
    ):

        best = group.sort_values(
            "Mean_MAE_INR"
        ).iloc[0]

        selected = paired.loc[
            paired["Model_ID"].isin(
                group["Model_ID"]
            )
        ]

        rows.append({
            "Meta_Model": method,

            "Candidates": len(group),

            "Best_Model": best[
                "Model_ID"
            ],

            "Best_MAE_INR": best[
                "Mean_MAE_INR"
            ],

            "Average_MAE_INR": float(
                group[
                    "Mean_MAE_INR"
                ].mean()
            ),

            "Best_OOF_R2": float(
                group["OOF_R2"].max()
            ),

            "Minimum_Premium_MAE_INR": float(
                group[
                    "Premium_MAE_INR"
                ].min()
            ),

            "Matching_Equal_Controls_Beaten": int(
                (
                    selected[
                        "Mean_AE_Reduction_INR"
                    ] > 0
                ).sum()
            ),

            "Current_Benchmark_Beaten": int(
                (
                    group["Mean_MAE_INR"]
                    < REFERENCE_MAE
                ).sum()
            ),

            "Outer_Price_Corrections": int(
                group[
                    "Outer_Price_Corrections"
                ].sum()
            )
        })

    return pd.DataFrame(rows).sort_values(
        "Best_MAE_INR"
    )


# ============================================================
# 21. COEFFICIENT STABILITY
# ============================================================

def coefficient_stability(coefficients):

    if coefficients.empty:

        return pd.DataFrame()

    output = (
        coefficients.groupby(
            [
                "Model_ID",
                "Meta_Model",
                "Alias"
            ],
            as_index=False
        )
        .agg(
            Mean_Coefficient=(
                "Effective_Coefficient",
                "mean"
            ),

            SD_Coefficient=(
                "Effective_Coefficient",
                "std"
            ),

            Minimum_Coefficient=(
                "Effective_Coefficient",
                "min"
            ),

            Maximum_Coefficient=(
                "Effective_Coefficient",
                "max"
            ),

            Negative_Coefficient_Folds=(
                "Effective_Coefficient",
                lambda values: int(
                    (values < 0).sum()
                )
            )
        )
    )

    return output


# ============================================================
# 22. FINAL EXPERIMENT VALIDATION
# ============================================================

def validate_results(
    results,
    ranking,
    paired,
    paired_folds,
    segments,
    combined,
    y,
    folds,
    fingerprints_before,
    fingerprints_after
):

    predictions = results[
        "Predictions"
    ]

    fold_results = results[
        "Fold_Results"
    ]

    coefficients = results[
        "Coefficients"
    ]

    corrections = results[
        "Corrections"
    ]

    check(
        "Expected 250 meta-model fits",
        results["Fit_Count"] == 250
    )

    check(
        "Expected 50 stacking model configurations",
        len(ranking) == 50
    )

    check(
        "Expected 250 stacking fold results",
        len(fold_results) == 250
    )

    check(
        "Expected 277000 stacking OOF predictions",
        len(predictions) == 277000
    )

    check(
        "Unique stacking model-row combinations",
        not predictions.duplicated(
            ["Model_ID", ROW]
        ).any()
    )

    counts = predictions.groupby(
        "Model_ID"
    ).size()

    check(
        "Complete OOF prediction coverage",
        len(counts) == 50
        and counts.eq(5540).all()
    )

    row_positions = predictions[
        ROW
    ].to_numpy(dtype=int)

    check(
        "Stacking row positions valid",
        (
            row_positions >= 0
        ).all()
        and (
            row_positions < 5540
        ).all()
    )

    check(
        "All stacking targets correctly aligned",
        close_values(
            predictions[ACTUAL].to_numpy(),
            y[row_positions]
        )
    )

    check(
        "All stacking folds correctly aligned",
        np.array_equal(
            predictions["Fold"].to_numpy(),
            folds[row_positions]
        )
    )

    check(
        "Finite raw stacking predictions",
        np.isfinite(
            predictions[
                "Raw_Predicted_Price_INR"
            ]
        ).all()
    )

    check(
        "All final stacking predictions positive",
        np.isfinite(
            predictions[PREDICTED]
        ).all()
        and (
            predictions[PREDICTED] > 0
        ).all()
    )

    check(
        "Prediction correction mask consistent",
        np.array_equal(
            predictions[
                "Prediction_Floor_Applied"
            ].to_numpy(dtype=bool),

            (
                predictions[
                    "Raw_Predicted_Price_INR"
                ] <= 0
            ).to_numpy()
        )
    )

    check(
        "All corrections included in audit",
        len(corrections)
        == int(
            predictions[
                "Prediction_Floor_Applied"
            ].sum()
        )
    )

    check(
        "Corrected values equal INR 1",
        (
            corrections[
                "Corrected_Prediction_INR"
            ] == MINIMUM_PRICE
        ).all()
    )

    check(
        "Residual reconstruction verified",
        close_values(
            predictions[
                "Residual_INR"
            ],
            predictions[ACTUAL]
            - predictions[PREDICTED]
        )
    )

    check(
        "Absolute error reconstruction verified",
        close_values(
            predictions[
                "Absolute_Error_INR"
            ],
            np.abs(
                predictions[ACTUAL]
                - predictions[PREDICTED]
            )
        )
    )

    check(
        "Fifty paired equal-control comparisons",
        len(paired) == 50
    )

    check(
        "Two hundred fifty paired fold comparisons",
        len(paired_folds) == 250
    )

    check(
        "Two hundred fifty price segment records",
        len(segments) == 250
    )

    check(
        "Complete segment coverage",
        segments.groupby(
            "Model_ID"
        )["Records"].sum().eq(
            5540
        ).all()
    )

    check(
        "One hundred combined ensemble configurations",
        len(combined) == 100
    )

    check(
        "Unique combined model identifiers",
        combined["Model_ID"].is_unique
    )

    positive = coefficients.loc[
        coefficients[
            "Meta_Model"
        ] == "PositiveLinear"
    ]

    check(
        "Positive-linear coefficients available",
        len(positive) > 0
    )

    check(
        "Positive-linear coefficients non-negative",
        (
            positive[
                "Effective_Coefficient"
            ] >= -1e-10
        ).all()
    )

    check(
        "Previous datasets and source reports unchanged",
        fingerprints_before == fingerprints_after
    )


# ============================================================
# 23. RESEARCH VISUALIZATIONS
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close()


def generate_figures(
    ranking,
    combined,
    paired,
    fold_results,
    stacked_predictions,
    previous_predictions,
    methods,
    y,
    folds
):

    plt.style.use("seaborn-v0_8-whitegrid")

    # Figure 1: Combined ranking.

    top = combined.head(15).iloc[::-1]

    plt.figure(figsize=(13, 9))

    colors = [
        "#2563eb"
        if value == "Stacking"
        else "#64748b"
        for value in top["Candidate_Type"]
    ]

    plt.barh(
        top["Model_ID"],
        top["Mean_MAE_INR"],
        color=colors
    )

    plt.axvline(
        REFERENCE_MAE,
        color="red",
        linestyle="--",
        label="Previous benchmark"
    )

    plt.xlabel("Mean CV MAE (INR)")

    plt.title(
        "Combined Ensemble MAE Ranking"
    )

    plt.legend()

    save_figure(
        "01_combined_ensemble_ranking.png"
    )

    # Figure 2: Meta-model method performance.

    plt.figure(figsize=(10, 6))

    values = [
        ranking.loc[
            ranking["Meta_Model"] == method,
            "Mean_MAE_INR"
        ].to_numpy()

        for method in META_MODEL_NAMES
    ]

    plt.boxplot(
        values,
        tick_labels=META_MODEL_NAMES
    )

    plt.axhline(
        REFERENCE_MAE,
        color="red",
        linestyle="--"
    )

    plt.ylabel("Mean CV MAE (INR)")

    plt.title(
        "Performance Distribution by Meta-Learner"
    )

    plt.xticks(rotation=15)

    save_figure(
        "02_meta_model_performance.png"
    )

    # Figure 3: Paired improvement.

    selected = paired.head(15).iloc[::-1]

    plt.figure(figsize=(13, 9))

    colors = [
        "#16a34a"
        if value > 0
        else "#dc2626"
        for value in selected[
            "Mean_AE_Reduction_INR"
        ]
    ]

    plt.barh(
        selected["Model_ID"],
        selected["Mean_AE_Reduction_INR"],
        color=colors
    )

    plt.axvline(
        0,
        color="black"
    )

    plt.xlabel(
        "MAE Reduction vs Matching Equal Ensemble (INR)"
    )

    plt.title(
        "Paired Stacking Improvement"
    )

    save_figure(
        "03_paired_stacking_improvement.png"
    )

    # Figure 4: Premium error trade-off.

    plt.figure(figsize=(10, 7))

    for method in META_MODEL_NAMES:

        selected = ranking.loc[
            ranking["Meta_Model"]
            == method
        ]

        plt.scatter(
            selected["Mean_MAE_INR"],
            selected["Premium_MAE_INR"],
            label=method,
            alpha=0.8,
            s=55
        )

    plt.axvline(
        REFERENCE_MAE,
        color="red",
        linestyle="--"
    )

    plt.axhline(
        REFERENCE_PREMIUM_MAE,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Overall MAE (INR)")

    plt.ylabel("Premium Segment MAE (INR)")

    plt.title(
        "Overall-Premium Prediction Trade-off"
    )

    plt.legend()

    save_figure(
        "04_premium_tradeoff.png"
    )

    best_id = ranking.iloc[0][
        "Model_ID"
    ]

    best_predictions = stacked_predictions[
        best_id
    ]

    # Figure 5: Actual versus predicted.

    plt.figure(figsize=(8, 7))

    plt.scatter(
        y,
        best_predictions,
        alpha=0.25,
        s=12,
        color="#2563eb"
    )

    limit = float(
        max(
            y.max(),
            best_predictions.max()
        )
    )

    plt.plot(
        [0, limit],
        [0, limit],
        "r--"
    )

    plt.xlabel("Actual Price (INR)")

    plt.ylabel("Predicted Price (INR)")

    plt.title(
        "Best Stacking Model: Actual vs Predicted"
    )

    save_figure(
        "05_best_stacking_actual_predicted.png"
    )

    # Figure 6: Residual diagnostics.

    plt.figure(figsize=(10, 6))

    plt.scatter(
        best_predictions,
        y - best_predictions,
        alpha=0.25,
        s=12
    )

    plt.axhline(
        0,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Predicted Price (INR)")

    plt.ylabel("Actual - Predicted (INR)")

    plt.title(
        "Best Stacking Model Residual Diagnostics"
    )

    save_figure(
        "06_best_stacking_residuals.png"
    )

    # Figure 7: Outer fold performance.

    reference = previous_predictions[
        REFERENCE_LEADER
    ]

    stack_mae = []

    reference_mae = []

    for fold in range(1, 6):

        mask = folds == fold

        stack_mae.append(
            mean_absolute_error(
                y[mask],
                best_predictions[mask]
            )
        )

        reference_mae.append(
            mean_absolute_error(
                y[mask],
                reference[mask]
            )
        )

    x = np.arange(1, 6)

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - 0.18,
        stack_mae,
        width=0.36,
        color="#2563eb",
        label="Best stacking"
    )

    plt.bar(
        x + 0.18,
        reference_mae,
        width=0.36,
        color="#64748b",
        label="Previous best equal"
    )

    plt.xticks(x)

    plt.xlabel("Outer Fold")

    plt.ylabel("MAE (INR)")

    plt.title(
        "Fold-wise Stacking Benchmark Comparison"
    )

    plt.legend()

    save_figure(
        "07_outer_fold_comparison.png"
    )

    return 7


# ============================================================
# 24. MAIN EXPERIMENT
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate sources without fitting models."
    )

    args = parser.parse_args()

    started = time.perf_counter()

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.2C: STACKING ENSEMBLE REGRESSION"
    )

    print("=" * 80)

    base_sources, source_paths = (
        collect_sources()
    )

    fingerprints_before = fingerprints(
        source_paths
    )

    validate_previous_experiment()

    y, folds = load_training_reference()

    outer_base, base_audit = (
        load_outer_base_predictions(
            base_sources,
            y,
            folds
        )
    )

    matrices, split_audit = (
        load_inner_matrices(
            y,
            folds
        )
    )

    (
        configurations,
        previous_predictions,
        previous_ranking
    ) = load_reference_ensembles(
        y,
        folds,
        outer_base
    )

    for method in META_MODEL_NAMES:

        estimator = create_meta_model(
            method
        )

        require(
            hasattr(estimator, "fit")
            and hasattr(estimator, "predict"),
            f"Invalid meta-model factory: {method}"
        )

    check(
        "Five meta-model constructors available",
        len(META_MODEL_NAMES) == 5
    )

    check(
        "Expected experimental design",
        (
            len(configurations)
            * len(META_MODEL_NAMES)
            * EXPECTED_OUTER_FOLDS
        ) == EXPECTED_META_FITS
    )

    print("\nPREFLIGHT CHECKS PASSED")

    print(
        f"Training records: {len(y)}"
    )

    print(
        f"Base models: {len(outer_base)}"
    )

    print(
        f"Ensemble configurations: "
        f"{len(configurations)}"
    )

    print(
        f"Meta-model algorithms: "
        f"{len(META_MODEL_NAMES)}"
    )

    print(
        "Expected new meta-model fits: 250"
    )

    print(
        "Additional base-model fits: 0"
    )

    print(
        f"Validation tests passed: "
        f"{len(VALIDATION_RECORDS)}"
    )

    if args.preflight:

        check(
            "Preflight source integrity preserved",
            fingerprints_before
            == fingerprints(source_paths)
        )

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print(
            "No models trained."
        )

        return

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = run_stacking(
        configurations,
        matrices,
        outer_base,
        y,
        folds
    )

    ranking, stacked_predictions = (
        summarize_stacking(
            results,
            y,
            folds
        )
    )

    paired, paired_folds = (
        paired_comparisons(
            ranking,
            stacked_predictions,
            previous_predictions,
            y,
            folds
        )
    )

    segments = price_segment_analysis(
        stacked_predictions,
        y
    )

    combined = combined_ranking(
        ranking,
        previous_ranking,
        previous_predictions,
        y
    )

    methods = method_summary(
        ranking,
        paired
    )

    stability = coefficient_stability(
        results["Coefficients"]
    )

    fingerprints_after = fingerprints(
        source_paths
    )

    validate_results(
        results,
        ranking,
        paired,
        paired_folds,
        segments,
        combined,
        y,
        folds,
        fingerprints_before,
        fingerprints_after
    )

    # Save experiment output tables.

    save_csv(
        results["Predictions"],
        "stacking_oof_predictions.csv"
    )

    save_csv(
        results["Fold_Results"],
        "stacking_fold_results.csv"
    )

    save_csv(
        ranking,
        "stacking_model_ranking.csv"
    )

    save_csv(
        combined,
        "combined_ensemble_ranking.csv"
    )

    save_csv(
        paired,
        "stacking_paired_comparison.csv"
    )

    save_csv(
        paired_folds,
        "stacking_paired_fold_comparison.csv"
    )

    save_csv(
        segments,
        "stacking_price_segment_metrics.csv"
    )

    save_csv(
        methods,
        "meta_model_method_summary.csv"
    )

    save_csv(
        results["Coefficients"],
        "stacking_fold_coefficients.csv"
    )

    save_csv(
        stability,
        "stacking_coefficient_stability.csv"
    )

    save_csv(
        results["Importances"],
        "stacking_meta_feature_importance.csv"
    )

    save_csv(
        results["Corrections"],
        "stacking_prediction_corrections.csv"
    )

    save_csv(
        results["Warnings"],
        "stacking_training_warnings.csv"
    )

    save_csv(
        base_audit,
        "stacking_base_prediction_validation.csv"
    )

    save_csv(
        split_audit,
        "stacking_split_validation.csv"
    )

    configuration_records = []

    for base_id, components in (
        configurations.items()
    ):

        for alias in components:

            configuration_records.append({
                "Base_Ensemble_ID": base_id,

                "Alias": alias,

                "Component_Model_ID": (
                    BASE_MODELS[alias][1]
                )
            })

    save_csv(
        pd.DataFrame(configuration_records),
        "stacking_configuration_dictionary.csv"
    )

    source_manifest = pd.DataFrame([
        {
            "Source": source,

            "SHA256_Before": digest,

            "SHA256_After": (
                fingerprints_after[source]
            ),

            "Unchanged": (
                digest
                == fingerprints_after[source]
            )
        }

        for source, digest in (
            fingerprints_before.items()
        )
    ])

    save_csv(
        source_manifest,
        "stacking_source_manifest.csv"
    )

    settings = {
        "Experiment": "E06-C",

        "Training_Records": 5540,

        "Outer_Folds": 5,

        "Existing_Inner_Folds": 3,

        "Base_Model_Fits": 0,

        "Meta_Model_Fits": 250,

        "Meta_Model_Hyperparameter_Search": False,

        "Price_Scale": PRICE_SCALE,

        "Minimum_Prediction_INR": MINIMUM_PRICE,

        "Random_State": RANDOM_STATE,

        "Meta_Model_Parameters": {
            name: create_meta_model(
                name
            ).get_params()
            for name in META_MODEL_NAMES
        },

        "Configurations": configurations,

        "Reserved_Test_Dataset_Accessed": False
    }

    save_json(
        settings,
        "stacking_settings.json"
    )

    figure_count = generate_figures(
        ranking,
        combined,
        paired,
        results["Fold_Results"],
        stacked_predictions,
        previous_predictions,
        methods,
        y,
        folds
    )

    check(
        "Seven research figures generated",
        all(
            (
                FIGURE_DIR / filename
            ).exists()

            for filename in [
                "01_combined_ensemble_ranking.png",

                "02_meta_model_performance.png",

                "03_paired_stacking_improvement.png",

                "04_premium_tradeoff.png",

                "05_best_stacking_actual_predicted.png",

                "06_best_stacking_residuals.png",

                "07_outer_fold_comparison.png"
            ]
        )
    )

    check(
        "Final source integrity verified",
        fingerprints_before
        == fingerprints(source_paths)
    )

    best = ranking.iloc[0]

    overall = combined.iloc[0]

    premium_best = combined.loc[
        combined[
            "Premium_MAE_INR"
        ].idxmin()
    ]

    rmse_best = combined.loc[
        combined[
            "OOF_RMSE_INR"
        ].idxmin()
    ]

    validation = pd.DataFrame(
        VALIDATION_RECORDS
    )

    save_csv(
        validation,
        "stacking_validation.csv"
    )

    summary = pd.DataFrame([
        (
            "Experiment",
            "E06-C"
        ),
        (
            "Training Records",
            5540
        ),
        (
            "Base Models Reused",
            8
        ),
        (
            "Existing Inner OOF Predictions Reused",
            177280
        ),
        (
            "Ensemble Configurations",
            10
        ),
        (
            "Meta-Model Algorithms",
            5
        ),
        (
            "Outer Folds",
            5
        ),
        (
            "Additional Base Model Fits",
            0
        ),
        (
            "Meta-Model Fits",
            results["Fit_Count"]
        ),
        (
            "Stacking Candidates",
            len(ranking)
        ),
        (
            "Stacking OOF Predictions",
            len(results["Predictions"])
        ),
        (
            "Previous Ensemble Candidates",
            len(previous_ranking)
        ),
        (
            "Combined Ensemble Candidates",
            len(combined)
        ),
        (
            "Best Stacking Model",
            best["Model_ID"]
        ),
        (
            "Best Meta-Learning Algorithm",
            best["Meta_Model"]
        ),
        (
            "Best Stacking Mean MAE INR",
            best["Mean_MAE_INR"]
        ),
        (
            "Best Stacking OOF RMSE INR",
            best["OOF_RMSE_INR"]
        ),
        (
            "Best Stacking OOF R2",
            best["OOF_R2"]
        ),
        (
            "Best Stacking MAPE Percentage",
            best["OOF_MAPE_Percentage"]
        ),
        (
            "Best Stacking Premium MAE INR",
            best["Premium_MAE_INR"]
        ),
        (
            "Best Stacking Mean Error INR",
            best["Mean_Error_INR"]
        ),
        (
            "Best Stacking Within 20 Percent",
            best["Within_20_Percent"]
        ),
        (
            "Best Stacking Severe Error Percentage",
            best["Severe_Error_Percentage"]
        ),
        (
            "Best Stacking Negative Predictions",
            best["Negative_Predictions"]
        ),
        (
            "Best Stacking Outer Corrections",
            best["Outer_Price_Corrections"]
        ),
        (
            "All Stacking Outer Corrections",
            len(results["Corrections"])
        ),
        (
            "Previous Best Ensemble MAE INR",
            REFERENCE_MAE
        ),
        (
            "MAE Improvement Percentage",
            100
            * (
                REFERENCE_MAE
                - best["Mean_MAE_INR"]
            )
            / REFERENCE_MAE
        ),
        (
            "Beats Previous Best Ensemble",
            bool(
                best["Mean_MAE_INR"]
                < REFERENCE_MAE
            )
        ),
        (
            "Stacking Candidates Beating Benchmark",
            int(
                (
                    ranking["Mean_MAE_INR"]
                    < REFERENCE_MAE
                ).sum()
            )
        ),
        (
            "Current Overall Ensemble Leader",
            overall["Model_ID"]
        ),
        (
            "Current Overall Ensemble MAE INR",
            overall["Mean_MAE_INR"]
        ),
        (
            "Best Premium Candidate",
            premium_best["Model_ID"]
        ),
        (
            "Minimum Premium MAE INR",
            premium_best["Premium_MAE_INR"]
        ),
        (
            "Best RMSE Candidate",
            rmse_best["Model_ID"]
        ),
        (
            "Minimum OOF RMSE INR",
            rmse_best["OOF_RMSE_INR"]
        ),
        (
            "Coefficient Records",
            len(results["Coefficients"])
        ),
        (
            "Feature Importance Records",
            len(results["Importances"])
        ),
        (
            "Training Warning Records",
            len(results["Warnings"])
        ),
        (
            "Validation Tests Passed",
            int(validation["Passed"].sum())
        ),
        (
            "Research Figures Generated",
            figure_count
        ),
        (
            "Source Fingerprints Verified",
            len(source_manifest)
        ),
        (
            "Meta Hyperparameter Search Performed",
            False
        ),
        (
            "Dataset Modified",
            False
        ),
        (
            "Previous Reports Modified",
            False
        ),
        (
            "Reserved Test Dataset Accessed",
            False
        ),
        (
            "Final Model Selected",
            False
        ),
        (
            "Production Model Saved",
            False
        ),
        (
            "Total Runtime Seconds",
            time.perf_counter() - started
        )
    ], columns=[
        "Metric",
        "Value"
    ])

    save_csv(
        summary,
        "stacking_experiment_summary.csv"
    )

    # Research documentation.

    improvement = (
        100
        * (
            REFERENCE_MAE
            - best["Mean_MAE_INR"]
        )
        / REFERENCE_MAE
    )

    report_lines = [
        "# E06-C: Stacking Ensemble Regression",

        "",

        "## Experimental design",

        "",

        "- Eight optimized base models reused.",

        "- Ten ensemble feature configurations.",

        "- Five fixed meta-learning algorithms.",

        "- Five historical outer validation folds.",

        "- 250 meta-model fits.",

        "- No additional base-model fitting.",

        "- Reserved test dataset untouched.",

        "",

        "## Results",

        "",

        f"- Best stacking model: {best['Model_ID']}",

        (
            f"- Mean MAE: INR "
            f"{best['Mean_MAE_INR']:,.2f}"
        ),

        (
            f"- OOF RMSE: INR "
            f"{best['OOF_RMSE_INR']:,.2f}"
        ),

        (
            f"- OOF R2: "
            f"{best['OOF_R2']:.6f}"
        ),

        (
            f"- MAE improvement versus previous "
            f"leader: {improvement:.4f}%."
        ),

        "",

        "## Research limitations",

        "",

        (
            "- The ensemble configurations were "
            "shortlisted using previous exploratory "
            "training-set experiments."
        ),

        (
            "- Previously selected outer-fold base "
            "hyperparameters were reused for inner "
            "OOF generation."
        ),

        (
            "- Consequently, the inner meta-training "
            "features are not independent of all "
            "hyperparameter-selection decisions."
        ),

        (
            "- No outer validation targets were "
            "used in meta-model fitting."
        ),

        (
            "- Finite non-positive predictions are "
            "replaced with INR 1 and recorded."
        ),

        (
            "- Positive-linear coefficients do not "
            "necessarily imply a positive intercept "
            "or weights summing to one."
        ),

        (
            "- The current rankings remain exploratory "
            "until the final configuration is frozen "
            "and evaluated on the reserved test set."
        )
    ]

    (
        REPORT_DIR
        / "STACKING_EXPERIMENT_REPORT.md"
    ).write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "STACKING EXPERIMENT SUMMARY"
    )

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print("\nTOP STACKING MODELS")

    print(
        ranking[
            [
                "Rank",
                "Model_ID",
                "Mean_MAE_INR",
                "OOF_RMSE_INR",
                "OOF_R2"
            ]
        ].head(10).to_string(
            index=False
        )
    )

    print("\nCOMBINED ENSEMBLE RANKING")

    print(
        combined[
            [
                "Rank",
                "Model_ID",
                "Candidate_Type",
                "Mean_MAE_INR",
                "OOF_R2"
            ]
        ].head(10).to_string(
            index=False
        )
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 7.2C COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)

    print(
        "No additional base models trained."
    )

    print(
        "Reserved test dataset remains untouched."
    )

    print(
        f"\nReports saved to:\n{REPORT_DIR}"
    )


if __name__ == "__main__":

    main()