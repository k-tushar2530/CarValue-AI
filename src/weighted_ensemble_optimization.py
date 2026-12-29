
import argparse
import hashlib
import inspect
import json
import itertools
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse
from scipy.optimize import linprog, minimize

from sklearn.model_selection import KFold
from sklearn.ensemble import GradientBoostingRegressor

from catboost import CatBoostRegressor

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy,
    build_model_pipeline
)

import optimized_ensemble_consolidation as ec

import ridge_optimization as ridge
import random_forest_optimization as rf
import gradient_boosting_optimization as gb
import xgboost_optimization as xgb
import lightgbm_optimization as lgbm
import gradient_boosting_raw_f5_optimization as gbraw
import gradient_boosting_raw_f2_optimization as gbrawf2
import catboost_native_training as cbnative


# ==========================================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

REPORT = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "weighted_optimization"
)

FIGURES = REPORT / "figures"

CACHE = REPORT / "checkpoints"

PREVIOUS_REPORT = ec.REPORT

OPTIMIZATION = ROOT / "reports" / "optimization"

EXPERIMENT = "E06-B"

N = 5540

OUTER_FOLDS = 5

INNER_FOLDS = 3

INNER_RANDOM_STATE = 2026

PREMIUM_THRESHOLD = 2000000

PRICE_SCALE = 100000.0

PREMIUM_WEIGHT = 0.20

REGULARIZATION_RATIO = 0.05

METHODS = [
    "Equal",
    "MAE",
    "MSE",
    "MAE_L1",
    "Premium_MAE"
]

CONFIGURATION_MAP = {
    "Ridge": "F6",
    "RF": "F6",
    "GB": "F5",
    "XGB": "F5",
    "LGBM": "F6",
    "GBRaw": "F5",
    "GBRawF2": "F2",
    "CBNative": "F6"
}

FACTORIES = {
    "Ridge": ridge.build_pipeline,
    "RF": rf.build_pipeline,
    "GB": gb.create_pipeline,
    "XGB": xgb.build_xgboost_pipeline,
    "LGBM": lgbm.build_pipeline,
    "GBRaw": gbraw.build_pipeline
}

GB_PARAMETER_NAMES = [
    "learning_rate",
    "max_depth",
    "min_samples_leaf",
    "n_estimators",
    "subsample"
]

XGB_PARAMETER_NAMES = [
    "n_estimators",
    "learning_rate",
    "max_depth",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_alpha",
    "reg_lambda"
]

LGBM_PARAMETER_NAMES = [
    "colsample_bytree",
    "learning_rate",
    "max_depth",
    "min_child_samples",
    "n_estimators",
    "num_leaves",
    "reg_alpha",
    "reg_lambda",
    "subsample"
]

INTEGER_PARAMETERS = {
    "max_depth",
    "min_samples_leaf",
    "min_samples_split",
    "n_estimators",
    "min_child_samples",
    "num_leaves"
}


# ==========================================================
# 2. GENERAL UTILITIES
# ==========================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def json_converter(value):

    if isinstance(value, np.generic):

        return value.item()

    raise TypeError(
        f"Unsupported JSON type: {type(value)}"
    )


def save_json(data, path):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            default=json_converter,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def save_csv(data, filename):

    if not isinstance(data, pd.DataFrame):

        data = pd.DataFrame(data)

    path = REPORT / filename

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    data.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def close(a, b, tolerance=0.01):

    return np.isclose(
        a,
        b,
        rtol=0,
        atol=tolerance
    )


# ==========================================================
# 3. PREVIOUS PHASE VERIFICATION
# ==========================================================

def verify_previous_phase():

    validation_path = (
        PREVIOUS_REPORT
        / "consolidation_validation.csv"
    )

    manifest_path = (
        PREVIOUS_REPORT
        / "consolidation_source_manifest.csv"
    )

    validation = pd.read_csv(
        validation_path
    )

    require(
        len(validation) == 36,
        "Unexpected consolidation validation count"
    )

    require(
        validation["Passed"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all(),
        "Previous consolidation contains failures"
    )

    manifest = pd.read_csv(
        manifest_path
    )

    paths = [
        validation_path,
        manifest_path
    ]

    for _, row in manifest.iterrows():

        path = ROOT / row["Relative_Path"]

        require(
            path.is_file(),
            f"Missing historical source: {path}"
        )

        require(
            ec.sha256_file(path)
            == row["SHA256"],
            f"Historical source changed: {path}"
        )

        paths.append(path)

    print(
        "[PASS] Phase 7.2A validation "
        "and source integrity"
    )

    return paths


# ==========================================================
# 4. SELECT THE TEN ENSEMBLE CONFIGURATIONS
# ==========================================================

def load_ensemble_configurations(
    alias_map
):

    pareto_path = (
        PREVIOUS_REPORT
        / "pareto_optimal_candidates.csv"
    )

    shortlist_path = (
        PREVIOUS_REPORT
        / "shortlisted_candidates.csv"
    )

    weights_path = (
        PREVIOUS_REPORT
        / "ensemble_component_weights.csv"
    )

    ranking_path = (
        PREVIOUS_REPORT
        / "equal_weight_ensemble_ranking.csv"
    )

    pareto = pd.read_csv(
        pareto_path
    )

    shortlist = pd.read_csv(
        shortlist_path
    )

    historical_weights = pd.read_csv(
        weights_path
    )

    historical_ranking = pd.read_csv(
        ranking_path
    )

    candidate_ids = set(
        pareto["Model_ID"]
    )

    candidate_ids.update(
        shortlist.loc[
            shortlist["Candidate_Type"]
            == "Equal_Weight_Ensemble",
            "Model_ID"
        ]
    )

    configurations = {}

    historical_order = (
        historical_ranking["Model_ID"]
        .tolist()
    )

    for model_id in historical_order:

        if model_id not in candidate_ids:

            continue

        group = historical_weights.loc[
            historical_weights["Model_ID"]
            == model_id
        ]

        aliases = [
            alias
            for alias in alias_map
            if alias in set(group["Alias"])
        ]

        require(
            len(aliases) >= 2,
            "Invalid ensemble component count"
        )

        require(
            len(aliases) == len(group),
            "Duplicate or unknown components"
        )

        require(
            model_id
            == "_".join(aliases) + "_Equal",
            f"Ensemble identifier mismatch: {model_id}"
        )

        configurations[model_id] = aliases

    require(
        len(configurations) == 10,
        f"Expected 10 ensemble configurations, "
        f"found {len(configurations)}"
    )

    require(
        ec.PREVIOUS_BEST in configurations
        and ec.CURRENT_BEST in configurations,
        "Benchmark ensemble missing"
    )

    return (
        configurations,
        historical_ranking,
        [
            pareto_path,
            shortlist_path,
            weights_path,
            ranking_path
        ]
    )


# ==========================================================
# 5. SAVED HYPERPARAMETERS
# ==========================================================

def load_parameter_tables():

    tables = {}

    paths = []

    for alias, directory, model_id, expected in ec.MODELS:

        path = (
            OPTIMIZATION
            / directory
            / "best_parameters_by_fold.csv"
        )

        require(
            path.is_file(),
            f"Saved parameters missing: {path}"
        )

        table = pd.read_csv(path)

        require(
            len(table) == 5,
            f"Unexpected parameter count: {alias}"
        )

        require(
            table["Outer_Fold"].is_unique,
            f"Duplicate parameter folds: {alias}"
        )

        require(
            set(table["Outer_Fold"])
            == set(range(1, 6)),
            f"Incomplete parameter coverage: {alias}"
        )

        tables[alias] = table.set_index(
            "Outer_Fold"
        )

        paths.append(path)

    settings_path = (
        OPTIMIZATION
        / "catboost_native"
        / "optimization_settings.json"
    )

    settings = json.loads(
        settings_path.read_text(
            encoding="utf-8"
        )
    )

    native_candidates = settings[
        "Candidate_Parameters"
    ]

    require(
        len(native_candidates) == 25,
        "Unexpected Native CatBoost candidate count"
    )

    paths.append(settings_path)

    return tables, native_candidates, paths


def extract_parameters(
    alias,
    fold,
    parameter_tables,
    native_candidates
):

    row = parameter_tables[alias].loc[fold]

    if alias == "Ridge":

        return {
            "alpha": float(
                row["Selected_Alpha"]
            )
        }

    if alias == "RF":

        return json.loads(
            row["Best_Parameters_JSON"]
        )

    if alias == "CBNative":

        candidate_id = int(
            row["Selected_Candidate_ID"]
        )

        require(
            1 <= candidate_id <= len(native_candidates),
            "Invalid Native CatBoost candidate ID"
        )

        parameters = dict(
            native_candidates[candidate_id - 1]
        )

        for name, value in parameters.items():

            if name not in row.index:

                continue

            saved = row[name]

            if pd.isna(saved):

                continue

            if isinstance(value, bool):

                require(
                    str(saved).lower()
                    == str(value).lower(),
                    f"Native parameter mismatch: {name}"
                )

            elif isinstance(value, (int, float)):

                require(
                    close(saved, value, 1e-10),
                    f"Native parameter mismatch: {name}"
                )

            else:

                require(
                    str(saved) == str(value),
                    f"Native parameter mismatch: {name}"
                )

        require(
            not parameters.get(
                "allow_writing_files",
                False
            ),
            "Native CatBoost file writing enabled"
        )

        return parameters

    if alias in [
        "GB",
        "GBRaw",
        "GBRawF2"
    ]:

        names = GB_PARAMETER_NAMES

    elif alias == "XGB":

        names = XGB_PARAMETER_NAMES

    elif alias == "LGBM":

        names = LGBM_PARAMETER_NAMES

    else:

        raise ValueError(
            f"Unknown alias: {alias}"
        )

    parameters = {}

    for name in names:

        value = row[name]

        require(
            pd.notna(value),
            f"Missing parameter: {alias}, {name}"
        )

        if name in INTEGER_PARAMETERS:

            value = int(value)

        else:

            value = float(value)

        parameters[name] = value

    return parameters


# ==========================================================
# 6. RECONSTRUCT ORIGINAL MODEL PIPELINES
# ==========================================================

def construct_model(
    alias,
    parameters
):

    if alias == "CBNative":

        processor = (
            cbnative.NativeCatBoostPreprocessor(
                configuration="F6"
            )
        )

        estimator = CatBoostRegressor(
            **parameters
        )

        return processor, estimator

    if alias == "GBRawF2":

        estimator = GradientBoostingRegressor(
            loss="squared_error",

            random_state=getattr(
                gbrawf2,
                "RANDOM_STATE",
                42
            ),

            n_iter_no_change=None,

            **parameters
        )

        return build_model_pipeline(
            estimator=estimator,
            configuration="F2",
            scale=False
        )

    pipeline = FACTORIES[alias]()

    available = pipeline.get_params(
        deep=True
    )

    configured = {}

    for name, value in parameters.items():

        possible = [
            f"model__regressor__{name}",
            f"model__{name}"
        ]

        matches = [
            key
            for key in possible
            if key in available
        ]

        require(
            len(matches) == 1,
            f"Invalid parameter route: "
            f"{alias}, {name}"
        )

        configured[matches[0]] = value

    pipeline.set_params(
        **configured
    )

    model = pipeline.named_steps["model"]

    if alias == "GBRaw":

        require(
            not hasattr(model, "inverse_func"),
            "Unexpected transformed raw target"
        )

    else:

        require(
            getattr(model, "func", None)
            is np.log,
            f"Unexpected log target transform: {alias}"
        )

        require(
            getattr(model, "inverse_func", None)
            is np.exp,
            f"Unexpected inverse transform: {alias}"
        )

    return pipeline


# ==========================================================
# 7. LOAD VERIFIED TRAINING FEATURES
# ==========================================================

def load_feature_sets():

    y, folds = ec.load_verified_training()

    dataset = load_training_data().reset_index(
        drop=True
    )

    feature_sets = {}

    expected_columns = {
        "F2": 17,
        "F5": 28,
        "F6": 29
    }

    for configuration in [
        "F2",
        "F5",
        "F6"
    ]:

        X, target = prepare_xy(
            dataset,
            configuration=configuration
        )

        X = X.reset_index(drop=True)

        target = target.reset_index(drop=True)

        require(
            X.shape == (
                N,
                expected_columns[configuration]
            ),
            f"Unexpected {configuration} feature shape"
        )

        require(
            np.array_equal(
                target.to_numpy(dtype=float),
                y
            ),
            "Feature configuration target mismatch"
        )

        require(
            "selling_price" not in X.columns,
            "Target leakage detected"
        )

        feature_sets[configuration] = X

    return feature_sets, y, folds


# ==========================================================
# 8. INNER CROSS-FITTING
# ==========================================================

def fit_inner_model(
    alias,
    parameters,
    X,
    y,
    train_positions,
    validation_positions
):

    started = time.perf_counter()

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter("always")

        model = construct_model(
            alias,
            parameters
        )

        X_train = X.iloc[
            train_positions
        ]

        X_validation = X.iloc[
            validation_positions
        ]

        if alias == "CBNative":

            preprocessor, estimator = model

            preprocessor.fit(
                X_train
            )

            train_processed = (
                preprocessor.transform(
                    X_train
                )
            )

            validation_processed = (
                preprocessor.transform(
                    X_validation
                )
            )

            require(
                train_processed.index.equals(
                    X_train.index
                ),
                "Native training index changed"
            )

            require(
                validation_processed.index.equals(
                    X_validation.index
                ),
                "Native validation index changed"
            )

            categories = list(
                preprocessor.categorical_columns
            )

            require(
                len(categories) == 7,
                "Unexpected native categorical count"
            )

            estimator.fit(
                train_processed,
                np.log(
                    y[train_positions]
                ),
                cat_features=categories,
                use_best_model=False
            )

            p = np.exp(
                estimator.predict(
                    validation_processed
                )
            )

        else:

            model.fit(
                X_train,
                y[train_positions]
            )

            p = model.predict(
                X_validation
            )

    p = np.asarray(
        p,
        dtype=float
    ).reshape(-1)

    require(
        len(p) == len(validation_positions),
        "Inner prediction count mismatch"
    )

    require(
        np.isfinite(p).all()
        and (p > 0).all(),
        f"Invalid predictions: {alias}"
    )

    warning_rows = [
        {
            "Category": item.category.__name__,

            "Message": str(item.message)
        }
        for item in captured
    ]

    return (
        p,
        time.perf_counter() - started,
        warning_rows
    )


def crossfit_outer_model(
    alias,
    outer_fold,
    feature_sets,
    y,
    folds,
    parameters,
    signature,
    resume
):

    outer_train = np.flatnonzero(
        folds != outer_fold
    )

    outer_validation = np.flatnonzero(
        folds == outer_fold
    )

    require(
        len(outer_train) == 4432,
        "Unexpected outer training size"
    )

    checkpoint_path = (
        CACHE
        / f"fold_{outer_fold}_{alias}.json"
    )

    if resume and checkpoint_path.exists():

        saved = json.loads(
            checkpoint_path.read_text(
                encoding="utf-8"
            )
        )

        require(
            saved["Signature"] == signature,
            f"Checkpoint signature mismatch: "
            f"{checkpoint_path.name}"
        )

        require(
            saved["Positions"]
            == outer_train.tolist(),
            "Checkpoint row alignment mismatch"
        )

        cached_predictions = np.asarray(
            saved["Predictions"],
            dtype=float
        )

        require(
            len(cached_predictions) == 4432
            and np.isfinite(cached_predictions).all()
            and (cached_predictions > 0).all(),
            "Invalid cached predictions"
        )

        require(
            len(saved["Fit_Records"]) == 3,
            "Incomplete cached fit records"
        )

        print(
            f"Restored fold {outer_fold}, {alias}"
        )

        return saved, True

    X = feature_sets[
        CONFIGURATION_MAP[alias]
    ]

    inner_cv = KFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=(
            INNER_RANDOM_STATE
            + outer_fold
        )
    )

    predictions = np.full(
        len(outer_train),
        np.nan
    )

    inner_assignments = np.zeros(
        len(outer_train),
        dtype=int
    )

    fit_records = []

    warning_records = []

    for inner_fold, (
        local_train,
        local_validation
    ) in enumerate(
        inner_cv.split(outer_train),
        start=1
    ):

        train_positions = (
            outer_train[local_train]
        )

        validation_positions = (
            outer_train[local_validation]
        )

        inner_overlap = len(
            np.intersect1d(
                train_positions,
                validation_positions
            )
        )

        outer_overlap = len(
            np.intersect1d(
                np.concatenate([
                    train_positions,
                    validation_positions
                ]),
                outer_validation
            )
        )

        require(
            inner_overlap == 0,
            "Inner split overlap"
        )

        require(
            outer_overlap == 0,
            "Outer validation leakage"
        )

        require(
            (
                inner_assignments[
                    local_validation
                ] == 0
            ).all(),
            "Repeated inner validation rows"
        )

        p, elapsed, captured = fit_inner_model(
            alias,
            parameters,
            X,
            y,
            train_positions,
            validation_positions
        )

        predictions[local_validation] = p

        inner_assignments[
            local_validation
        ] = inner_fold

        score = ec.metrics(
            y[validation_positions],
            p
        )

        fit_records.append({
            "Outer_Fold": outer_fold,

            "Inner_Fold": inner_fold,

            "Alias": alias,

            "Training_Records": len(
                train_positions
            ),

            "Validation_Records": len(
                validation_positions
            ),

            "Inner_Overlap": inner_overlap,

            "Outer_Validation_Overlap": (
                outer_overlap
            ),

            "Fit_Time_Seconds": elapsed,

            **score
        })

        for item in captured:

            warning_records.append({
                "Outer_Fold": outer_fold,

                "Inner_Fold": inner_fold,

                "Alias": alias,

                **item
            })

        print(
            f"Outer {outer_fold}/5 | "
            f"{alias} | "
            f"Inner {inner_fold}/3 | "
            f"MAE INR {score['MAE_INR']:,.2f}",
            flush=True
        )

    require(
        np.isfinite(predictions).all(),
        "Incomplete inner OOF predictions"
    )

    require(
        (inner_assignments > 0).all(),
        "Incomplete inner validation coverage"
    )

    result = {
        "Signature": signature,

        "Outer_Fold": outer_fold,

        "Alias": alias,

        "Parameters": parameters,

        "Positions": outer_train.tolist(),

        "Inner_Folds": (
            inner_assignments.tolist()
        ),

        "Predictions": predictions.tolist(),

        "Fit_Records": fit_records,

        "Warnings": warning_records
    }

    save_json(
        result,
        checkpoint_path
    )

    return result, False


# ==========================================================
# 9. CONSTRAINED WEIGHT OPTIMIZATION
# ==========================================================

def optimize_weights(
    matrix,
    target,
    method
):

    original_target = np.asarray(
        target,
        dtype=float
    )

    X = (
        np.asarray(matrix, dtype=float)
        / PRICE_SCALE
    )

    y = original_target / PRICE_SCALE

    n, k = X.shape

    equal = np.full(
        k,
        1 / k
    )

    observation_weights = np.full(
        n,
        1 / n
    )

    regularization = 0.0

    if method == "Premium_MAE":

        premium = (
            original_target
            >= PREMIUM_THRESHOLD
        )

        require(
            premium.any(),
            "No premium observations available"
        )

        observation_weights *= (
            1 - PREMIUM_WEIGHT
        )

        observation_weights[premium] += (
            PREMIUM_WEIGHT
            / premium.sum()
        )

    if method == "MAE_L1":

        equal_mae = np.mean(
            np.abs(
                X @ equal - y
            )
        )

        regularization = (
            REGULARIZATION_RATIO
            * equal_mae
        )

    def objective(weights):

        error = X @ weights - y

        if method == "MSE":

            return float(
                np.mean(error ** 2)
            )

        value = np.sum(
            observation_weights
            * np.abs(error)
        )

        if method == "MAE_L1":

            value += (
                regularization
                * np.abs(
                    weights - equal
                ).sum()
            )

        return float(value)

    if method == "Equal":

        weights = equal.copy()

        solver = "Fixed equal weights"

    elif method == "MSE":

        def gradient(weights):

            return (
                2
                * X.T
                @ (X @ weights - y)
                / n
            )

        solution = minimize(
            objective,

            x0=equal,

            jac=gradient,

            method="SLSQP",

            bounds=[
                (0.0, 1.0)
            ] * k,

            constraints=[
                {
                    "type": "eq",

                    "fun": lambda w: (
                        w.sum() - 1
                    ),

                    "jac": lambda w: (
                        np.ones(k)
                    )
                }
            ],

            options={
                "maxiter": 1000,
                "ftol": 1e-12
            }
        )

        require(
            solution.success,
            f"MSE solver failed: {solution.message}"
        )

        weights = solution.x

        solver = "SLSQP"

    else:

        require(
            method in [
                "MAE",
                "MAE_L1",
                "Premium_MAE"
            ],
            f"Unknown method: {method}"
        )

        # Variables:
        # w = ensemble weights
        # u = absolute prediction errors
        # d = deviations from equal weights
        #     (regularized strategy only)

        A = sparse.csr_matrix(X)

        I = sparse.eye(
            n,
            format="csr"
        )

        if method == "MAE_L1":

            zero_nk = sparse.csr_matrix(
                (n, k)
            )

            zero_kn = sparse.csr_matrix(
                (k, n)
            )

            Ik = sparse.eye(
                k,
                format="csr"
            )

            a_ub = sparse.vstack([
                sparse.hstack([
                    A,
                    -I,
                    zero_nk
                ]),

                sparse.hstack([
                    -A,
                    -I,
                    zero_nk
                ]),

                sparse.hstack([
                    Ik,
                    zero_kn,
                    -Ik
                ]),

                sparse.hstack([
                    -Ik,
                    zero_kn,
                    -Ik
                ])
            ]).tocsr()

            b_ub = np.concatenate([
                y,
                -y,
                equal,
                -equal
            ])

            c = np.concatenate([
                np.zeros(k),

                observation_weights,

                np.full(
                    k,
                    regularization
                )
            ])

            extra = k

        else:

            a_ub = sparse.vstack([
                sparse.hstack([
                    A,
                    -I
                ]),

                sparse.hstack([
                    -A,
                    -I
                ])
            ]).tocsr()

            b_ub = np.concatenate([
                y,
                -y
            ])

            c = np.concatenate([
                np.zeros(k),
                observation_weights
            ])

            extra = 0

        a_eq = sparse.csr_matrix(
            np.concatenate([
                np.ones(k),
                np.zeros(n + extra)
            ]).reshape(1, -1)
        )

        solution = linprog(
            c,

            A_ub=a_ub,

            b_ub=b_ub,

            A_eq=a_eq,

            b_eq=[1.0],

            bounds=(
                [(0.0, 1.0)] * k
                + [(0.0, None)] * (n + extra)
            ),

            method="highs"
        )

        require(
            solution.success,
            f"Linear optimizer failed: "
            f"{solution.message}"
        )

        weights = solution.x[:k]

        solver = "HiGHS linear programming"

    require(
        np.isfinite(weights).all(),
        "Invalid learned weights"
    )

    require(
        weights.min() >= -1e-7,
        "Negative ensemble weight"
    )

    require(
        abs(weights.sum() - 1) <= 1e-6,
        "Ensemble constraint violation"
    )

    # Remove numerical round-off only.

    weights = np.clip(
        weights,
        0.0,
        1.0
    )

    weights /= weights.sum()

    equal_objective = objective(
        equal
    )

    optimized_objective = objective(
        weights
    )

    require(
        optimized_objective
        <= equal_objective
        + 1e-7 * max(
            1.0,
            abs(equal_objective)
        ),
        "Optimized inner objective worse than equal blend"
    )

    inner_predictions = (
        matrix @ weights
    )

    return weights, {
        "Solver": solver,

        "Equal_Weight_Objective": equal_objective,

        "Optimized_Objective": optimized_objective,

        "Objective_Reduction": (
            equal_objective
            - optimized_objective
        ),

        "Inner_MAE_INR": float(
            np.abs(
                inner_predictions
                - original_target
            ).mean()
        ),

        "Regularization_Lambda": regularization,

        "Premium_Objective_Weight": (
            PREMIUM_WEIGHT
            if method == "Premium_MAE"
            else 0.0
        ),

        "Solver_Success": True
    }


# ==========================================================
# 10. CANDIDATE UTILITIES
# ==========================================================

def candidate_id(
    ensemble_id,
    method
):

    if method == "Equal":

        return ensemble_id

    return (
        ensemble_id.removesuffix("_Equal")
        + "_"
        + method
    )


def build_candidate_predictions(
    configurations
):

    predictions = {}

    metadata = {}

    for ensemble_id, aliases in (
        configurations.items()
    ):

        for method in METHODS:

            model_id = candidate_id(
                ensemble_id,
                method
            )

            require(
                model_id not in predictions,
                "Duplicate ensemble candidate ID"
            )

            predictions[model_id] = np.full(
                N,
                np.nan
            )

            metadata[model_id] = {
                "Base_Ensemble_ID": ensemble_id,

                "Weighting_Method": method,

                "Model_Count": len(aliases)
            }

    return predictions, metadata


# ==========================================================
# 11. SUMMARIZE ENSEMBLES
# ==========================================================

def summarize_ensembles(
    predictions,
    metadata,
    y,
    folds
):

    summaries = []

    fold_records = []

    oof_records = []

    for model_id, p in predictions.items():

        require(
            np.isfinite(p).all()
            and (p > 0).all(),
            f"Incomplete predictions: {model_id}"
        )

        info = metadata[model_id]

        method = info["Weighting_Method"]

        summary, rows = ec.summarize_candidate(
            model_id,

            (
                "Equal_Weight_Control"
                if method == "Equal"
                else "Learned_Weight_Ensemble"
            ),

            info["Model_Count"],

            p,
            y,
            folds
        )

        summary.update(info)

        summaries.append(summary)

        for row in rows:

            row.update(info)

        fold_records.extend(rows)

        error = p - y

        oof_records.append(
            pd.DataFrame({
                "Model_ID": model_id,

                "Base_Ensemble_ID": (
                    info["Base_Ensemble_ID"]
                ),

                "Weighting_Method": method,

                ec.ROW: np.arange(N),

                "Fold": folds,

                ec.PRICE: y,

                ec.PRED: p,

                "Residual_INR": -error,

                "Error_INR": error,

                "Absolute_Error_INR": (
                    np.abs(error)
                ),

                "Percentage_Error": (
                    np.abs(error) / y * 100
                )
            })
        )

    ranking = ec.rank_table(
        summaries
    )

    equal_maes = ranking.loc[
        ranking["Weighting_Method"] == "Equal"
    ].set_index(
        "Base_Ensemble_ID"
    )["Mean_MAE_INR"]

    ranking["Equivalent_Equal_MAE_INR"] = (
        ranking["Base_Ensemble_ID"]
        .map(equal_maes)
    )

    ranking["MAE_Improvement_vs_Equal_Percentage"] = (
        100
        * (
            1
            - ranking["Mean_MAE_INR"]
            / ranking["Equivalent_Equal_MAE_INR"]
        )
    )

    return (
        ranking,

        pd.DataFrame(fold_records),

        pd.concat(
            oof_records,
            ignore_index=True
        )
    )


# ==========================================================
# 12. PAIRED ERROR COMPARISONS
# ==========================================================

def paired_comparisons(
    predictions,
    metadata,
    y,
    folds
):

    records = []

    premium = y >= PREMIUM_THRESHOLD

    for model_id, info in metadata.items():

        if info["Weighting_Method"] == "Equal":

            continue

        reference_id = info[
            "Base_Ensemble_ID"
        ]

        reference_error = np.abs(
            predictions[reference_id] - y
        )

        optimized_error = np.abs(
            predictions[model_id] - y
        )

        reduction = (
            reference_error - optimized_error
        )

        records.append({
            "Model_ID": model_id,

            "Reference_Model": reference_id,

            "MAE_Reduction_INR": (
                reduction.mean()
            ),

            "Vehicles_Improved_Percentage": (
                (reduction > 0).mean()
                * 100
            ),

            "Folds_Improved": sum(
                reduction[
                    folds == fold
                ].mean() > 0
                for fold in range(1, 6)
            ),

            "Premium_MAE_Reduction_INR": (
                reduction[premium].mean()
            )
        })

    return pd.DataFrame(records)


# ==========================================================
# 13. RESEARCH FIGURES
# ==========================================================

def create_figures(
    ranking,
    method_summary,
    weights,
    stability,
    fold_results,
    segments
):

    sns.set_theme(
        style="whitegrid"
    )

    # 01. Top candidates

    plt.figure(figsize=(13, 9))

    sns.barplot(
        data=ranking.head(15),
        x="Mean_MAE_INR",
        y="Model_ID",
        color="steelblue"
    )

    plt.title(
        "Top Weighted Ensemble Candidates"
    )

    save_figure(
        "01_weighted_ensemble_ranking.png"
    )

    # 02. Best candidate for each method

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=method_summary,
        x="Weighting_Method",
        y="Best_MAE_INR",
        color="teal"
    )

    plt.xticks(rotation=20)

    plt.title(
        "Weight Optimization Strategy Comparison"
    )

    save_figure(
        "02_weighting_strategy_comparison.png"
    )

    # 03. Overall vs premium errors

    plt.figure(figsize=(11, 7))

    sns.scatterplot(
        data=ranking,

        x="Mean_MAE_INR",

        y="Premium_MAE_INR",

        hue="Weighting_Method",

        s=90
    )

    plt.title(
        "Overall and Premium MAE Trade-Off"
    )

    save_figure(
        "03_premium_error_tradeoff.png"
    )

    # 04. Weight distribution of top candidates

    ids = ranking.head(10)[
        "Model_ID"
    ].tolist()

    matrix = stability.loc[
        stability["Model_ID"].isin(ids)
    ].pivot(
        index="Model_ID",
        columns="Alias",
        values="Mean_Weight"
    ).reindex(ids).fillna(0)

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.title(
        "Mean Fold-Specific Ensemble Weights"
    )

    save_figure(
        "04_mean_weight_distribution.png"
    )

    # 05. Best learned weights across folds

    best_learned = ranking.loc[
        ranking["Weighting_Method"] != "Equal"
    ].iloc[0]["Model_ID"]

    matrix = weights.loc[
        weights["Model_ID"] == best_learned
    ].pivot(
        index="Outer_Fold",
        columns="Alias",
        values="Weight"
    )

    plt.figure(figsize=(10, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1
    )

    plt.title(
        "Best Learned Ensemble Weight Stability"
    )

    save_figure(
        "05_best_ensemble_fold_weights.png"
    )

    # 06. Fold performance

    selected = set(
        ranking.head(5)["Model_ID"]
    )

    selected.add(ec.CURRENT_BEST)

    subset = fold_results.loc[
        fold_results["Model_ID"].isin(
            selected
        )
    ]

    plt.figure(figsize=(12, 7))

    sns.lineplot(
        data=subset,

        x="Fold",

        y="MAE_INR",

        hue="Model_ID",

        marker="o"
    )

    plt.title(
        "Leading Ensemble Fold Stability"
    )

    save_figure(
        "06_outer_fold_performance.png"
    )

    # 07. Price segment performance

    matrix = segments.loc[
        segments["Model_ID"].isin(ids)
    ].pivot(
        index="Model_ID",
        columns="Price_Segment",
        values="MAE_INR"
    ).reindex(
        index=ids,
        columns=ec.PRICE_LABELS
    )

    plt.figure(figsize=(14, 8))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd"
    )

    plt.title(
        "Weighted Ensemble Price Segment Errors"
    )

    save_figure(
        "07_price_segment_comparison.png"
    )

    # 08. MAE gains relative to matching equal blend

    learned = ranking.loc[
        ranking["Weighting_Method"] != "Equal"
    ].sort_values(
        "MAE_Improvement_vs_Equal_Percentage",
        ascending=False
    ).head(12)

    plt.figure(figsize=(13, 8))

    sns.barplot(
        data=learned,

        x="MAE_Improvement_vs_Equal_Percentage",

        y="Model_ID",

        color="seagreen"
    )

    plt.axvline(
        0,
        linestyle="--",
        color="black"
    )

    plt.title(
        "Improvement Relative to Equal-Weight Controls"
    )

    save_figure(
        "08_weighted_blend_improvement.png"
    )


# ==========================================================
# 14. MAIN EXPERIMENT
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

    REPORT.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES.mkdir(
        exist_ok=True
    )

    CACHE.mkdir(
        exist_ok=True
    )

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.2B: CONSTRAINED WEIGHTED "
        "ENSEMBLE OPTIMIZATION"
    )

    print("=" * 80)

    # ------------------------------------------------------
    # Verify sources and historical experiments.
    # ------------------------------------------------------

    paths = verify_previous_phase()

    (
        feature_sets,
        y,
        folds
    ) = load_feature_sets()

    source_paths = {
        model_id: ec.locate_oof(directory)

        for alias, directory, model_id, expected
        in ec.MODELS
    }

    base, alias_map, base_audit = (
        ec.load_base_predictions(
            source_paths,
            y,
            folds
        )
    )

    (
        configurations,
        historical_ranking,
        configuration_paths
    ) = load_ensemble_configurations(
        alias_map
    )

    (
        parameter_tables,
        native_candidates,
        parameter_paths
    ) = load_parameter_tables()

    paths.extend(configuration_paths)

    paths.extend(parameter_paths)

    paths.extend(source_paths.values())

    paths.append(Path(__file__))

    modules = [
        ec,
        ridge,
        rf,
        gb,
        xgb,
        lgbm,
        gbraw,
        gbrawf2,
        cbnative
    ]

    for module in modules:

        paths.append(
            Path(module.__file__)
        )

    # Record additional local pipeline dependencies.

    for factory in FACTORIES.values():

        for name in [
            "build_experiment_pipeline",
            "build_preprocessor",
            "build_model_pipeline",
            "DenseTransformer",
            "DenseFeatureTransformer"
        ]:

            obj = factory.__globals__.get(
                name
            )

            if obj is None:

                continue

            try:

                source = inspect.getsourcefile(
                    obj
                )

                if source:

                    path = Path(source).resolve()

                    if path.is_relative_to(ROOT):

                        paths.append(path)

            except (TypeError, OSError):

                pass

    fingerprints = ec.fingerprint(
        paths
    )

    # ------------------------------------------------------
    # Preflight all forty model configurations.
    # ------------------------------------------------------

    parameter_map = {}

    constructor_audit = []

    for outer_fold in range(1, 6):

        for alias in alias_map:

            parameters = extract_parameters(
                alias,

                outer_fold,

                parameter_tables,

                native_candidates
            )

            construct_model(
                alias,
                parameters
            )

            parameter_map[
                (outer_fold, alias)
            ] = parameters

            constructor_audit.append({
                "Outer_Fold": outer_fold,

                "Alias": alias,

                "Feature_Configuration": (
                    CONFIGURATION_MAP[alias]
                ),

                "Parameters_JSON": json.dumps(
                    parameters,
                    sort_keys=True,
                    default=json_converter
                ),

                "Passed": True
            })

    constructor_audit = pd.DataFrame(
        constructor_audit
    )

    print(
        "[PASS] Forty fold-specific "
        "model constructors"
    )

    print(
        "[PASS] Ten ensemble configurations"
    )

    print("\nPREFLIGHT CHECKS PASSED")

    print("Training records: 5540")

    print("Base models: 8")

    print("Outer folds: 5")

    print("Inner folds: 3")

    print("Expected base fits: 120")

    print("Ensemble configurations: 10")

    print("Total ensemble candidates: 50")

    if args.preflight:

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print("No model training performed.")

        return

    existing = list(
        CACHE.glob("fold_*.json")
    )

    require(
        args.resume or not existing,
        "Existing checkpoints found. "
        "Use --resume to continue."
    )

    settings = {
        "Experiment": EXPERIMENT,

        "Inner_Random_State": (
            INNER_RANDOM_STATE
        ),

        "Inner_Folds": INNER_FOLDS,

        "Methods": METHODS,

        "Premium_Objective_Weight": (
            PREMIUM_WEIGHT
        ),

        "Regularization_Ratio": (
            REGULARIZATION_RATIO
        ),

        "Configurations": configurations,

        "Reuses_Outer_Predictions": True,

        "Reserved_Test_Accessed": False
    }

    signature_data = json.dumps(
        {
            "Settings": settings,

            "Sources": fingerprints,

            "Fold_Assignments": (
                folds.tolist()
            )
        },

        sort_keys=True
    )

    signature = hashlib.sha256(
        signature_data.encode()
    ).hexdigest()

    save_json(
        settings,
        REPORT / "weighted_settings.json"
    )

    save_csv(
        constructor_audit,
        "model_constructor_validation.csv"
    )

    save_csv(
        base_audit,
        "base_prediction_validation.csv"
    )

    # ------------------------------------------------------
    # Prepare candidate arrays.
    # ------------------------------------------------------

    predictions, metadata = (
        build_candidate_predictions(
            configurations
        )
    )

    inner_fit_records = []

    inner_prediction_records = []

    training_warnings = []

    weight_records = []

    optimization_records = []

    resumed_models = 0

    completed_new_fits = 0

    # ------------------------------------------------------
    # Five outer-fold cross-fitting experiments.
    # ------------------------------------------------------

    for outer_fold in range(1, 6):

        print("\n" + "=" * 70)

        print(
            f"OUTER FOLD {outer_fold}/5"
        )

        print("=" * 70)

        train_positions = np.flatnonzero(
            folds != outer_fold
        )

        validation_positions = np.flatnonzero(
            folds == outer_fold
        )

        inner_predictions = {}

        shared_inner_assignments = None

        for alias, model_id in alias_map.items():

            result, restored = (
                crossfit_outer_model(
                    alias,

                    outer_fold,

                    feature_sets,

                    y,

                    folds,

                    parameter_map[
                        (outer_fold, alias)
                    ],

                    signature,

                    args.resume
                )
            )

            if restored:

                resumed_models += 1

            else:

                completed_new_fits += 3

            inner_predictions[alias] = (
                np.asarray(
                    result["Predictions"],
                    dtype=float
                )
            )

            assignments = np.asarray(
                result["Inner_Folds"],
                dtype=int
            )

            require(
                len(assignments)
                == len(train_positions),

                "Inner assignment length mismatch"
            )

            if shared_inner_assignments is None:

                shared_inner_assignments = (
                    assignments
                )

            else:

                require(
                    np.array_equal(
                        assignments,
                        shared_inner_assignments
                    ),

                    "Different inner folds "
                    "across base models"
                )

            inner_fit_records.extend(
                result["Fit_Records"]
            )

            training_warnings.extend(
                result["Warnings"]
            )

            inner_prediction_records.append(
                pd.DataFrame({
                    "Outer_Fold": outer_fold,

                    "Inner_Fold": assignments,

                    "Alias": alias,

                    "Model_ID": model_id,

                    ec.ROW: train_positions,

                    ec.PRICE: (
                        y[train_positions]
                    ),

                    ec.PRED: (
                        inner_predictions[alias]
                    )
                })
            )

        # --------------------------------------------------
        # Optimize weights using inner OOF only.
        # --------------------------------------------------

        inner_y = y[train_positions]

        for ensemble_id, aliases in (
            configurations.items()
        ):

            train_matrix = np.column_stack([
                inner_predictions[alias]

                for alias in aliases
            ])

            # These historical predictions are used
            # only when applying the learned weights.

            outer_matrix = np.column_stack([
                base[alias_map[alias]][
                    validation_positions
                ]

                for alias in aliases
            ])

            for method in METHODS:

                model_id = candidate_id(
                    ensemble_id,
                    method
                )

                weights, diagnostics = (
                    optimize_weights(
                        train_matrix,
                        inner_y,
                        method
                    )
                )

                if method == "Equal":

                    outer_predictions = np.mean(
                        outer_matrix,
                        axis=1
                    )

                else:

                    outer_predictions = (
                        outer_matrix @ weights
                    )

                predictions[model_id][
                    validation_positions
                ] = outer_predictions

                optimization_records.append({
                    "Outer_Fold": outer_fold,

                    "Model_ID": model_id,

                    "Base_Ensemble_ID": (
                        ensemble_id
                    ),

                    "Weighting_Method": method,

                    "Weight_Training_Records": (
                        len(train_positions)
                    ),

                    "Outer_Validation_Records": (
                        len(validation_positions)
                    ),

                    **diagnostics
                })

                for alias, weight in zip(
                    aliases,
                    weights
                ):

                    weight_records.append({
                        "Outer_Fold": outer_fold,

                        "Model_ID": model_id,

                        "Base_Ensemble_ID": (
                            ensemble_id
                        ),

                        "Weighting_Method": method,

                        "Alias": alias,

                        "Component_Model_ID": (
                            alias_map[alias]
                        ),

                        "Weight": float(weight)
                    })

        save_csv(
            inner_fit_records,
            "progress_inner_fit_records.csv"
        )

        save_csv(
            weight_records,
            "progress_fold_weights.csv"
        )

        save_csv(
            optimization_records,
            "progress_weight_optimization.csv"
        )

        print(
            f"Outer fold {outer_fold} completed."
        )

    # ------------------------------------------------------
    # Consolidate results.
    # ------------------------------------------------------

    inner_fits = pd.DataFrame(
        inner_fit_records
    )

    inner_oof = pd.concat(
        inner_prediction_records,
        ignore_index=True
    )

    weights = pd.DataFrame(
        weight_records
    )

    optimization = pd.DataFrame(
        optimization_records
    )

    warning_table = pd.DataFrame(
        training_warnings,

        columns=[
            "Outer_Fold",
            "Inner_Fold",
            "Alias",
            "Category",
            "Message"
        ]
    )

    (
        ranking,
        fold_results,
        weighted_oof
    ) = summarize_ensembles(
        predictions,
        metadata,
        y,
        folds
    )

    equal_controls = ranking.loc[
        ranking["Weighting_Method"]
        == "Equal"
    ].copy()

    learned = ranking.loc[
        ranking["Weighting_Method"]
        != "Equal"
    ].copy()

    equal_reproduction = (
        ec.reproduce_results(
            equal_controls,
            historical_ranking
        )
    )

    segments = ec.analyze_segments(
        predictions,
        y
    )

    paired = paired_comparisons(
        predictions,
        metadata,
        y,
        folds
    )

    # ------------------------------------------------------
    # Weight stability analysis.
    # ------------------------------------------------------

    stability = (
        weights.groupby(
            [
                "Model_ID",
                "Weighting_Method",
                "Alias",
                "Component_Model_ID"
            ],

            as_index=False
        )
        .agg(
            Mean_Weight=(
                "Weight",
                "mean"
            ),

            SD_Weight=(
                "Weight",
                "std"
            ),

            Minimum_Weight=(
                "Weight",
                "min"
            ),

            Maximum_Weight=(
                "Weight",
                "max"
            ),

            Folds=(
                "Outer_Fold",
                "nunique"
            )
        )
    )

    method_records = []

    for method, group in ranking.groupby(
        "Weighting_Method"
    ):

        best = group.sort_values(
            "Mean_MAE_INR"
        ).iloc[0]

        method_records.append({
            "Weighting_Method": method,

            "Candidates": len(group),

            "Best_Model_ID": best["Model_ID"],

            "Best_MAE_INR": (
                best["Mean_MAE_INR"]
            ),

            "Mean_Candidate_MAE_INR": (
                group["Mean_MAE_INR"].mean()
            ),

            "Best_Premium_MAE_INR": (
                group["Premium_MAE_INR"].min()
            ),

            "Best_OOF_RMSE_INR": (
                group["OOF_RMSE_INR"].min()
            )
        })

    method_summary = pd.DataFrame(
        method_records
    ).sort_values(
        "Best_MAE_INR"
    )

    best = ranking.iloc[0]

    best_learned = learned.iloc[0]

    best_control = equal_controls.iloc[0]

    best_premium = ranking.sort_values(
        [
            "Premium_MAE_INR",
            "Mean_MAE_INR"
        ]
    ).iloc[0]

    best_rmse = ranking.sort_values(
        [
            "OOF_RMSE_INR",
            "Mean_MAE_INR"
        ]
    ).iloc[0]

    # ------------------------------------------------------
    # Final validation.
    # ------------------------------------------------------

    tests = {
        "Expected training records":
            len(y) == 5540,

        "Eight optimized base models":
            len(alias_map) == 8,

        "Forty verified model constructors":
            len(constructor_audit) == 40,

        "Model constructor tests passed":
            constructor_audit["Passed"].all(),

        "Base historical benchmarks reproduced":
            base_audit["Passed"].all(),

        "Ten ensemble configurations":
            len(configurations) == 10,

        "Complete inner model fits":
            len(inner_fits) == 120,

        "No inner split overlap":
            (inner_fits["Inner_Overlap"] == 0).all(),

        "No outer validation leakage":
            (
                inner_fits[
                    "Outer_Validation_Overlap"
                ] == 0
            ).all(),

        "Complete inner OOF records":
            len(inner_oof) == 177280,

        "Unique inner prediction records":
            not inner_oof.duplicated(
                [
                    "Outer_Fold",
                    "Alias",
                    ec.ROW
                ]
            ).any(),

        "Inner OOF fold coverage":
            (
                inner_oof.groupby(
                    [
                        "Outer_Fold",
                        "Alias"
                    ]
                ).size() == 4432
            ).all(),

        "Inner OOF actual target alignment":
            np.allclose(
                inner_oof[ec.PRICE],
                y[
                    inner_oof[ec.ROW]
                    .to_numpy(dtype=int)
                ],
                rtol=0,
                atol=1e-6
            ),

        "Inner OOF excludes outer validation":
            (
                folds[
                    inner_oof[ec.ROW]
                    .to_numpy(dtype=int)
                ]
                != inner_oof[
                    "Outer_Fold"
                ].to_numpy()
            ).all(),

        "Finite inner OOF prices":
            np.isfinite(
                inner_oof[ec.PRED]
            ).all(),

        "Positive inner OOF prices":
            (inner_oof[ec.PRED] > 0).all(),

        "Expected weight solutions":
            len(optimization) == 250,

        "Expected five solutions per candidate":
            (
                optimization.groupby(
                    "Model_ID"
                )["Outer_Fold"]
                .nunique() == 5
            ).all(),

        "Expected learned weight solutions":
            (
                optimization["Weighting_Method"]
                != "Equal"
            ).sum() == 200,

        "All solvers successful":
            optimization["Solver_Success"].all(),

        "Nonnegative weights":
            (weights["Weight"] >= 0).all(),

        "Weights sum to one":
            np.allclose(
                weights.groupby(
                    [
                        "Model_ID",
                        "Outer_Fold"
                    ]
                )["Weight"].sum(),
                1
            ),

        "Weight learning objective improvement":
            (
                optimization["Objective_Reduction"]
                >= -1e-6
            ).all(),

        "Expected fifty ensemble candidates":
            len(ranking) == 50,

        "Expected ten equal-weight controls":
            len(equal_controls) == 10,

        "Expected forty learned candidates":
            len(learned) == 40,

        "All equal-weight controls reproduced":
            equal_reproduction["Passed"].all(),

        "Previous best equal ensemble reproduced":
            close(
                best_control["Mean_MAE_INR"],
                ec.EXPECTED_CURRENT_MAE
            ),

        "Complete weighted OOF predictions":
            len(weighted_oof) == 277000,

        "Unique weighted OOF rows":
            not weighted_oof.duplicated(
                [
                    "Model_ID",
                    ec.ROW
                ]
            ).any(),

        "All candidates have full OOF coverage":
            (
                weighted_oof.groupby(
                    "Model_ID"
                ).size() == 5540
            ).all(),

        "Weighted OOF fold alignment":
            np.array_equal(
                weighted_oof["Fold"],
                folds[
                    weighted_oof[ec.ROW]
                    .to_numpy(dtype=int)
                ]
            ),

        "Weighted OOF price alignment":
            np.allclose(
                weighted_oof[ec.PRICE],
                y[
                    weighted_oof[ec.ROW]
                    .to_numpy(dtype=int)
                ],
                rtol=0,
                atol=1e-6
            ),

        "Finite weighted predictions":
            np.isfinite(
                weighted_oof[ec.PRED]
            ).all(),

        "Positive weighted predictions":
            (
                weighted_oof[ec.PRED] > 0
            ).all(),

        "Residual reconstruction":
            np.allclose(
                weighted_oof["Residual_INR"],
                weighted_oof[ec.PRICE]
                - weighted_oof[ec.PRED]
            ),

        "Complete fold results":
            len(fold_results) == 250,

        "Complete price segment results":
            len(segments) == 250,

        "Price segment record coverage":
            (
                segments.groupby(
                    "Model_ID"
                )["Records"].sum() == N
            ).all(),

        "Complete paired comparisons":
            len(paired) == 40,

        "All source fingerprints unchanged":
            fingerprints
            == ec.fingerprint(paths)
    }

    validation = pd.DataFrame([
        {
            "Test": name,

            "Passed": bool(passed)
        }

        for name, passed in tests.items()
    ])

    save_csv(
        validation,
        "weighted_validation.csv"
    )

    require(
        validation["Passed"].all(),
        "Final validation failed: "
        + str(
            validation.loc[
                ~validation["Passed"],
                "Test"
            ].tolist()
        )
    )

    # ------------------------------------------------------
    # Save experiment reports.
    # ------------------------------------------------------

    outputs = {
        "weighted_model_ranking.csv":
            ranking,

        "learned_weight_model_ranking.csv":
            learned,

        "equal_weight_controls.csv":
            equal_controls,

        "equal_weight_reproduction.csv":
            equal_reproduction,

        "weighted_oof_predictions.csv":
            weighted_oof,

        "weighted_fold_results.csv":
            fold_results,

        "weighted_price_segment_metrics.csv":
            segments,

        "fold_weight_solutions.csv":
            weights,

        "weight_optimization_diagnostics.csv":
            optimization,

        "weight_stability.csv":
            stability,

        "weighting_method_summary.csv":
            method_summary,

        "paired_weighting_comparisons.csv":
            paired,

        "base_inner_fit_records.csv":
            inner_fits,

        "base_inner_oof_predictions.csv":
            inner_oof,

        "training_warnings.csv":
            warning_table
    }

    for filename, frame in outputs.items():

        save_csv(
            frame,
            filename
        )

    save_csv(
        [
            {
                "Relative_Path": path,

                "SHA256": digest
            }

            for path, digest
            in fingerprints.items()
        ],
        "weighted_source_manifest.csv"
    )

    create_figures(
        ranking,
        method_summary,
        weights,
        stability,
        fold_results,
        segments
    )

    # ------------------------------------------------------
    # Final summary.
    # ------------------------------------------------------

    best_learned_mae = float(
        best_learned["Mean_MAE_INR"]
    )

    control_mae = float(
        best_control["Mean_MAE_INR"]
    )

    require(
        fingerprints
        == ec.fingerprint(paths),
        "Source changed during report generation"
    )

    summary = {
        "Experiment": EXPERIMENT,

        "Training Records": N,

        "Optimized Base Models": 8,

        "Outer Folds": OUTER_FOLDS,

        "Inner Folds": INNER_FOLDS,

        "Ensemble Configurations": len(
            configurations
        ),

        "Weighting Methods": len(METHODS),

        "Learned Weighting Methods": (
            len(METHODS) - 1
        ),

        "Completed Base Model Fits": len(
            inner_fits
        ),

        "New Completed Fits This Run": (
            completed_new_fits
        ),

        "Restored Model Checkpoints": (
            resumed_models
        ),

        "Base Inner OOF Predictions": len(
            inner_oof
        ),

        "Learned Weight Solutions": int(
            (
                optimization["Weighting_Method"]
                != "Equal"
            ).sum()
        ),

        "Total Weight Solutions": len(
            optimization
        ),

        "Equal-Weight Controls": len(
            equal_controls
        ),

        "Learned Ensemble Candidates": len(
            learned
        ),

        "Total Ensemble Candidates": len(
            ranking
        ),

        "Candidate OOF Predictions": len(
            weighted_oof
        ),

        "Best Equal-Weight Model": (
            best_control["Model_ID"]
        ),

        "Best Equal-Weight MAE INR": control_mae,

        "Best Learned Ensemble": (
            best_learned["Model_ID"]
        ),

        "Best Learned Ensemble MAE INR": (
            best_learned_mae
        ),

        "Best Learned Ensemble RMSE INR": (
            best_learned["OOF_RMSE_INR"]
        ),

        "Best Learned Ensemble OOF R2": (
            best_learned["OOF_R2"]
        ),

        "Best Learned Ensemble MAPE Percentage": (
            best_learned["OOF_MAPE_Percentage"]
        ),

        "Best Learned Ensemble Premium MAE INR": (
            best_learned["Premium_MAE_INR"]
        ),

        "Best Learned Ensemble Signed Bias INR": (
            best_learned["Mean_Error_INR"]
        ),

        "Best Learned Ensemble Within 20 Percent": (
            best_learned["Within_20_Percent"]
        ),

        "Best Learned Ensemble Severe Error Percentage": (
            best_learned["Severe_Error_Percentage"]
        ),

        "Improvement vs Best Equal Percentage": (
            100
            * (
                1
                - best_learned_mae / control_mae
            )
        ),

        "Beats Best Equal-Weight Benchmark": (
            best_learned_mae < control_mae
        ),

        "Current Overall Leader": (
            best["Model_ID"]
        ),

        "Current Overall MAE INR": (
            best["Mean_MAE_INR"]
        ),

        "Best Premium Candidate": (
            best_premium["Model_ID"]
        ),

        "Minimum Premium MAE INR": (
            best_premium["Premium_MAE_INR"]
        ),

        "Best RMSE Candidate": (
            best_rmse["Model_ID"]
        ),

        "Minimum OOF RMSE INR": (
            best_rmse["OOF_RMSE_INR"]
        ),

        "Equal-Weight Reproduction Checks": int(
            equal_reproduction["Passed"].sum()
        ),

        "Validation Tests Passed": int(
            validation["Passed"].sum()
        ),

        "Training Warning Records": len(
            warning_table
        ),

        "Research Figures Generated": 8,

        "Source Fingerprints Verified": len(
            fingerprints
        ),

        "Outer Base Predictions Reused": True,

        "Dataset Modified": False,

        "Previous Reports Modified": False,

        "Reserved Test Dataset Accessed": False,

        "Stacking Performed": False,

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
        "weighted_experiment_summary.csv"
    )

    report_text = (
        "# Constrained Weighted Ensemble Optimization\n\n"

        "## Experiment Summary\n\n"

        + "\n".join(
            f"- **{key}:** {value}"
            for key, value in summary.items()
        )

        + "\n\n"

        "## Methodology\n\n"

        "For each outer fold, the previously selected "
        "fold-specific base hyperparameters were "
        "reused to generate three inner-fold "
        "cross-fitted prediction vectors per model. "
        "Weights were optimized exclusively using "
        "outer training observations and subsequently "
        "applied to the saved outer validation "
        "predictions.\n\n"

        "The weight constraints required nonnegative "
        "weights summing to one. MAE and premium-aware "
        "objectives used linear programming, MSE used "
        "constrained numerical minimization, and the "
        "regularized objective penalized L1 deviations "
        "from equal weights.\n\n"

        "## Limitations\n\n"

        "Base hyperparameters were previously selected "
        "using the complete corresponding outer "
        "training fold. They were not independently "
        "retuned inside each new inner training split. "
        "The ensemble configurations were shortlisted "
        "using earlier OOF results. Therefore, the "
        "comparison is exploratory development "
        "evidence and must not be interpreted as "
        "completely independent final evaluation.\n\n"

        "No reserved test data was accessed. "
        "No final production model was saved.\n"
    )

    (
        REPORT
        / "WEIGHTED_ENSEMBLE_OPTIMIZATION_REPORT.md"
    ).write_text(
        report_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "FINAL WEIGHTED ENSEMBLE SUMMARY"
    )

    print("=" * 80)

    print(
        summary_table.to_string(
            index=False
        )
    )

    print("\nTOP 15 ENSEMBLE CANDIDATES")

    print(
        ranking[
            [
                "Rank",

                "Model_ID",

                "Weighting_Method",

                "Mean_MAE_INR",

                "OOF_R2",

                "Premium_MAE_INR"
            ]
        ].head(15).to_string(
            index=False
        )
    )

    print("\nWEIGHTING STRATEGY COMPARISON")

    print(
        method_summary.to_string(
            index=False
        )
    )

    print("\nReports saved to:")

    print(REPORT)

    print(
        "\nReserved test dataset remains untouched."
    )

    print("=" * 80)

    print(
        "PHASE 7.2B COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)


if __name__ == "__main__":

    main()
