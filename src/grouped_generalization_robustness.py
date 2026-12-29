"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 7.2E:
GROUPED CROSS-VALIDATION AND GENERALIZATION ROBUSTNESS

Experiment: E07

Objectives:
    1. Evaluate unseen vehicle model families.
    2. Reproduce historical grouped fold assignments.
    3. Freeze one historical configuration per base learner.
    4. Perform fresh grouped base-model training.
    5. Evaluate leakage-controlled grouped stacking.
    6. Compare random CV and grouped CV performance.
    7. Preserve the reserved test dataset.

Checkpoint support:
    --resume
"""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import sklearn

from sklearn.model_selection import GroupKFold

from sklearn.metrics import mean_absolute_error

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import preprocessing_pipeline as pp
import experiment_config as cfg
import weighted_ensemble_optimization as we
import stacking_ensemble_optimization as sc
import adaptive_ensemble_optimization as ac


# ============================================================
# 2. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "grouped_robustness"
)

CHECKPOINT_DIR = REPORT_DIR / "checkpoints"

FIGURE_DIR = REPORT_DIR / "figures"

GROUP_VALIDATION_PATH = (
    ROOT
    / "reports"
    / "experiments"
    / "grouped_cv_validation.csv"
)

ADAPTIVE_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "adaptive_optimization"
)

N = 5540

OUTER_FOLDS = 5

INNER_FOLDS = 3

EXPECTED_GROUPS = 229

EXPECTED_BASE_FITS = 50

EXPECTED_CANDIDATES = 8

EXPECTED_OOF_ROWS = 44320

GROUP_COLUMN = "brand_model"

TARGET = "selling_price"

MINIMUM_PRICE = 1.0

ROW = sc.ROW

ACTUAL = sc.ACTUAL

PREDICTED = sc.PREDICTED

BASE_CONFIGURATIONS = {
    "Ridge": "F6",
    "GB": "F5",
    "GBRawF2": "F2",
    "CBNative": "F6"
}

BASE_IDS = {
    alias: sc.BASE_MODELS[alias][1]

    for alias in BASE_CONFIGURATIONS
}

ENSEMBLES = {
    "Ridge_GBRawF2_Equal": [
        "Ridge",
        "GBRawF2"
    ],

    "Ridge_GB_GBRawF2_Equal": [
        "Ridge",
        "GB",
        "GBRawF2"
    ],

    "Ridge_GB_GBRawF2_CBNative_Equal": [
        "Ridge",
        "GB",
        "GBRawF2",
        "CBNative"
    ]
}

STACK_COMPONENTS = [
    "Ridge",
    "GBRawF2"
]

STACK_ID = (
    "Ridge_GBRawF2_Stack_Linear"
)

REFERENCE_LEADER = (
    "Ridge_GB_GBRawF2_CBNative_Equal"
)

check = sc.check

require = sc.require


# ============================================================
# 3. OUTPUT AND CHECKPOINT UTILITIES
# ============================================================

def save_csv(frame, name):

    frame.to_csv(
        REPORT_DIR / name,
        index=False
    )


def write_json(path, content):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            content,
            handle,
            indent=2,
            allow_nan=False
        )

    temporary.replace(path)


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8"
    ) as handle:

        return json.load(handle)


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )


# ============================================================
# 4. SOURCE INTEGRITY
# ============================================================

def collect_sources():

    base_sources, sources = (
        ac.collect_sources()
    )

    sources.extend([
        Path(__file__).resolve(),

        GROUP_VALIDATION_PATH,

        ADAPTIVE_DIR
        / "adaptive_experiment_summary.csv",

        ADAPTIVE_DIR
        / "adaptive_validation.csv",

        ADAPTIVE_DIR
        / "adaptive_settings.json",

        ADAPTIVE_DIR
        / "combined_ensemble_ranking.csv",

        ADAPTIVE_DIR
        / "adaptive_source_manifest.csv"
    ])

    # Preserve the complete current Python source
    # architecture, including model constructors.

    sources.extend(
        (ROOT / "src").glob("*.py")
    )

    sources = sorted(
        set(sources)
    )

    for path in sources:

        require(
            path.exists(),

            f"Missing source: {path}"
        )

    return base_sources, sources


# ============================================================
# 5. FREEZE HISTORICAL PARAMETER CONFIGURATIONS
# ============================================================

def freeze_base_parameters():

    checkpoint_directory = (
        sc.WEIGHTED_DIR
        / "checkpoints"
    )

    frozen = {}

    records = []

    for alias in BASE_CONFIGURATIONS:

        historical_parameters = []

        for fold in range(1, 6):

            path = (
                checkpoint_directory
                / f"fold_{fold}_{alias}.json"
            )

            require(
                path.exists(),

                f"Historical checkpoint missing: {path}"
            )

            saved = read_json(path)

            require(
                saved["Alias"] == alias,

                "Historical checkpoint alias mismatch."
            )

            require(
                int(saved["Outer_Fold"]) == fold,

                "Historical checkpoint fold mismatch."
            )

            parameters = saved["Parameters"]

            require(
                isinstance(parameters, dict),

                f"Invalid parameter schema: {alias}"
            )

            historical_parameters.append(
                parameters
            )

        encoded = [
            canonical_json(parameters)

            for parameters in historical_parameters
        ]

        counts = Counter(
            encoded
        )

        maximum_frequency = max(
            counts.values()
        )

        # If tied, use the earliest historical fold
        # containing a most-frequent configuration.

        selected_index = next(
            index

            for index, value in enumerate(encoded)

            if counts[value] == maximum_frequency
        )

        selected = historical_parameters[
            selected_index
        ]

        frozen[alias] = selected

        records.append({
            "Alias": alias,

            "Model_ID": BASE_IDS[alias],

            "Configuration": (
                BASE_CONFIGURATIONS[alias]
            ),

            "Selected_Historical_Fold": (
                selected_index + 1
            ),

            "Selection_Frequency": (
                maximum_frequency
            ),

            "Unique_Historical_Configurations": (
                len(counts)
            ),

            "Parameters_JSON": (
                canonical_json(selected)
            )
        })

        # Construction test only.
        # No fitting is performed here.

        constructed = we.construct_model(
            alias,
            selected
        )

        if alias == "CBNative":

            require(
                isinstance(constructed, tuple)
                and len(constructed) == 2,

                "Native CatBoost constructor invalid."
            )

        else:

            require(
                hasattr(constructed, "fit")
                and hasattr(constructed, "predict"),

                f"Invalid constructor: {alias}"
            )

        print(
            f"[PASS] Frozen {alias}: "
            f"{canonical_json(selected)}"
        )

    check(
        "Four historical parameter configurations frozen",
        len(frozen) == 4
    )

    return (
        frozen,
        pd.DataFrame(records)
    )


# ============================================================
# 6. LOAD TRAINING FEATURES
# ============================================================

def load_training_features():

    data = pd.read_csv(
        sc.TRAINING_PATH
    )

    check(
        "Expected processed training records",
        len(data) == N
    )

    check(
        "Grouping feature available",
        GROUP_COLUMN in data.columns
    )

    check(
        "No missing vehicle group identifiers",
        not data[
            GROUP_COLUMN
        ].isna().any()
    )

    groups = data[
        GROUP_COLUMN
    ].astype(str).to_numpy()

    brands = data[
        "brand"
    ].astype(str).to_numpy()

    check(
        "Expected 229 vehicle model families",
        len(np.unique(groups))
        == EXPECTED_GROUPS
    )

    check(
        "Vehicle group identifiers non-empty",
        all(
            value.strip()
            for value in groups
        )
    )

    y = pd.to_numeric(
        data[TARGET],
        errors="raise"
    ).to_numpy(dtype=float)

    check(
        "Finite positive target prices",
        np.isfinite(y).all()
        and (y > 0).all()
    )

    previous_y, random_folds = (
        sc.load_training_reference()
    )

    check(
        "Historical training target alignment",
        sc.close_values(
            y,
            previous_y
        )
    )

    # Reuse the project's existing feature-selection
    # function rather than redefining F2, F5 and F6.

    prepare_xy = (
        getattr(we, "prepare_xy", None)

        or getattr(pp, "prepare_xy", None)

        or getattr(cfg, "prepare_xy", None)
    )

    require(
        callable(prepare_xy),

        "Historical prepare_xy function unavailable."
    )

    feature_sets = {}

    for configuration in sorted(
        set(BASE_CONFIGURATIONS.values())
    ):

        X, target = prepare_xy(
            data,
            configuration
        )

        X = X.reset_index(
            drop=True
        )

        target = np.asarray(
            target,
            dtype=float
        ).reshape(-1)

        check(
            f"{configuration}: training row alignment",
            len(X) == N
            and sc.close_values(
                target,
                y
            )
        )

        check(
            f"{configuration}: target excluded from features",
            TARGET not in X.columns
        )

        feature_sets[configuration] = X

        print(
            f"[PASS] {configuration}: "
            f"{X.shape[1]} input features"
        )

    return (
        data,
        feature_sets,
        y,
        random_folds,
        groups,
        brands
    )


# ============================================================
# 7. CONSTRUCT GROUP-ISOLATED SPLITS
# ============================================================

def group_count(groups, positions):

    return len(
        np.unique(
            groups[positions]
        )
    )


def create_grouped_splits(groups):

    outer_cv = GroupKFold(
        n_splits=OUTER_FOLDS
    )

    splits = {}

    assignments = np.zeros(
        N,
        dtype=int
    )

    outer_records = []

    inner_records = []

    dummy = np.zeros(N)

    for outer_fold, (train, validation) in enumerate(
        outer_cv.split(
            dummy,
            groups=groups
        ),
        start=1
    ):

        train = np.sort(train)

        validation = np.sort(validation)

        training_groups = set(
            groups[train]
        )

        validation_groups = set(
            groups[validation]
        )

        group_overlap = (
            training_groups
            & validation_groups
        )

        row_overlap = np.intersect1d(
            train,
            validation
        )

        check(
            f"Outer {outer_fold}: no row overlap",
            len(row_overlap) == 0
        )

        check(
            f"Outer {outer_fold}: no group overlap",
            len(group_overlap) == 0
        )

        check(
            f"Outer {outer_fold}: unique validation rows",
            (
                assignments[validation] == 0
            ).all()
        )

        assignments[
            validation
        ] = outer_fold

        outer_records.append({
            "Fold": outer_fold,

            "Training_Records": len(train),

            "Validation_Records": len(validation),

            "Training_Groups": len(
                training_groups
            ),

            "Validation_Groups": len(
                validation_groups
            ),

            "Overlapping_Groups": len(
                group_overlap
            ),

            "Group_Isolation_Passed": True
        })

        inner_cv = GroupKFold(
            n_splits=INNER_FOLDS
        )

        inner_splits = []

        inner_assignments = np.zeros(
            len(train),
            dtype=int
        )

        for inner_fold, (
            local_train,
            local_validation
        ) in enumerate(

            inner_cv.split(
                np.zeros(len(train)),

                groups=groups[train]
            ),

            start=1
        ):

            inner_train = train[
                local_train
            ]

            inner_validation = train[
                local_validation
            ]

            inner_training_groups = set(
                groups[inner_train]
            )

            inner_validation_groups = set(
                groups[inner_validation]
            )

            inner_overlap = (
                inner_training_groups
                & inner_validation_groups
            )

            outer_group_overlap = (
                (
                    inner_training_groups
                    | inner_validation_groups
                )
                & validation_groups
            )

            check(
                (
                    f"Outer {outer_fold}, inner "
                    f"{inner_fold}: group isolation"
                ),

                len(inner_overlap) == 0
            )

            check(
                (
                    f"Outer {outer_fold}, inner "
                    f"{inner_fold}: outer isolation"
                ),

                len(outer_group_overlap) == 0
            )

            require(
                (
                    inner_assignments[
                        local_validation
                    ] == 0
                ).all(),

                "Repeated grouped inner validation rows."
            )

            inner_assignments[
                local_validation
            ] = inner_fold

            inner_splits.append({
                "Inner_Fold": inner_fold,

                "Train": inner_train,

                "Validation": inner_validation,

                "Local_Validation": (
                    local_validation
                )
            })

            inner_records.append({
                "Outer_Fold": outer_fold,

                "Inner_Fold": inner_fold,

                "Training_Records": len(
                    inner_train
                ),

                "Validation_Records": len(
                    inner_validation
                ),

                "Training_Groups": len(
                    inner_training_groups
                ),

                "Validation_Groups": len(
                    inner_validation_groups
                ),

                "Overlapping_Inner_Groups": (
                    len(inner_overlap)
                ),

                "Overlapping_Outer_Groups": (
                    len(outer_group_overlap)
                ),

                "Passed": True
            })

        check(
            f"Outer {outer_fold}: complete inner coverage",
            (
                inner_assignments > 0
            ).all()
        )

        splits[outer_fold] = {
            "Train": train,

            "Validation": validation,

            "Inner_Splits": inner_splits
        }

        print(
            f"[PASS] Grouped fold {outer_fold}: "
            f"{len(train)} training, "
            f"{len(validation)} validation, "
            "0 overlapping groups"
        )

    check(
        "Complete grouped outer validation coverage",
        (assignments > 0).all()
    )

    outer_audit = pd.DataFrame(
        outer_records
    )

    inner_audit = pd.DataFrame(
        inner_records
    )

    # Reproduce the previously established
    # grouped experimental design.

    archived = pd.read_csv(
        GROUP_VALIDATION_PATH
    ).sort_values(
        "Fold"
    )

    columns = [
        "Fold",
        "Training_Records",
        "Validation_Records",
        "Training_Groups",
        "Validation_Groups",
        "Overlapping_Groups"
    ]

    check(
        "Historical grouped fold design reproduced",
        np.array_equal(
            archived[columns].to_numpy(
                dtype=int
            ),

            outer_audit[
                columns
            ].to_numpy(dtype=int)
        )
    )

    return (
        splits,
        assignments,
        outer_audit,
        inner_audit
    )


# ============================================================
# 8. SIGNATURE FOR RESUMABLE EXPERIMENTS
# ============================================================

def create_signature(
    fingerprints,
    frozen,
    assignments
):

    settings = {
        "Experiment": "E07",

        "Sources": fingerprints,

        "Frozen_Parameters": frozen,

        "Grouped_Assignments": (
            assignments.tolist()
        ),

        "Group_Column": GROUP_COLUMN,

        "Outer_Folds": OUTER_FOLDS,

        "Inner_Folds": INNER_FOLDS,

        "Minimum_Price_INR": MINIMUM_PRICE,

        "Python": sys.version,

        "NumPy": np.__version__,

        "Pandas": pd.__version__,

        "Scikit_Learn": sklearn.__version__
    }

    signature = hashlib.sha256(
        canonical_json(
            settings
        ).encode("utf-8")
    ).hexdigest()

    return signature, settings


# ============================================================
# 9. GROUPED BASE-MODEL FITTING
# ============================================================

def fit_base_model(
    alias,
    parameters,
    X,
    y,
    train_positions,
    validation_positions
):

    started = time.perf_counter()

    X_train = X.iloc[
        train_positions
    ]

    X_validation = X.iloc[
        validation_positions
    ]

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter(
            "always"
        )

        model = we.construct_model(
            alias,
            parameters
        )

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

                "Native training index mismatch."
            )

            require(
                validation_processed.index.equals(
                    X_validation.index
                ),

                "Native validation index mismatch."
            )

            categories = list(
                preprocessor.categorical_columns
            )

            require(
                len(categories) == 7,

                "Native categorical feature count mismatch."
            )

            estimator.fit(
                train_processed,

                np.log(
                    y[train_positions]
                ),

                cat_features=categories,

                use_best_model=False
            )

            predictions = np.exp(
                estimator.predict(
                    validation_processed
                )
            )

        else:

            model.fit(
                X_train,

                y[train_positions]
            )

            predictions = model.predict(
                X_validation
            )

    raw = np.asarray(
        predictions,
        dtype=float
    ).reshape(-1)

    require(
        len(raw)
        == len(validation_positions),

        "Grouped prediction count mismatch."
    )

    require(
        np.isfinite(raw).all(),

        f"Non-finite grouped predictions: {alias}"
    )

    warning_rows = [
        {
            "Category": item.category.__name__,

            "Message": str(item.message)
        }

        for item in captured
    ]

    return (
        raw,

        time.perf_counter() - started,

        warning_rows
    )


# ============================================================
# 10. ECONOMIC PREDICTION VALIDITY POLICY
# ============================================================

def enforce_base_prediction_policy(
    alias,
    raw
):

    raw = np.asarray(
        raw,
        dtype=float
    )

    require(
        np.isfinite(raw).all(),

        "Non-finite base predictions."
    )

    corrections = raw <= 0

    if alias != "GBRawF2":

        require(
            not corrections.any(),

            (
                "Non-positive prediction from "
                f"non-raw model: {alias}"
            )
        )

    final = raw.copy()

    final[
        corrections
    ] = MINIMUM_PRICE

    require(
        (final > 0).all(),

        "Prediction correction failed."
    )

    return final, corrections


# ============================================================
# 11. FIT OR RESTORE A GROUPED CHECKPOINT
# ============================================================

def fit_or_restore(
    alias,
    outer_fold,
    inner_fold,
    train_positions,
    validation_positions,
    features,
    frozen,
    y,
    groups,
    signature,
    resume
):

    stage = (
        "Outer"
        if inner_fold == 0
        else "Inner"
    )

    key = (
        f"fold_{outer_fold}_"
        f"inner_{inner_fold}_{alias}"
    )

    path = (
        CHECKPOINT_DIR
        / f"{key}.json"
    )

    overlap = set(
        groups[train_positions]
    ) & set(
        groups[validation_positions]
    )

    require(
        len(overlap) == 0,

        f"Grouped leakage detected: {key}"
    )

    configuration = (
        BASE_CONFIGURATIONS[alias]
    )

    parameters = frozen[alias]

    if path.exists():

        require(
            resume,

            "Checkpoints exist. Use --resume."
        )

        saved = read_json(path)

        require(
            saved["Signature"] == signature,

            f"Checkpoint signature mismatch: {key}"
        )

        require(
            saved["Alias"] == alias,

            f"Checkpoint alias mismatch: {key}"
        )

        require(
            int(saved["Outer_Fold"])
            == outer_fold,

            f"Checkpoint outer fold mismatch: {key}"
        )

        require(
            int(saved["Inner_Fold"])
            == inner_fold,

            f"Checkpoint inner fold mismatch: {key}"
        )

        require(
            canonical_json(
                saved["Parameters"]
            )
            == canonical_json(parameters),

            f"Checkpoint parameter mismatch: {key}"
        )

        require(
            saved["Training_Positions"]
            == train_positions.tolist(),

            f"Checkpoint training rows mismatch: {key}"
        )

        require(
            saved["Validation_Positions"]
            == validation_positions.tolist(),

            f"Checkpoint validation rows mismatch: {key}"
        )

        raw = np.asarray(
            saved["Raw_Predictions"],
            dtype=float
        )

        elapsed = float(
            saved["Fit_Time_Seconds"]
        )

        captured = saved[
            "Warnings"
        ]

        restored = True

    else:

        raw, elapsed, captured = (
            fit_base_model(
                alias,

                parameters,

                features[configuration],

                y,

                train_positions,

                validation_positions
            )
        )

        # Validate before checkpoint creation.

        enforce_base_prediction_policy(
            alias,
            raw
        )

        saved = {
            "Signature": signature,

            "Alias": alias,

            "Outer_Fold": outer_fold,

            "Inner_Fold": inner_fold,

            "Parameters": parameters,

            "Training_Positions": (
                train_positions.tolist()
            ),

            "Validation_Positions": (
                validation_positions.tolist()
            ),

            "Raw_Predictions": raw.tolist(),

            "Fit_Time_Seconds": elapsed,

            "Warnings": captured
        }

        write_json(
            path,
            saved
        )

        restored = False

    require(
        len(raw)
        == len(validation_positions),

        f"Invalid checkpoint prediction count: {key}"
    )

    final, mask = (
        enforce_base_prediction_policy(
            alias,
            raw
        )
    )

    fold_mae = mean_absolute_error(
        y[validation_positions],

        final
    )

    record = {
        "Checkpoint_ID": key,

        "Stage": stage,

        "Alias": alias,

        "Model_ID": BASE_IDS[alias],

        "Outer_Fold": outer_fold,

        "Inner_Fold": inner_fold,

        "Training_Records": len(
            train_positions
        ),

        "Validation_Records": len(
            validation_positions
        ),

        "Training_Groups": group_count(
            groups,
            train_positions
        ),

        "Validation_Groups": group_count(
            groups,
            validation_positions
        ),

        "Overlapping_Groups": 0,

        "MAE_INR": float(fold_mae),

        "Prediction_Corrections": int(
            mask.sum()
        ),

        "Fit_Time_Seconds": elapsed,

        "Restored": restored
    }

    corrections = []

    for local_index in np.flatnonzero(
        mask
    ):

        corrections.append({
            "Stage": stage,

            "Alias": alias,

            "Outer_Fold": outer_fold,

            "Inner_Fold": inner_fold,

            ROW: int(
                validation_positions[
                    local_index
                ]
            ),

            "Original_Prediction_INR": float(
                raw[local_index]
            ),

            "Corrected_Prediction_INR": (
                MINIMUM_PRICE
            )
        })

    warning_records = [
        {
            "Stage": stage,

            "Alias": alias,

            "Outer_Fold": outer_fold,

            "Inner_Fold": inner_fold,

            **item
        }

        for item in captured
    ]

    status = (
        "RESTORED"
        if restored
        else "TRAINED"
    )

    print(
        f"[{status}] Outer {outer_fold} | "
        f"Inner {inner_fold} | {alias} | "
        f"MAE INR {fold_mae:,.2f}"
    )

    if mask.any():

        print(
            f"[AUDIT] {int(mask.sum())} "
            "non-positive raw predictions corrected."
        )

    return (
        final,
        record,
        corrections,
        warning_records
    )


# ============================================================
# 12. EXECUTE GROUPED CROSS-VALIDATION
# ============================================================

def run_grouped_experiment(
    splits,
    features,
    frozen,
    y,
    groups,
    signature,
    resume
):

    prediction_arrays = {}

    candidate_ids = (
        list(BASE_IDS.values())
        + list(ENSEMBLES)
        + [STACK_ID]
    )

    for model_id in candidate_ids:

        prediction_arrays[model_id] = (
            np.full(N, np.nan)
        )

    fit_records = []

    correction_records = []

    warning_records = []

    coefficient_records = []

    meta_records = []

    for outer_fold, split in splits.items():

        print("\n" + "=" * 72)

        print(
            f"GROUPED OUTER FOLD {outer_fold}/5"
        )

        print("=" * 72)

        train = split[
            "Train"
        ]

        validation = split[
            "Validation"
        ]

        outer_predictions = {}

        # --------------------------------------------
        # A. Four fresh outer base-model fits
        # --------------------------------------------

        for alias in BASE_CONFIGURATIONS:

            (
                p,
                record,
                corrections,
                captured
            ) = fit_or_restore(
                alias,
                outer_fold,
                0,
                train,
                validation,
                features,
                frozen,
                y,
                groups,
                signature,
                resume
            )

            outer_predictions[alias] = p

            fit_records.append(record)

            correction_records.extend(
                corrections
            )

            warning_records.extend(
                captured
            )

            prediction_arrays[
                BASE_IDS[alias]
            ][validation] = p

        # --------------------------------------------
        # B. Equal-weight ensembles
        # --------------------------------------------

        for model_id, components in (
            ENSEMBLES.items()
        ):

            matrix = np.column_stack([
                outer_predictions[alias]

                for alias in components
            ])

            p = matrix.mean(
                axis=1
            )

            prediction_arrays[
                model_id
            ][validation] = p

            print(
                f"[ENSEMBLE] {model_id} | "
                "MAE INR "
                f"{mean_absolute_error(y[validation], p):,.2f}"
            )

        # --------------------------------------------
        # C. Fresh grouped inner OOF predictions
        #    for the two-model Linear stack.
        # --------------------------------------------

        meta_training = np.full(
            (
                len(train),
                len(STACK_COMPONENTS)
            ),

            np.nan
        )

        for inner in split[
            "Inner_Splits"
        ]:

            inner_fold = inner[
                "Inner_Fold"
            ]

            inner_train = inner[
                "Train"
            ]

            inner_validation = inner[
                "Validation"
            ]

            local_validation = inner[
                "Local_Validation"
            ]

            require(
                len(
                    np.intersect1d(
                        np.concatenate([
                            inner_train,
                            inner_validation
                        ]),
                        validation
                    )
                ) == 0,

                "Outer validation rows in grouped inner split."
            )

            for index, alias in enumerate(
                STACK_COMPONENTS
            ):

                (
                    p,
                    record,
                    corrections,
                    captured
                ) = fit_or_restore(
                    alias,
                    outer_fold,
                    inner_fold,
                    inner_train,
                    inner_validation,
                    features,
                    frozen,
                    y,
                    groups,
                    signature,
                    resume
                )

                meta_training[
                    local_validation,
                    index
                ] = p

                fit_records.append(
                    record
                )

                correction_records.extend(
                    corrections
                )

                warning_records.extend(
                    captured
                )

        require(
            np.isfinite(meta_training).all()
            and (
                meta_training > 0
            ).all(),

            "Incomplete grouped meta-training matrix."
        )

        # --------------------------------------------
        # D. Group-isolated Linear meta-learning
        # --------------------------------------------

        meta_validation = np.column_stack([
            outer_predictions[alias]

            for alias in STACK_COMPONENTS
        ])

        meta_result = sc.fit_meta_model(
            STACK_ID + "_Grouped",

            "Linear",

            STACK_COMPONENTS,

            outer_fold,

            meta_training,

            y[train],

            meta_validation
        )

        stack_prediction = meta_result[
            "Predictions"
        ]

        prediction_arrays[
            STACK_ID
        ][validation] = stack_prediction

        coefficient_records.extend(
            meta_result["Coefficients"]
        )

        for item in meta_result[
            "Warnings"
        ]:

            warning_records.append({
                "Stage": "Meta_Outer",

                "Alias": "LinearStack",

                "Outer_Fold": outer_fold,

                "Inner_Fold": 0,

                "Category": item["Category"],

                "Message": item["Message"]
            })

        raw_meta = meta_result[
            "Raw_Predictions"
        ]

        meta_mask = meta_result[
            "Correction_Mask"
        ]

        for local_index in np.flatnonzero(
            meta_mask
        ):

            correction_records.append({
                "Stage": "Meta_Outer",

                "Alias": "LinearStack",

                "Outer_Fold": outer_fold,

                "Inner_Fold": 0,

                ROW: int(
                    validation[
                        local_index
                    ]
                ),

                "Original_Prediction_INR": float(
                    raw_meta[local_index]
                ),

                "Corrected_Prediction_INR": (
                    MINIMUM_PRICE
                )
            })

        meta_records.append({
            "Model_ID": STACK_ID,

            "Outer_Fold": outer_fold,

            "Meta_Training_Records": len(train),

            "Meta_Validation_Records": len(
                validation
            ),

            "Training_MAE_INR": (
                meta_result[
                    "Training_MAE_INR"
                ]
            ),

            "Validation_MAE_INR": float(
                mean_absolute_error(
                    y[validation],

                    stack_prediction
                )
            ),

            "Outer_Corrections": int(
                meta_mask.sum()
            ),

            "Fit_Time_Seconds": (
                meta_result[
                    "Fit_Time_Seconds"
                ]
            )
        })

        print(
            "[STACKING] Grouped Linear | "
            f"MAE INR "
            f"{mean_absolute_error(y[validation], stack_prediction):,.2f}"
        )

    return {
        "Predictions": prediction_arrays,

        "Fit_Records": pd.DataFrame(
            fit_records
        ),

        "Corrections": pd.DataFrame(
            correction_records,

            columns=[
                "Stage",
                "Alias",
                "Outer_Fold",
                "Inner_Fold",
                ROW,
                "Original_Prediction_INR",
                "Corrected_Prediction_INR"
            ]
        ),

        "Warnings": pd.DataFrame(
            warning_records,

            columns=[
                "Stage",
                "Alias",
                "Outer_Fold",
                "Inner_Fold",
                "Category",
                "Message"
            ]
        ),

        "Coefficients": pd.DataFrame(
            coefficient_records
        ),

        "Meta_Records": pd.DataFrame(
            meta_records
        )
    }


# ============================================================
# 13. FAMILY AND BRAND EXPOSURE ANALYSIS
# ============================================================

def brand_exposure(
    splits,
    brands
):

    exposure = np.zeros(
        N,
        dtype=bool
    )

    for split in splits.values():

        training_brands = set(
            brands[
                split["Train"]
            ]
        )

        validation = split[
            "Validation"
        ]

        exposure[validation] = [
            brand in training_brands

            for brand in brands[
                validation
            ]
        ]

    return exposure


def family_metrics(
    predictions,
    y,
    groups
):

    rows = []

    for model_id, p in (
        predictions.items()
    ):

        frame = pd.DataFrame({
            "Brand_Model": groups,

            "Actual_Price": y,

            "Predicted_Price": p,

            "Absolute_Error": np.abs(
                y - p
            )
        })

        for group, selected in (
            frame.groupby(
                "Brand_Model"
            )
        ):

            rows.append({
                "Model_ID": model_id,

                "Brand_Model": group,

                "Records": len(selected),

                "MAE_INR": float(
                    selected[
                        "Absolute_Error"
                    ].mean()
                ),

                "Median_AE_INR": float(
                    selected[
                        "Absolute_Error"
                    ].median()
                ),

                "Mean_Actual_Price_INR": float(
                    selected[
                        "Actual_Price"
                    ].mean()
                ),

                "Mean_Predicted_Price_INR": float(
                    selected[
                        "Predicted_Price"
                    ].mean()
                )
            })

    return pd.DataFrame(rows)


def brand_metrics(
    predictions,
    y,
    exposure
):

    rows = []

    for model_id, p in (
        predictions.items()
    ):

        for seen in [True, False]:

            mask = (
                exposure == seen
            )

            if not mask.any():

                continue

            rows.append({
                "Model_ID": model_id,

                "Brand_Seen_In_Training": seen,

                "Records": int(
                    mask.sum()
                ),

                "MAE_INR": float(
                    mean_absolute_error(
                        y[mask],

                        p[mask]
                    )
                ),

                "MAPE_Percentage": float(
                    (
                        np.abs(
                            p[mask] - y[mask]
                        )
                        / y[mask]
                        * 100
                    ).mean()
                )
            })

    return pd.DataFrame(rows)


# ============================================================
# 14. RANDOM CV VS GROUPED CV COMPARISON
# ============================================================

def compare_validation_schemes(
    grouped_predictions,
    random_predictions,
    y,
    folds,
    groups,
    brands,
    exposure,
    families
):

    comparison = []

    fold_records = []

    oof_frames = []

    for model_id, grouped in (
        grouped_predictions.items()
    ):

        random = random_predictions[
            model_id
        ]

        require(
            np.isfinite(grouped).all()
            and (grouped > 0).all(),

            f"Invalid grouped predictions: {model_id}"
        )

        group_score = sc.metrics(
            y,
            grouped
        )

        random_score = sc.metrics(
            y,
            random
        )

        current_folds = []

        for fold in range(1, 6):

            mask = folds == fold

            score = sc.metrics(
                y[mask],

                grouped[mask]
            )

            current_folds.append(
                score["MAE_INR"]
            )

            fold_records.append({
                "Model_ID": model_id,

                "Grouped_Fold": fold,

                **score
            })

        grouped_mae = group_score[
            "MAE_INR"
        ]

        random_mae = random_score[
            "MAE_INR"
        ]

        family_scores = families.loc[
            families["Model_ID"]
            == model_id
        ]

        comparison.append({
            "Model_ID": model_id,

            "Candidate_Type": (
                "Individual"
                if model_id in BASE_IDS.values()
                else (
                    "Stacking"
                    if model_id == STACK_ID
                    else "Equal_Ensemble"
                )
            ),

            "Random_CV_MAE_INR": random_mae,

            "Grouped_Mean_CV_MAE_INR": float(
                np.mean(current_folds)
            ),

            "Grouped_OOF_MAE_INR": grouped_mae,

            "Grouped_SD_MAE_INR": float(
                np.std(
                    current_folds,
                    ddof=1
                )
            ),

            "MAE_Increase_INR": (
                grouped_mae - random_mae
            ),

            "MAE_Increase_Percentage": (
                100
                * (
                    grouped_mae - random_mae
                )
                / random_mae
            ),

            "Random_CV_RMSE_INR": random_score[
                "RMSE_INR"
            ],

            "Grouped_OOF_RMSE_INR": group_score[
                "RMSE_INR"
            ],

            "Random_OOF_R2": random_score[
                "R2"
            ],

            "Grouped_OOF_R2": group_score[
                "R2"
            ],

            "R2_Reduction": (
                random_score["R2"]
                - group_score["R2"]
            ),

            "Random_MAPE_Percentage": random_score[
                "MAPE_Percentage"
            ],

            "Grouped_MAPE_Percentage": group_score[
                "MAPE_Percentage"
            ],

            "Random_Premium_MAE_INR": random_score[
                "Premium_MAE_INR"
            ],

            "Grouped_Premium_MAE_INR": group_score[
                "Premium_MAE_INR"
            ],

            "Grouped_Mean_Error_INR": group_score[
                "Mean_Error_INR"
            ],

            "Grouped_Within_20_Percent": group_score[
                "Within_20_Percent"
            ],

            "Grouped_Severe_Error_Percentage": group_score[
                "Severe_Error_Percentage"
            ],

            "Grouped_Negative_Predictions": group_score[
                "Negative_Predictions"
            ],

            "Grouped_Zero_Predictions": group_score[
                "Zero_Predictions"
            ],

            "Macro_Family_MAE_INR": float(
                family_scores[
                    "MAE_INR"
                ].mean()
            ),

            "Evaluated_Families": len(
                family_scores
            )
        })

        error = grouped - y

        oof_frames.append(
            pd.DataFrame({
                "Model_ID": model_id,

                ROW: np.arange(N),

                "Grouped_Fold": folds,

                "Brand_Model": groups,

                "Brand": brands,

                "Brand_Seen_In_Training": exposure,

                ACTUAL: y,

                "Random_CV_Prediction_INR": random,

                PREDICTED: grouped,

                "Residual_INR": -error,

                "Error_INR": error,

                "Absolute_Error_INR": (
                    np.abs(error)
                ),

                "Percentage_Error": (
                    np.abs(error)
                    / y
                    * 100
                )
            })
        )

    ranking = pd.DataFrame(
        comparison
    ).sort_values(
        [
            "Grouped_OOF_MAE_INR",
            "Model_ID"
        ]
    ).reset_index(
        drop=True
    )

    ranking.insert(
        0,

        "Rank",

        np.arange(
            1,
            len(ranking) + 1
        )
    )

    return (
        ranking,

        pd.DataFrame(fold_records),

        pd.concat(
            oof_frames,

            ignore_index=True
        )
    )


# ============================================================
# 15. FINAL EXPERIMENT VALIDATION
# ============================================================

def validate_results(
    results,
    comparison,
    fold_results,
    oof,
    families,
    segments,
    folds,
    groups,
    y
):

    fits = results[
        "Fit_Records"
    ]

    meta = results[
        "Meta_Records"
    ]

    corrections = results[
        "Corrections"
    ]

    check(
        "Expected fifty grouped base-model fits",
        len(fits) == 50
    )

    check(
        "Expected twenty outer fits",
        (
            fits["Stage"] == "Outer"
        ).sum() == 20
    )

    check(
        "Expected thirty grouped inner fits",
        (
            fits["Stage"] == "Inner"
        ).sum() == 30
    )

    check(
        "Expected five Linear meta-model fits",
        len(meta) == 5
    )

    check(
        "Fifty unique checkpoint identifiers",
        fits["Checkpoint_ID"].is_unique
    )

    check(
        "All grouped fit checkpoints available",
        len(
            list(
                CHECKPOINT_DIR.glob("*.json")
            )
        ) == 50
    )

    check(
        "No training-validation group overlap",
        (
            fits[
                "Overlapping_Groups"
            ] == 0
        ).all()
    )

    check(
        "Eight grouped research candidates",
        len(comparison) == 8
    )

    check(
        "Forty grouped fold evaluation records",
        len(fold_results) == 40
    )

    check(
        "Expected 44320 grouped OOF predictions",
        len(oof) == 44320
    )

    check(
        "Unique grouped model-row combinations",
        not oof.duplicated(
            ["Model_ID", ROW]
        ).any()
    )

    check(
        "Complete grouped prediction coverage",
        oof.groupby(
            "Model_ID"
        ).size().eq(N).all()
    )

    positions = oof[
        ROW
    ].to_numpy(dtype=int)

    check(
        "Grouped target alignment verified",
        sc.close_values(
            oof[ACTUAL].to_numpy(),

            y[positions]
        )
    )

    check(
        "Grouped fold alignment verified",
        np.array_equal(
            oof[
                "Grouped_Fold"
            ].to_numpy(),

            folds[positions]
        )
    )

    check(
        "Vehicle family alignment verified",
        np.array_equal(
            oof[
                "Brand_Model"
            ].to_numpy(),

            groups[positions]
        )
    )

    check(
        "Each family assigned to exactly one outer fold",
        pd.DataFrame({
            "Group": groups,

            "Fold": folds

        }).groupby(
            "Group"
        )["Fold"].nunique().eq(
            1
        ).all()
    )

    check(
        "Finite positive final predictions",
        np.isfinite(
            oof[PREDICTED]
        ).all()
        and (
            oof[PREDICTED] > 0
        ).all()
    )

    check(
        "Correction count reproduced",
        len(corrections)
        == int(
            fits[
                "Prediction_Corrections"
            ].sum()

            + meta[
                "Outer_Corrections"
            ].sum()
        )
    )

    check(
        "Only raw base or Linear meta predictions corrected",
        corrections[
            "Alias"
        ].isin([
            "GBRawF2",
            "LinearStack"
        ]).all()
    )

    check(
        "Only non-positive predictions corrected",
        (
            corrections[
                "Original_Prediction_INR"
            ] <= 0
        ).all()
    )

    check(
        "Corrected value equals INR 1",
        (
            corrections[
                "Corrected_Prediction_INR"
            ] == MINIMUM_PRICE
        ).all()
    )

    check(
        "Expected 1832 family evaluation records",
        len(families)
        == EXPECTED_GROUPS * 8
    )

    check(
        "Complete family evaluation coverage",
        families.groupby(
            "Model_ID"
        )["Records"].sum().eq(N).all()
    )

    check(
        "Expected eighty price segment comparisons",
        len(segments) == 80
    )

    check(
        "Complete price segment coverage",
        segments.groupby([
            "Model_ID",
            "Validation_Scheme"
        ])["Records"].sum().eq(N).all()
    )

    check(
        "Residual sign reconstruction verified",
        sc.close_values(
            oof["Residual_INR"],

            oof[ACTUAL] - oof[PREDICTED]
        )
    )


# ============================================================
# 16. RESEARCH VISUALIZATIONS
# ============================================================

def save_figure(name):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / name,

        dpi=220,

        bbox_inches="tight"
    )

    plt.close()


def generate_figures(
    comparison,
    fold_results,
    families,
    segments
):

    plt.style.use(
        "seaborn-v0_8-whitegrid"
    )

    # Short identifiers for readable figures.

    labels = {
        BASE_IDS["Ridge"]: "Ridge",

        BASE_IDS["GB"]: "GB Log",

        BASE_IDS["GBRawF2"]: "GB Raw F2",

        BASE_IDS["CBNative"]: "CatBoost",

        "Ridge_GBRawF2_Equal": (
            "2-model Equal"
        ),

        "Ridge_GB_GBRawF2_Equal": (
            "3-model Equal"
        ),

        REFERENCE_LEADER: (
            "4-model Equal"
        ),

        STACK_ID: (
            "2-model Linear Stack"
        )
    }

    names = [
        labels[value]

        for value in comparison[
            "Model_ID"
        ]
    ]

    positions = np.arange(
        len(comparison)
    )

    # Figure 1: Random versus grouped MAE.

    plt.figure(
        figsize=(12, 7)
    )

    plt.barh(
        positions - 0.18,

        comparison[
            "Random_CV_MAE_INR"
        ],

        height=0.36,

        label="Random CV",

        color="#64748b"
    )

    plt.barh(
        positions + 0.18,

        comparison[
            "Grouped_OOF_MAE_INR"
        ],

        height=0.36,

        label="Grouped CV",

        color="#2563eb"
    )

    plt.yticks(
        positions,

        names
    )

    plt.gca().invert_yaxis()

    plt.xlabel(
        "MAE (INR)"
    )

    plt.title(
        "Generalization to Unseen Vehicle Families"
    )

    plt.legend()

    save_figure(
        "01_random_vs_grouped_mae.png"
    )

    # Figure 2: Descriptive MAE increase.

    plt.figure(
        figsize=(11, 6)
    )

    values = comparison[
        "MAE_Increase_Percentage"
    ]

    plt.barh(
        names,

        values,

        color=[
            "#dc2626"
            if value > 0
            else "#16a34a"

            for value in values
        ]
    )

    plt.axvline(
        0,

        color="black"
    )

    plt.xlabel(
        "MAE Change Relative to Historical Random CV (%)"
    )

    plt.title(
        "Grouped Robustness Performance Change"
    )

    save_figure(
        "02_generalization_gap.png"
    )

    # Figure 3: Grouped fold performance.

    best_id = comparison.iloc[0][
        "Model_ID"
    ]

    selected_ids = list(
        dict.fromkeys([
            best_id,

            REFERENCE_LEADER,

            "Ridge_GBRawF2_Equal"
        ])
    )

    plt.figure(
        figsize=(10, 6)
    )

    for model_id in selected_ids:

        selected = fold_results.loc[
            fold_results["Model_ID"]
            == model_id
        ].sort_values(
            "Grouped_Fold"
        )

        plt.plot(
            selected["Grouped_Fold"],

            selected["MAE_INR"],

            marker="o",

            label=labels[model_id]
        )

    plt.xticks(
        range(1, 6)
    )

    plt.xlabel(
        "Grouped Outer Fold"
    )

    plt.ylabel(
        "MAE (INR)"
    )

    plt.title(
        "Grouped Fold Performance Stability"
    )

    plt.legend()

    save_figure(
        "03_grouped_fold_stability.png"
    )

    # Figure 4: Large vehicle family errors.

    selected = families.loc[
        families["Model_ID"]
        == best_id
    ].sort_values(
        "Records",

        ascending=False
    ).head(15).iloc[::-1]

    plt.figure(
        figsize=(12, 8)
    )

    plt.barh(
        selected[
            "Brand_Model"
        ],

        selected[
            "MAE_INR"
        ],

        color="#0d9488"
    )

    plt.xlabel(
        "Grouped MAE (INR)"
    )

    plt.title(
        "Largest Unseen Vehicle Families: Best Grouped Model"
    )

    save_figure(
        "04_vehicle_family_error.png"
    )

    # Figure 5: Price segment generalization.

    selected = segments.loc[
        segments["Model_ID"]
        == best_id
    ]

    pivot = selected.pivot(
        index="Price_Segment",

        columns="Validation_Scheme",

        values="MAE_INR"
    ).reindex(
        sc.PRICE_SEGMENTS
    )

    ax = pivot.plot(
        kind="bar",

        figsize=(11, 6),

        color=[
            "#2563eb",
            "#64748b"
        ]
    )

    ax.set_ylabel(
        "MAE (INR)"
    )

    ax.set_title(
        "Price Segment Generalization Comparison"
    )

    plt.xticks(
        rotation=15
    )

    save_figure(
        "05_grouped_price_segment_comparison.png"
    )

    return 5


# ============================================================
# 17. MAIN EXPERIMENT
# ============================================================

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

    started = time.perf_counter()

    sc.VALIDATION_RECORDS.clear()

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.2E: GROUPED GENERALIZATION ROBUSTNESS"
    )

    print("=" * 80)

    base_sources, sources = collect_sources()

    fingerprints_before = (
        sc.fingerprints(sources)
    )

    check(
        "Previous adaptive validation passed",

        sc.csv_validation_passed(
            ADAPTIVE_DIR
            / "adaptive_validation.csv"
        )
    )

    sc.validate_previous_experiment()

    (
        data,
        features,
        y,
        random_folds,
        groups,
        brands
    ) = load_training_features()

    frozen, parameter_records = (
        freeze_base_parameters()
    )

    (
        splits,
        grouped_folds,
        outer_audit,
        inner_audit
    ) = create_grouped_splits(
        groups
    )

    random_base, base_audit = (
        sc.load_outer_base_predictions(
            base_sources,

            y,

            random_folds
        )
    )

    (
        configurations,
        previous_predictions,
        previous_ranking
    ) = sc.load_reference_ensembles(
        y,

        random_folds,

        random_base
    )

    historical, _ = (
        ac.load_previous_stacking(
            y,

            random_folds,

            previous_predictions
        )
    )

    selected_historical = {
        model_id: random_base[alias]

        for alias, model_id
        in BASE_IDS.items()
    }

    for model_id in (
        list(ENSEMBLES)
        + [STACK_ID]
    ):

        selected_historical[
            model_id
        ] = historical[
            model_id
        ]

    check(
        "All eight random CV reference predictions available",
        len(selected_historical) == 8
    )

    signature, settings = (
        create_signature(
            fingerprints_before,

            frozen,

            grouped_folds
        )
    )

    print("\nPREFLIGHT CHECKS PASSED")

    print(
        f"Training records: {len(data)}"
    )

    print(
        f"Vehicle model families: "
        f"{len(np.unique(groups))}"
    )

    print(
        "Grouped outer folds: 5"
    )

    print(
        "Grouped inner folds: 3"
    )

    print(
        "Base models: 4"
    )

    print(
        "Expected outer base fits: 20"
    )

    print(
        "Expected inner base fits: 30"
    )

    print(
        "Expected Linear meta fits: 5"
    )

    print(
        "Expected evaluated candidates: 8"
    )

    if args.preflight:

        check(
            "Preflight source integrity verified",

            fingerprints_before
            == sc.fingerprints(sources)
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

    CHECKPOINT_DIR.mkdir(
        parents=True,

        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,

        exist_ok=True
    )

    manifest_path = (
        REPORT_DIR
        / "grouped_run_manifest.json"
    )

    existing_checkpoints = list(
        CHECKPOINT_DIR.glob("*.json")
    )

    if existing_checkpoints:

        require(
            args.resume,

            (
                "Previous grouped checkpoints exist. "
                "Use --resume."
            )
        )

    if manifest_path.exists():

        saved_manifest = read_json(
            manifest_path
        )

        require(
            saved_manifest["Signature"]
            == signature,

            "Grouped experiment signature changed."
        )

    else:

        require(
            not existing_checkpoints,

            "Checkpoints exist without a run manifest."
        )

        write_json(
            manifest_path,

            {
                "Signature": signature,

                "Settings": settings
            }
        )

    write_json(
        REPORT_DIR
        / "frozen_base_parameters.json",

        frozen
    )

    save_csv(
        parameter_records,

        "grouped_frozen_parameter_selection.csv"
    )

    save_csv(
        outer_audit,

        "grouped_outer_split_validation.csv"
    )

    save_csv(
        inner_audit,

        "grouped_inner_split_validation.csv"
    )

    save_csv(
        pd.DataFrame({
            ROW: np.arange(N),

            "Brand_Model": groups,

            "Original_Random_Fold": (
                random_folds
            ),

            "Grouped_Fold": (
                grouped_folds
            )
        }),

        "grouped_fold_assignments.csv"
    )

    results = run_grouped_experiment(
        splits,

        features,

        frozen,

        y,

        groups,

        signature,

        args.resume
    )

    predictions = results[
        "Predictions"
    ]

    exposure = brand_exposure(
        splits,

        brands
    )

    families = family_metrics(
        predictions,

        y,

        groups
    )

    brand_analysis = brand_metrics(
        predictions,

        y,

        exposure
    )

    (
        comparison,
        fold_results,
        oof
    ) = compare_validation_schemes(
        predictions,

        selected_historical,

        y,

        grouped_folds,

        groups,

        brands,

        exposure,

        families
    )

    grouped_segments = (
        sc.price_segment_analysis(
            predictions,

            y
        )
    )

    grouped_segments[
        "Validation_Scheme"
    ] = "Grouped_CV"

    random_segments = (
        sc.price_segment_analysis(
            selected_historical,

            y
        )
    )

    random_segments[
        "Validation_Scheme"
    ] = "Random_CV"

    segments = pd.concat([
        grouped_segments,

        random_segments

    ], ignore_index=True)

    validate_results(
        results,

        comparison,

        fold_results,

        oof,

        families,

        segments,

        grouped_folds,

        groups,

        y
    )

    save_csv(
        comparison,

        "grouped_robustness_comparison.csv"
    )

    save_csv(
        fold_results,

        "grouped_fold_results.csv"
    )

    save_csv(
        oof,

        "grouped_oof_predictions.csv"
    )

    save_csv(
        families,

        "grouped_vehicle_family_metrics.csv"
    )

    save_csv(
        brand_analysis,

        "grouped_brand_exposure_metrics.csv"
    )

    save_csv(
        segments,

        "grouped_price_segment_metrics.csv"
    )

    save_csv(
        results["Fit_Records"],

        "grouped_base_fit_records.csv"
    )

    save_csv(
        results["Corrections"],

        "grouped_prediction_corrections.csv"
    )

    save_csv(
        results["Warnings"],

        "grouped_training_warnings.csv"
    )

    save_csv(
        results["Coefficients"],

        "grouped_meta_coefficients.csv"
    )

    save_csv(
        results["Meta_Records"],

        "grouped_meta_fit_records.csv"
    )

    save_csv(
        base_audit,

        "grouped_historical_base_validation.csv"
    )

    figure_count = generate_figures(
        comparison,

        fold_results,

        families,

        segments
    )

    expected_figures = [
        "01_random_vs_grouped_mae.png",

        "02_generalization_gap.png",

        "03_grouped_fold_stability.png",

        "04_vehicle_family_error.png",

        "05_grouped_price_segment_comparison.png"
    ]

    check(
        "Five expected research figures generated",

        all(
            (
                FIGURE_DIR / name
            ).exists()

            for name in expected_figures
        )
    )

    fingerprints_after = (
        sc.fingerprints(sources)
    )

    check(
        "Historical sources unchanged",

        fingerprints_before
        == fingerprints_after
    )

    source_manifest = pd.DataFrame([
        {
            "Source": name,

            "SHA256_Before": digest,

            "SHA256_After": (
                fingerprints_after[name]
            ),

            "Unchanged": (
                digest
                == fingerprints_after[name]
            )
        }

        for name, digest
        in fingerprints_before.items()
    ])

    save_csv(
        source_manifest,

        "grouped_source_manifest.csv"
    )

    validation = pd.DataFrame(
        sc.VALIDATION_RECORDS
    )

    save_csv(
        validation,

        "grouped_validation.csv"
    )

    best = comparison.iloc[0]

    original_leader = comparison.loc[
        comparison["Model_ID"]
        == REFERENCE_LEADER
    ].iloc[0]

    premium_best = comparison.loc[
        comparison[
            "Grouped_Premium_MAE_INR"
        ].idxmin()
    ]

    rmse_best = comparison.loc[
        comparison[
            "Grouped_OOF_RMSE_INR"
        ].idxmin()
    ]

    macro_best = comparison.loc[
        comparison[
            "Macro_Family_MAE_INR"
        ].idxmin()
    ]

    fit_records = results[
        "Fit_Records"
    ]

    restored = int(
        fit_records[
            "Restored"
        ].sum()
    )

    summary = pd.DataFrame([
        ("Experiment", "E07"),

        ("Training Records", N),

        ("Grouping Feature", GROUP_COLUMN),

        ("Vehicle Model Families", EXPECTED_GROUPS),

        ("Outer Grouped Folds", OUTER_FOLDS),

        ("Inner Grouped Folds", INNER_FOLDS),

        ("Frozen Base Configurations", len(frozen)),

        ("Outer Base Model Fits", 20),

        ("Inner Base Model Fits", 30),

        ("Completed Base Model Fits", len(fit_records)),

        ("Restored Base Model Checkpoints", restored),

        (
            "New Base Model Fits This Run",
            len(fit_records) - restored
        ),

        (
            "Linear Meta Model Fits",
            len(results["Meta_Records"])
        ),

        (
            "Evaluated Candidates",
            len(comparison)
        ),

        (
            "Grouped OOF Predictions",
            len(oof)
        ),

        (
            "Best Grouped Model",
            best["Model_ID"]
        ),

        (
            "Best Grouped MAE INR",
            best["Grouped_OOF_MAE_INR"]
        ),

        (
            "Best Grouped RMSE INR",
            best["Grouped_OOF_RMSE_INR"]
        ),

        (
            "Best Grouped R2",
            best["Grouped_OOF_R2"]
        ),

        (
            "Best Grouped MAPE Percentage",
            best["Grouped_MAPE_Percentage"]
        ),

        (
            "Best Grouped Premium MAE INR",
            best["Grouped_Premium_MAE_INR"]
        ),

        (
            "Best Grouped Within 20 Percent",
            best["Grouped_Within_20_Percent"]
        ),

        (
            "Best Grouped Severe Error Percentage",
            best["Grouped_Severe_Error_Percentage"]
        ),

        (
            "Best Grouped Random Reference MAE INR",
            best["Random_CV_MAE_INR"]
        ),

        (
            "Best Grouped MAE Increase Percentage",
            best["MAE_Increase_Percentage"]
        ),

        (
            "Original Ensemble Leader",
            REFERENCE_LEADER
        ),

        (
            "Original Leader Random MAE INR",
            original_leader["Random_CV_MAE_INR"]
        ),

        (
            "Original Leader Grouped MAE INR",
            original_leader["Grouped_OOF_MAE_INR"]
        ),

        (
            "Original Leader Grouped R2",
            original_leader["Grouped_OOF_R2"]
        ),

        (
            "Original Leader MAE Increase Percentage",
            original_leader["MAE_Increase_Percentage"]
        ),

        (
            "Best Grouped Premium Candidate",
            premium_best["Model_ID"]
        ),

        (
            "Minimum Grouped Premium MAE INR",
            premium_best["Grouped_Premium_MAE_INR"]
        ),

        (
            "Best Grouped RMSE Candidate",
            rmse_best["Model_ID"]
        ),

        (
            "Minimum Grouped RMSE INR",
            rmse_best["Grouped_OOF_RMSE_INR"]
        ),

        (
            "Best Macro Family Candidate",
            macro_best["Model_ID"]
        ),

        (
            "Minimum Macro Family MAE INR",
            macro_best["Macro_Family_MAE_INR"]
        ),

        (
            "Unseen Brand Validation Records",
            int((~exposure).sum())
        ),

        (
            "Non-Positive Predictions Corrected",
            len(results["Corrections"])
        ),

        (
            "Training Warning Records",
            len(results["Warnings"])
        ),

        (
            "Family Evaluation Records",
            len(families)
        ),

        (
            "Validation Tests Passed",
            int(validation["Passed"].sum())
        ),

        (
            "Source Fingerprints Verified",
            len(source_manifest)
        ),

        (
            "Research Figures Generated",
            figure_count
        ),

        ("Overlapping Outer Groups", 0),

        ("Overlapping Inner Groups", 0),

        ("Group Hyperparameter Search Performed", False),

        ("Historical Parameter Configurations Reused", True),

        ("Dataset Modified", False),

        ("Previous Reports Modified", False),

        ("Reserved Test Dataset Accessed", False),

        ("Final Model Selected", False),

        ("Production Model Saved", False),

        (
            "Current Run Runtime Seconds",
            time.perf_counter() - started
        )

    ], columns=["Metric", "Value"])

    save_csv(
        summary,

        "grouped_experiment_summary.csv"
    )

    report = f"""
# E07: Grouped Generalization Robustness

## Experimental design

- 5540 training vehicles.
- 229 brand-model families.
- Five outer GroupKFold splits.
- Three inner GroupKFold splits for Linear stacking.
- Twenty outer base-model fits.
- Thirty grouped inner base-model fits.
- Five Linear meta-model fits.
- Eight evaluated configurations.
- Non-positive raw predictions corrected and audited.
- No overlap between training and validation groups.

## Main result

Best grouped model:
{best['Model_ID']}

Grouped MAE:
INR {best['Grouped_OOF_MAE_INR']:,.2f}

Grouped R2:
{best['Grouped_OOF_R2']:.6f}

Historical random CV MAE:
INR {best['Random_CV_MAE_INR']:,.2f}

Descriptive MAE increase:
{best['MAE_Increase_Percentage']:.4f}%

## Methodological limitations

The grouped base-model configurations were frozen
using the most frequently selected historical settings.

The original random CV results used fold-specific
optimized hyperparameters, while grouped CV uses
a single fixed configuration per base learner.

Consequently, the observed MAE differences reflect
both the change in validation scheme and the change
in hyperparameter-selection policy.

The grouped experiment measures conditional robustness
of historically selected models, rather than providing
a completely independent final evaluation.

The brand-model grouping feature is based on the
existing vehicle name parsing methodology.

The reserved test dataset remains untouched.
"""

    (
        REPORT_DIR
        / "GROUPED_ROBUSTNESS_REPORT.md"
    ).write_text(
        report.strip(),

        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "GROUPED GENERALIZATION EXPERIMENT SUMMARY"
    )

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print(
        "\nGROUPED MODEL RANKING"
    )

    print(
        comparison[[
            "Rank",

            "Model_ID",

            "Random_CV_MAE_INR",

            "Grouped_OOF_MAE_INR",

            "MAE_Increase_Percentage",

            "Grouped_OOF_R2"
        ]].to_string(index=False)
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 7.2E COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)

    print(
        "No vehicle model-family overlap."
    )

    print(
        "Reserved test dataset remains untouched."
    )

    print(
        f"\nReports saved to:\n{REPORT_DIR}"
    )


if __name__ == "__main__":

    main()