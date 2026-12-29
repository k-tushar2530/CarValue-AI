"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 7.2D:
ADAPTIVE PRICE-SEGMENT ENSEMBLE OPTIMIZATION

Experiment: E06-D

Research objectives:
    1. Investigate segment-specific ensemble weighting.
    2. Compare hard and soft prediction-based routing.
    3. Investigate premium-aware optimization.
    4. Regularize local weights toward global weights.
    5. Preserve historical cross-validation isolation.
    6. Reuse existing base-model predictions.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.optimize import linprog

from sklearn.metrics import mean_absolute_error

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import stacking_ensemble_optimization as sc


# ============================================================
# 2. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

STACK_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "stacking_optimization"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "adaptive_optimization"
)

FIGURE_DIR = REPORT_DIR / "figures"

N = 5540

PRICE_SCALE = 100000.0

BUDGET_THRESHOLD = 200000.0

PREMIUM_THRESHOLD = 2000000.0

LOWER_TRANSITION_WIDTH = 40000.0

UPPER_TRANSITION_WIDTH = 400000.0

PREMIUM_OBJECTIVE_SHARE = 0.20

REGULARIZATION_RATIO = 0.01

REFERENCE_MAE = 71305.47147525185

REFERENCE_RMSE = 147223.61381278382

REFERENCE_PREMIUM_MAE = 561695.3281728332

REFERENCE_LEADER = (
    "Ridge_GB_GBRawF2_CBNative_Equal"
)

ROW = sc.ROW

ACTUAL = sc.ACTUAL

PREDICTED = sc.PREDICTED

REGIONS = [
    "Budget",
    "Mid_Range",
    "Premium"
]

POOLS = {
    "Ridge_GB_GBRawF2_CBNative": [
        "Ridge",
        "GB",
        "GBRawF2",
        "CBNative"
    ],

    "Ridge_GBRawF2": [
        "Ridge",
        "GBRawF2"
    ]
}

GATES = [
    "Hard",
    "Soft"
]

OBJECTIVES = [
    "MAE",
    "Premium_MAE"
]

check = sc.check

require = sc.require


# ============================================================
# 3. OUTPUT UTILITIES
# ============================================================

def save_csv(frame, name):

    frame.to_csv(
        REPORT_DIR / name,
        index=False
    )


def save_json(content, name):

    with (
        REPORT_DIR / name
    ).open(
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            content,
            handle,
            indent=2,
            allow_nan=False
        )


def rank_frame(frame):

    if "Rank" in frame.columns:

        frame = frame.drop(
            columns="Rank"
        )

    frame = frame.sort_values(
        ["Mean_MAE_INR", "Model_ID"]
    ).reset_index(drop=True)

    frame.insert(
        0,
        "Rank",
        np.arange(1, len(frame) + 1)
    )

    return frame


# ============================================================
# 4. SOURCE INTEGRITY
# ============================================================

def collect_sources():

    base_sources, sources = (
        sc.collect_sources()
    )

    sources.extend([
        Path(__file__).resolve(),

        STACK_DIR
        / "stacking_experiment_summary.csv",

        STACK_DIR
        / "stacking_model_ranking.csv",

        STACK_DIR
        / "combined_ensemble_ranking.csv",

        STACK_DIR
        / "stacking_oof_predictions.csv",

        STACK_DIR
        / "stacking_validation.csv",

        STACK_DIR
        / "stacking_source_manifest.csv",

        STACK_DIR
        / "stacking_settings.json"
    ])

    for path in sources:

        require(
            path.exists(),
            f"Missing source file: {path}"
        )

    return (
        base_sources,
        sorted(set(sources))
    )


# ============================================================
# 5. LOAD PREVIOUS STACKING RESULTS
# ============================================================

def load_previous_stacking(
    y,
    folds,
    previous_predictions
):

    check(
        "Previous stacking validation passed",
        sc.csv_validation_passed(
            STACK_DIR
            / "stacking_validation.csv"
        )
    )

    summary_frame = pd.read_csv(
        STACK_DIR
        / "stacking_experiment_summary.csv"
    )

    summary = dict(
        zip(
            summary_frame["Metric"],
            summary_frame["Value"]
        )
    )

    check(
        "Previous stacking fit count verified",
        int(
            float(
                summary["Meta-Model Fits"]
            )
        ) == 250
    )

    check(
        "Previous reserved dataset remained untouched",
        str(
            summary[
                "Reserved Test Dataset Accessed"
            ]
        ).lower() == "false"
    )

    ranking = pd.read_csv(
        STACK_DIR
        / "combined_ensemble_ranking.csv"
    )

    stacking_oof = pd.read_csv(
        STACK_DIR
        / "stacking_oof_predictions.csv"
    )

    check(
        "Previous combined candidate count",
        len(ranking) == 100
    )

    check(
        "Previous stacking OOF row count",
        len(stacking_oof) == 277000
    )

    check(
        "Unique previous stacking model-row combinations",
        not stacking_oof.duplicated(
            ["Model_ID", ROW]
        ).any()
    )

    historical = previous_predictions.copy()

    for model_id, group in (
        stacking_oof.groupby("Model_ID")
    ):

        historical[model_id] = (
            sc.normalize_outer_predictions(
                group,
                model_id,
                y,
                folds
            )
        )

    check(
        "Complete historical ensemble predictions",
        len(historical) == 100
    )

    check(
        "Exact historical model identifiers",
        set(historical)
        == set(ranking["Model_ID"])
    )

    for record in ranking.itertuples(
        index=False
    ):

        observed_mae = mean_absolute_error(
            y,
            historical[record.Model_ID]
        )

        require(
            sc.close_values(
                observed_mae,
                record.Mean_MAE_INR
            ),
            (
                "Historical MAE reproduction failed: "
                f"{record.Model_ID}"
            )
        )

    check(
        "All 100 historical MAEs reproduced",
        True
    )

    check(
        "Overall benchmark reproduced",
        sc.close_values(
            mean_absolute_error(
                y,
                historical[REFERENCE_LEADER]
            ),
            REFERENCE_MAE
        )
    )

    premium = y >= PREMIUM_THRESHOLD

    historical_premium_mae = min(
        mean_absolute_error(
            y[premium],
            p[premium]
        )
        for p in historical.values()
    )

    check(
        "Best historical premium MAE reproduced",
        sc.close_values(
            historical_premium_mae,
            REFERENCE_PREMIUM_MAE
        )
    )

    print(
        "[PASS] All 100 historical ensemble "
        "configurations verified"
    )

    return historical, ranking


# ============================================================
# 6. PREDICTION-BASED ROUTING
# ============================================================

def price_proxy(matrix):

    matrix = np.asarray(
        matrix,
        dtype=float
    )

    require(
        matrix.ndim == 2,
        "Invalid prediction matrix dimensions."
    )

    require(
        np.isfinite(matrix).all()
        and (matrix > 0).all(),
        "Invalid base-model prediction matrix."
    )

    return matrix.mean(
        axis=1
    )


def hard_gate(proxy):

    proxy = np.asarray(
        proxy,
        dtype=float
    )

    budget = (
        proxy < BUDGET_THRESHOLD
    )

    premium = (
        proxy >= PREMIUM_THRESHOLD
    )

    middle = (
        ~budget & ~premium
    )

    return np.column_stack([
        budget,
        middle,
        premium
    ]).astype(float)


def soft_gate(proxy):

    proxy = np.asarray(
        proxy,
        dtype=float
    )

    lower = np.clip(
        (
            proxy
            - (
                BUDGET_THRESHOLD
                - LOWER_TRANSITION_WIDTH
            )
        )
        / (
            2 * LOWER_TRANSITION_WIDTH
        ),
        0.0,
        1.0
    )

    upper = np.clip(
        (
            proxy
            - (
                PREMIUM_THRESHOLD
                - UPPER_TRANSITION_WIDTH
            )
        )
        / (
            2 * UPPER_TRANSITION_WIDTH
        ),
        0.0,
        1.0
    )

    return np.column_stack([
        1.0 - lower,
        lower - upper,
        upper
    ])


def build_gate(proxy, method):

    if method == "Hard":

        memberships = hard_gate(
            proxy
        )

    elif method == "Soft":

        memberships = soft_gate(
            proxy
        )

    else:

        raise ValueError(
            f"Unknown routing strategy: {method}"
        )

    require(
        np.isfinite(memberships).all(),
        "Non-finite routing memberships."
    )

    require(
        (memberships >= -1e-12).all(),
        "Negative routing memberships."
    )

    require(
        np.allclose(
            memberships.sum(axis=1),
            1.0,
            atol=1e-10
        ),
        "Routing memberships do not sum to one."
    )

    return memberships


def actual_regions(y):

    # Used only for evaluation and diagnostics.
    # Never used for validation-time routing.

    return np.select(
        [
            y < BUDGET_THRESHOLD,
            y < PREMIUM_THRESHOLD
        ],

        [
            "Budget",
            "Mid_Range"
        ],

        default="Premium"
    )


def validate_routing():

    probe = np.array([
        100000.0,
        160000.0,
        200000.0,
        240000.0,
        1000000.0,
        1600000.0,
        2000000.0,
        2400000.0,
        5000000.0
    ])

    hard = build_gate(
        probe,
        "Hard"
    )

    soft = build_gate(
        probe,
        "Soft"
    )

    check(
        "Hard gate produces one-hot memberships",
        np.isin(
            hard,
            [0.0, 1.0]
        ).all()
    )

    check(
        "Hard routing budget threshold verified",
        hard[2, 1] == 1.0
    )

    check(
        "Hard routing premium threshold verified",
        hard[6, 2] == 1.0
    )

    check(
        "Soft lower transition midpoint verified",
        np.allclose(
            soft[2],
            [0.5, 0.5, 0.0]
        )
    )

    check(
        "Soft upper transition midpoint verified",
        np.allclose(
            soft[6],
            [0.0, 0.5, 0.5]
        )
    )

    check(
        "Soft routing extreme regions verified",
        np.allclose(
            soft[0],
            [1.0, 0.0, 0.0]
        )
        and np.allclose(
            soft[-1],
            [0.0, 0.0, 1.0]
        )
    )


# ============================================================
# 7. OPTIMIZATION OBJECTIVES
# ============================================================

def observation_weights(
    y_train,
    objective
):

    y_train = np.asarray(
        y_train,
        dtype=float
    )

    n = len(y_train)

    if objective == "MAE":

        q = np.full(
            n,
            1.0 / n
        )

    elif objective == "Premium_MAE":

        premium = (
            y_train >= PREMIUM_THRESHOLD
        )

        count = int(
            premium.sum()
        )

        require(
            count > 0,
            "No premium training observations."
        )

        q = np.full(
            n,
            (
                1.0
                - PREMIUM_OBJECTIVE_SHARE
            ) / n
        )

        q[premium] += (
            PREMIUM_OBJECTIVE_SHARE
            / count
        )

    else:

        raise ValueError(
            f"Unknown objective: {objective}"
        )

    require(
        np.allclose(
            q.sum(),
            1.0
        ),
        "Observation weights invalid."
    )

    return q


def adaptive_predict(
    matrix,
    memberships,
    weights
):

    matrix = np.asarray(
        matrix,
        dtype=float
    )

    memberships = np.asarray(
        memberships,
        dtype=float
    )

    weights = np.asarray(
        weights,
        dtype=float
    )

    effective_weights = (
        memberships @ weights
    )

    require(
        (effective_weights >= -1e-9).all(),
        "Negative effective ensemble weights."
    )

    require(
        np.allclose(
            effective_weights.sum(axis=1),
            1.0,
            atol=1e-9
        ),
        "Effective ensemble weights do not sum to one."
    )

    predictions = np.sum(
        matrix * effective_weights,
        axis=1
    )

    require(
        np.isfinite(predictions).all()
        and (predictions > 0).all(),
        "Invalid adaptive predictions."
    )

    # A convex combination must remain between
    # the minimum and maximum component predictions.

    require(
        (
            predictions
            >= matrix.min(axis=1) - 1e-5
        ).all(),

        "Prediction below component minimum."
    )

    require(
        (
            predictions
            <= matrix.max(axis=1) + 1e-5
        ).all(),

        "Prediction above component maximum."
    )

    return predictions, effective_weights


# ============================================================
# 8. CONSTRAINED LINEAR PROGRAMMING
# ============================================================

def optimize_segment_weights(
    matrix,
    target,
    memberships,
    q,
    anchor,
    penalty
):

    """
    Minimize:

        Weighted mean absolute error
        + lambda * L1 distance from global anchor

    Subject to:

        Each segment weight >= 0
        Each segment weight <= 1
        Each segment weight vector sums to 1

    Absolute errors are represented using auxiliary
    non-negative linear-programming variables.
    """

    started = time.perf_counter()

    matrix = np.asarray(
        matrix,
        dtype=float
    )

    target = np.asarray(
        target,
        dtype=float
    )

    memberships = np.asarray(
        memberships,
        dtype=float
    )

    q = np.asarray(
        q,
        dtype=float
    )

    anchor = np.asarray(
        anchor,
        dtype=float
    )

    n, m = matrix.shape

    k = memberships.shape[1]

    d = k * m

    require(
        anchor.shape == (k, m),
        "Anchor dimensions incorrect."
    )

    require(
        np.isfinite(anchor).all()
        and (anchor >= 0).all(),
        "Invalid anchor weights."
    )

    require(
        np.allclose(
            anchor.sum(axis=1),
            1.0
        ),
        "Anchor weights do not sum to one."
    )

    scaled_matrix = (
        matrix / PRICE_SCALE
    )

    scaled_target = (
        target / PRICE_SCALE
    )

    # Construct price prediction design matrix.
    # Each segment has its own base-model weights.

    design = (
        memberships[:, :, None]
        * scaled_matrix[:, None, :]
    ).reshape(n, d)

    z = sparse.csr_matrix(
        design
    )

    identity_n = sparse.eye(
        n,
        format="csr"
    )

    identity_d = sparse.eye(
        d,
        format="csr"
    )

    zero_nd = sparse.csr_matrix(
        (n, d)
    )

    zero_dn = sparse.csr_matrix(
        (d, n)
    )

    # Optimization variables:
    #
    # [segment weights, absolute errors,
    #  absolute deviations from anchor weights]

    objective = np.concatenate([
        np.zeros(d),
        q,
        np.full(d, penalty)
    ])

    # Absolute prediction error constraints.

    error_upper = sparse.hstack([
        z,
        -identity_n,
        zero_nd
    ])

    error_lower = sparse.hstack([
        -z,
        -identity_n,
        zero_nd
    ])

    # Absolute deviation constraints.

    deviation_upper = sparse.hstack([
        identity_d,
        zero_dn,
        -identity_d
    ])

    deviation_lower = sparse.hstack([
        -identity_d,
        zero_dn,
        -identity_d
    ])

    a_ub = sparse.vstack([
        error_upper,
        error_lower,
        deviation_upper,
        deviation_lower
    ]).tocsr()

    anchor_flat = anchor.reshape(-1)

    b_ub = np.concatenate([
        scaled_target,
        -scaled_target,
        anchor_flat,
        -anchor_flat
    ])

    # Every segment has weights summing to one.

    segment_constraints = (
        sparse.csr_matrix(
            (
                np.ones(d),

                (
                    np.repeat(
                        np.arange(k),
                        m
                    ),

                    np.arange(d)
                )
            ),

            shape=(k, d)
        )
    )

    a_eq = sparse.hstack([
        segment_constraints,

        sparse.csr_matrix(
            (k, n + d)
        )
    ]).tocsr()

    b_eq = np.ones(k)

    bounds = (
        [(0.0, 1.0)] * d
        + [(0.0, None)] * (n + d)
    )

    result = linprog(
        c=objective,

        A_ub=a_ub,

        b_ub=b_ub,

        A_eq=a_eq,

        b_eq=b_eq,

        bounds=bounds,

        method="highs"
    )

    require(
        result.success,
        (
            "Linear programming failure: "
            f"{result.message}"
        )
    )

    weights = result.x[:d].reshape(
        k,
        m
    )

    require(
        (weights >= -1e-8).all(),
        "Optimizer returned negative weights."
    )

    require(
        np.allclose(
            weights.sum(axis=1),
            1.0,
            atol=1e-8
        ),
        "Optimizer returned invalid weight sums."
    )

    # Only remove numerical round-off.

    weights = np.clip(
        weights,
        0.0,
        1.0
    )

    weights /= weights.sum(
        axis=1,
        keepdims=True
    )

    p, _ = adaptive_predict(
        matrix,
        memberships,
        weights
    )

    anchor_predictions, _ = (
        adaptive_predict(
            matrix,
            memberships,
            anchor
        )
    )

    weighted_error = float(
        np.dot(
            q,
            np.abs(
                p - target
            ) / PRICE_SCALE
        )
    )

    anchor_error = float(
        np.dot(
            q,
            np.abs(
                anchor_predictions - target
            ) / PRICE_SCALE
        )
    )

    deviation = float(
        np.abs(
            weights - anchor
        ).sum()
    )

    penalized_objective = (
        weighted_error
        + penalty * deviation
    )

    require(
        penalized_objective
        <= anchor_error + 1e-6,
        "Optimized objective worse than feasible anchor."
    )

    return {
        "Weights": weights,

        "Weighted_Error_INR": (
            weighted_error * PRICE_SCALE
        ),

        "Anchor_Error_INR": (
            anchor_error * PRICE_SCALE
        ),

        "Regularized_Objective_INR": (
            penalized_objective
            * PRICE_SCALE
        ),

        "Anchor_Deviation_L1": deviation,

        "Optimization_Seconds": (
            time.perf_counter() - started
        ),

        "Solver_Status": int(
            result.status
        ),

        "Solver_Success": bool(
            result.success
        )
    }


# ============================================================
# 9. GLOBAL ANCHOR OPTIMIZATION
# ============================================================

def optimize_global_anchor(
    matrix,
    y_train,
    q
):

    n, m = matrix.shape

    memberships = np.ones(
        (n, 1)
    )

    equal_weights = np.full(
        (1, m),
        1.0 / m
    )

    return optimize_segment_weights(
        matrix=matrix,

        target=y_train,

        memberships=memberships,

        q=q,

        anchor=equal_weights,

        penalty=0.0
    )


# ============================================================
# 10. ADAPTIVE EXPERIMENT
# ============================================================

def run_adaptive_experiment(
    matrices,
    outer_base,
    y
):

    oof_frames = []

    fold_records = []

    weight_records = []

    global_weight_records = []

    optimization_records = []

    routing_records = []

    effective_weight_records = []

    global_fits = 0

    adaptive_fits = 0

    for fold in range(1, 6):

        print("\n" + "=" * 72)

        print(
            f"OUTER FOLD {fold}/5"
        )

        print("=" * 72)

        split = matrices[fold]

        train_positions = split[
            "Train_Positions"
        ]

        validation_positions = split[
            "Validation_Positions"
        ]

        y_train = y[
            train_positions
        ]

        y_validation = y[
            validation_positions
        ]

        require(
            len(
                np.intersect1d(
                    train_positions,
                    validation_positions
                )
            ) == 0,

            "Outer train-validation overlap."
        )

        for pool_id, components in (
            POOLS.items()
        ):

            inner_matrix = split[
                "Inner_Matrix"
            ][components].to_numpy(
                dtype=float
            )

            outer_matrix = np.column_stack([
                outer_base[alias][
                    validation_positions
                ]
                for alias in components
            ])

            require(
                inner_matrix.shape
                == (4432, len(components)),

                "Invalid inner matrix shape."
            )

            require(
                outer_matrix.shape
                == (1108, len(components)),

                "Invalid outer matrix shape."
            )

            # Routing uses predictions only.

            inner_proxy = price_proxy(
                inner_matrix
            )

            outer_proxy = price_proxy(
                outer_matrix
            )

            for objective in OBJECTIVES:

                # Actual target prices are used here
                # only to define the training loss.

                q = observation_weights(
                    y_train,
                    objective
                )

                global_result = (
                    optimize_global_anchor(
                        inner_matrix,
                        y_train,
                        q
                    )
                )

                global_fits += 1

                global_weights = (
                    global_result[
                        "Weights"
                    ][0]
                )

                for alias, weight in zip(
                    components,
                    global_weights
                ):

                    global_weight_records.append({
                        "Pool_ID": pool_id,

                        "Outer_Fold": fold,

                        "Objective": objective,

                        "Alias": alias,

                        "Global_Weight": float(weight),

                        "Inner_Weighted_Error_INR": (
                            global_result[
                                "Weighted_Error_INR"
                            ]
                        )
                    })

                # Use fixed regularization strength
                # based on inner training objective.

                penalty = (
                    REGULARIZATION_RATIO
                    * global_result[
                        "Weighted_Error_INR"
                    ]
                    / PRICE_SCALE
                )

                anchor = np.tile(
                    global_weights,
                    (3, 1)
                )

                for gate_name in GATES:

                    model_id = (
                        f"{pool_id}_Adaptive_"
                        f"{gate_name}_{objective}"
                    )

                    inner_memberships = (
                        build_gate(
                            inner_proxy,
                            gate_name
                        )
                    )

                    outer_memberships = (
                        build_gate(
                            outer_proxy,
                            gate_name
                        )
                    )

                    result = optimize_segment_weights(
                        matrix=inner_matrix,

                        target=y_train,

                        memberships=inner_memberships,

                        q=q,

                        anchor=anchor,

                        penalty=penalty
                    )

                    adaptive_fits += 1

                    weights = result[
                        "Weights"
                    ]

                    # Outer targets are not supplied
                    # to the prediction function.

                    predictions, effective = (
                        adaptive_predict(
                            outer_matrix,
                            outer_memberships,
                            weights
                        )
                    )

                    training_predictions, _ = (
                        adaptive_predict(
                            inner_matrix,
                            inner_memberships,
                            weights
                        )
                    )

                    training_mae = (
                        mean_absolute_error(
                            y_train,
                            training_predictions
                        )
                    )

                    score = sc.metrics(
                        y_validation,
                        predictions
                    )

                    fold_records.append({
                        "Model_ID": model_id,

                        "Base_Ensemble_ID": (
                            pool_id + "_Equal"
                        ),

                        "Global_Reference_ID": (
                            pool_id + "_" + objective
                        ),

                        "Pool_ID": pool_id,

                        "Gate": gate_name,

                        "Objective": objective,

                        "Outer_Fold": fold,

                        "Training_Records": len(
                            train_positions
                        ),

                        "Validation_Records": len(
                            validation_positions
                        ),

                        "Training_MAE_INR": (
                            training_mae
                        ),

                        "Generalization_Gap_INR": (
                            score["MAE_INR"]
                            - training_mae
                        ),

                        **score
                    })

                    optimization_records.append({
                        "Model_ID": model_id,

                        "Outer_Fold": fold,

                        "Gate": gate_name,

                        "Objective": objective,

                        "Global_Inner_Objective_INR": (
                            global_result[
                                "Weighted_Error_INR"
                            ]
                        ),

                        "Adaptive_Inner_Objective_INR": (
                            result[
                                "Weighted_Error_INR"
                            ]
                        ),

                        "Regularized_Objective_INR": (
                            result[
                                "Regularized_Objective_INR"
                            ]
                        ),

                        "Anchor_Deviation_L1": (
                            result[
                                "Anchor_Deviation_L1"
                            ]
                        ),

                        "Regularization_Ratio": (
                            REGULARIZATION_RATIO
                        ),

                        "Regularization_Penalty_INR": (
                            penalty * PRICE_SCALE
                        ),

                        "Solver_Status": (
                            result["Solver_Status"]
                        ),

                        "Solver_Success": (
                            result["Solver_Success"]
                        ),

                        "Optimization_Seconds": (
                            result[
                                "Optimization_Seconds"
                            ]
                        )
                    })

                    for region_index, region in enumerate(
                        REGIONS
                    ):

                        for component_index, alias in enumerate(
                            components
                        ):

                            weight_records.append({
                                "Model_ID": model_id,

                                "Outer_Fold": fold,

                                "Gate": gate_name,

                                "Objective": objective,

                                "Region": region,

                                "Alias": alias,

                                "Segment_Weight": float(
                                    weights[
                                        region_index,
                                        component_index
                                    ]
                                ),

                                "Global_Anchor_Weight": float(
                                    global_weights[
                                        component_index
                                    ]
                                ),

                                "Inner_Membership_Mass": float(
                                    inner_memberships[
                                        :,
                                        region_index
                                    ].sum()
                                ),

                                "Outer_Membership_Mass": float(
                                    outer_memberships[
                                        :,
                                        region_index
                                    ].sum()
                                )
                            })

                    for alias, values in zip(
                        components,
                        effective.T
                    ):

                        effective_weight_records.append({
                            "Model_ID": model_id,

                            "Outer_Fold": fold,

                            "Alias": alias,

                            "Mean_Effective_Weight": float(
                                values.mean()
                            ),

                            "SD_Effective_Weight": float(
                                values.std()
                            ),

                            "Minimum_Effective_Weight": float(
                                values.min()
                            ),

                            "Maximum_Effective_Weight": float(
                                values.max()
                            )
                        })

                    # Routing labels for diagnostics.
                    # Actual regions are calculated only
                    # after predictions are generated.

                    routed_regions = np.array(
                        REGIONS
                    )[
                        outer_memberships.argmax(
                            axis=1
                        )
                    ]

                    observed_regions = (
                        actual_regions(
                            y_validation
                        )
                    )

                    for observed in REGIONS:

                        for routed in REGIONS:

                            count = int(
                                (
                                    (
                                        observed_regions
                                        == observed
                                    )
                                    &
                                    (
                                        routed_regions
                                        == routed
                                    )
                                ).sum()
                            )

                            routing_records.append({
                                "Model_ID": model_id,

                                "Outer_Fold": fold,

                                "Actual_Region": observed,

                                "Routed_Region": routed,

                                "Records": count
                            })

                    error = (
                        predictions - y_validation
                    )

                    oof_frames.append(
                        pd.DataFrame({
                            "Model_ID": model_id,

                            "Base_Ensemble_ID": (
                                pool_id + "_Equal"
                            ),

                            "Global_Reference_ID": (
                                pool_id
                                + "_"
                                + objective
                            ),

                            "Gate": gate_name,

                            "Objective": objective,

                            ROW: validation_positions,

                            "Fold": fold,

                            ACTUAL: y_validation,

                            "Proxy_Price_INR": (
                                outer_proxy
                            ),

                            "Routed_Region": (
                                routed_regions
                            ),

                            "Actual_Region": (
                                observed_regions
                            ),

                            "Budget_Membership": (
                                outer_memberships[:, 0]
                            ),

                            "Mid_Range_Membership": (
                                outer_memberships[:, 1]
                            ),

                            "Premium_Membership": (
                                outer_memberships[:, 2]
                            ),

                            PREDICTED: predictions,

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
                    )

                    print(
                        f"[{adaptive_fits:02d}/40] "
                        f"{model_id} | "
                        f"MAE INR {score['MAE_INR']:,.2f}"
                    )

    return {
        "OOF": pd.concat(
            oof_frames,
            ignore_index=True
        ),

        "Fold_Results": pd.DataFrame(
            fold_records
        ),

        "Segment_Weights": pd.DataFrame(
            weight_records
        ),

        "Global_Weights": pd.DataFrame(
            global_weight_records
        ),

        "Optimization": pd.DataFrame(
            optimization_records
        ),

        "Routing": pd.DataFrame(
            routing_records
        ),

        "Effective_Weights": pd.DataFrame(
            effective_weight_records
        ),

        "Global_Fits": global_fits,

        "Adaptive_Fits": adaptive_fits
    }


# ============================================================
# 11. ADAPTIVE MODEL RANKING
# ============================================================

def create_adaptive_ranking(
    results,
    y,
    folds
):

    rows = []

    predictions = {}

    for model_id, group in (
        results["OOF"].groupby(
            "Model_ID"
        )
    ):

        p = sc.normalize_outer_predictions(
            group,
            model_id,
            y,
            folds
        )

        predictions[model_id] = p

        score = sc.metrics(
            y,
            p
        )

        fold_scores = results[
            "Fold_Results"
        ].loc[
            results[
                "Fold_Results"
            ]["Model_ID"] == model_id
        ]

        mean_mae = float(
            fold_scores[
                "MAE_INR"
            ].mean()
        )

        require(
            sc.close_values(
                mean_mae,
                score["MAE_INR"]
            ),
            "Mean CV MAE and pooled MAE mismatch."
        )

        rows.append({
            "Model_ID": model_id,

            "Candidate_Type": "Adaptive",

            "Base_Ensemble_ID": group[
                "Base_Ensemble_ID"
            ].iloc[0],

            "Global_Reference_ID": group[
                "Global_Reference_ID"
            ].iloc[0],

            "Gate": group[
                "Gate"
            ].iloc[0],

            "Objective": group[
                "Objective"
            ].iloc[0],

            "CV_Folds": len(fold_scores),

            "Mean_MAE_INR": mean_mae,

            "SD_MAE_INR": float(
                fold_scores[
                    "MAE_INR"
                ].std(ddof=1)
            ),

            "Mean_RMSE_INR": float(
                fold_scores[
                    "RMSE_INR"
                ].mean()
            ),

            "Mean_R2": float(
                fold_scores[
                    "R2"
                ].mean()
            ),

            "OOF_MAE_INR": score[
                "MAE_INR"
            ],

            "OOF_RMSE_INR": score[
                "RMSE_INR"
            ],

            "OOF_R2": score[
                "R2"
            ],

            "OOF_MAPE_Percentage": score[
                "MAPE_Percentage"
            ],

            "Premium_MAE_INR": score[
                "Premium_MAE_INR"
            ],

            "Premium_Mean_Error_INR": score[
                "Premium_Mean_Error_INR"
            ],

            "Mean_Error_INR": score[
                "Mean_Error_INR"
            ],

            "Median_AE_INR": score[
                "Median_AE_INR"
            ],

            "Within_20_Percent": score[
                "Within_20_Percent"
            ],

            "Severe_Error_Percentage": score[
                "Severe_Error_Percentage"
            ],

            "Negative_Predictions": score[
                "Negative_Predictions"
            ],

            "Zero_Predictions": score[
                "Zero_Predictions"
            ],

            "Mean_Training_MAE_INR": float(
                fold_scores[
                    "Training_MAE_INR"
                ].mean()
            ),

            "Mean_Generalization_Gap_INR": float(
                fold_scores[
                    "Generalization_Gap_INR"
                ].mean()
            ),

            "MAE_Improvement_vs_Benchmark_Percentage": (
                100
                * (REFERENCE_MAE - mean_mae)
                / REFERENCE_MAE
            ),

            "Beats_Previous_MAE_Benchmark": (
                mean_mae < REFERENCE_MAE
            )
        })

    return (
        rank_frame(
            pd.DataFrame(rows)
        ),
        predictions
    )


# ============================================================
# 12. WEIGHT STABILITY ANALYSIS
# ============================================================

def summarize_weights(weights):

    return (
        weights.groupby(
            [
                "Model_ID",
                "Gate",
                "Objective",
                "Region",
                "Alias"
            ],

            as_index=False
        )

        .agg(
            Mean_Weight=(
                "Segment_Weight",
                "mean"
            ),

            SD_Weight=(
                "Segment_Weight",
                "std"
            ),

            Minimum_Weight=(
                "Segment_Weight",
                "min"
            ),

            Maximum_Weight=(
                "Segment_Weight",
                "max"
            ),

            Mean_Global_Anchor=(
                "Global_Anchor_Weight",
                "mean"
            ),

            Mean_Inner_Membership_Mass=(
                "Inner_Membership_Mass",
                "mean"
            )
        )
    )


# ============================================================
# 13. ROUTING DIAGNOSTICS
# ============================================================

def summarize_routing(oof):

    rows = []

    for model_id, group in (
        oof.groupby("Model_ID")
    ):

        actual_premium = (
            group["Actual_Region"]
            == "Premium"
        ).to_numpy()

        routed_premium = (
            group["Routed_Region"]
            == "Premium"
        ).to_numpy()

        true_positive = int(
            (
                actual_premium
                & routed_premium
            ).sum()
        )

        false_positive = int(
            (
                ~actual_premium
                & routed_premium
            ).sum()
        )

        false_negative = int(
            (
                actual_premium
                & ~routed_premium
            ).sum()
        )

        routed_count = int(
            routed_premium.sum()
        )

        actual_count = int(
            actual_premium.sum()
        )

        precision = (
            100
            * true_positive
            / routed_count
            if routed_count
            else 0.0
        )

        recall = (
            100
            * true_positive
            / actual_count
            if actual_count
            else 0.0
        )

        rows.append({
            "Model_ID": model_id,

            "Actual_Premium_Records": (
                actual_count
            ),

            "Routed_Premium_Records": (
                routed_count
            ),

            "Premium_True_Positives": (
                true_positive
            ),

            "Premium_False_Positives": (
                false_positive
            ),

            "Premium_False_Negatives": (
                false_negative
            ),

            "Premium_Routing_Precision_Percentage": (
                precision
            ),

            "Premium_Routing_Recall_Percentage": (
                recall
            ),

            "Overall_Routing_Agreement_Percentage": (
                100
                * (
                    group["Actual_Region"]
                    == group["Routed_Region"]
                ).mean()
            ),

            "Mean_Premium_Membership": float(
                group[
                    "Premium_Membership"
                ].mean()
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# 14. PAIRED COMPARISONS
# ============================================================

def create_paired_comparisons(
    ranking,
    predictions,
    historical,
    y,
    folds
):

    # Comparison A:
    # Adaptive versus matching equal-weight control.

    equal_paired, equal_folds = (
        sc.paired_comparisons(
            ranking,
            predictions,
            historical,
            y,
            folds
        )
    )

    equal_paired[
        "Reference_Type"
    ] = "Equal_Weight"

    equal_folds[
        "Reference_Type"
    ] = "Equal_Weight"

    # Comparison B:
    # Adaptive versus matching global learned weights.

    global_ranking = ranking.copy()

    global_ranking[
        "Base_Ensemble_ID"
    ] = global_ranking[
        "Global_Reference_ID"
    ]

    global_paired, global_folds = (
        sc.paired_comparisons(
            global_ranking,
            predictions,
            historical,
            y,
            folds
        )
    )

    global_paired[
        "Reference_Type"
    ] = "Global_Learned_Weights"

    global_folds[
        "Reference_Type"
    ] = "Global_Learned_Weights"

    paired = pd.concat([
        equal_paired,
        global_paired
    ], ignore_index=True)

    paired_folds = pd.concat([
        equal_folds,
        global_folds
    ], ignore_index=True)

    return paired, paired_folds


# ============================================================
# 15. VALIDATION
# ============================================================

def validate_results(
    results,
    ranking,
    combined,
    paired,
    paired_folds,
    segments,
    y,
    folds
):

    oof = results["OOF"]

    weights = results[
        "Segment_Weights"
    ]

    optimization = results[
        "Optimization"
    ]

    check(
        "Expected twenty global anchor optimizations",
        results["Global_Fits"] == 20
    )

    check(
        "Expected forty adaptive optimizations",
        results["Adaptive_Fits"] == 40
    )

    check(
        "Eight adaptive configurations available",
        len(ranking) == 8
    )

    check(
        "Expected forty adaptive fold results",
        len(
            results["Fold_Results"]
        ) == 40
    )

    check(
        "Expected 44320 adaptive OOF predictions",
        len(oof) == 44320
    )

    check(
        "Unique adaptive model-row combinations",
        not oof.duplicated(
            ["Model_ID", ROW]
        ).any()
    )

    check(
        "Complete adaptive OOF coverage",
        oof.groupby(
            "Model_ID"
        ).size().eq(5540).all()
    )

    positions = oof[
        ROW
    ].to_numpy(dtype=int)

    check(
        "Valid adaptive row positions",
        (
            (positions >= 0)
            & (positions < N)
        ).all()
    )

    check(
        "Historical target alignment preserved",
        sc.close_values(
            oof[ACTUAL].to_numpy(),
            y[positions]
        )
    )

    check(
        "Historical fold assignments preserved",
        np.array_equal(
            oof["Fold"].to_numpy(),
            folds[positions]
        )
    )

    check(
        "All adaptive predictions finite",
        np.isfinite(
            oof[PREDICTED]
        ).all()
    )

    check(
        "All adaptive predictions positive",
        (
            oof[PREDICTED] > 0
        ).all()
    )

    check(
        "Finite positive prediction proxies",
        np.isfinite(
            oof["Proxy_Price_INR"]
        ).all()
        and (
            oof["Proxy_Price_INR"] > 0
        ).all()
    )

    memberships = oof[[
        "Budget_Membership",
        "Mid_Range_Membership",
        "Premium_Membership"
    ]].to_numpy()

    check(
        "Routing memberships sum to one",
        np.allclose(
            memberships.sum(axis=1),
            1.0,
            atol=1e-9
        )
    )

    check(
        "Routing memberships non-negative",
        (
            memberships >= -1e-10
        ).all()
    )

    # Reconstruct routing exclusively from proxy values.

    for gate_name, group in (
        oof.groupby("Gate")
    ):

        reproduced = build_gate(
            group[
                "Proxy_Price_INR"
            ].to_numpy(),

            gate_name
        )

        observed = group[[
            "Budget_Membership",
            "Mid_Range_Membership",
            "Premium_Membership"
        ]].to_numpy()

        check(
            f"{gate_name} routing reproduced from predictions",
            np.allclose(
                reproduced,
                observed,
                atol=1e-10
            )
        )

    check(
        "Non-negative segment weights",
        (
            weights[
                "Segment_Weight"
            ] >= -1e-9
        ).all()
    )

    segment_weight_sums = (
        weights.groupby([
            "Model_ID",
            "Outer_Fold",
            "Region"
        ])[
            "Segment_Weight"
        ].sum()
    )

    check(
        "Expected 120 segment weight vectors",
        len(segment_weight_sums) == 120
    )

    check(
        "All segment weights sum to one",
        np.allclose(
            segment_weight_sums,
            1.0,
            atol=1e-9
        )
    )

    check(
        "Forty successful adaptive optimization solutions",
        len(optimization) == 40
        and optimization[
            "Solver_Success"
        ].all()
    )

    check(
        "Adaptive regularized objectives no worse than anchors",
        (
            optimization[
                "Regularized_Objective_INR"
            ]
            <= optimization[
                "Global_Inner_Objective_INR"
            ] + 0.11
        ).all()
    )

    check(
        "Residual reconstruction verified",
        sc.close_values(
            oof["Residual_INR"],
            oof[ACTUAL] - oof[PREDICTED]
        )
    )

    check(
        "Expected sixteen paired comparisons",
        len(paired) == 16
    )

    check(
        "Expected eighty paired fold comparisons",
        len(paired_folds) == 80
    )

    check(
        "Expected forty actual price segment records",
        len(segments) == 40
    )

    check(
        "Complete price segment coverage",
        segments.groupby(
            "Model_ID"
        )["Records"].sum().eq(N).all()
    )

    check(
        "Expected 108 combined configurations",
        len(combined) == 108
    )

    check(
        "Combined model identifiers unique",
        combined[
            "Model_ID"
        ].is_unique
    )

    routing_counts = results[
        "Routing"
    ].groupby([
        "Model_ID",
        "Outer_Fold"
    ])["Records"].sum()

    check(
        "Complete routing diagnostic coverage",
        len(routing_counts) == 40
        and routing_counts.eq(1108).all()
    )


# ============================================================
# 16. RESEARCH VISUALIZATIONS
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
    results,
    stability
):

    plt.style.use(
        "seaborn-v0_8-whitegrid"
    )

    # Figure 1: Overall combined ranking.

    top = combined.head(15).iloc[::-1]

    plt.figure(
        figsize=(15, 9)
    )

    plt.barh(
        top["Model_ID"],
        top["Mean_MAE_INR"],
        color=[
            "#16a34a"
            if category == "Adaptive"
            else "#64748b"

            for category in top[
                "Candidate_Type"
            ]
        ]
    )

    plt.axvline(
        REFERENCE_MAE,
        color="red",
        linestyle="--",
        label="Previous best MAE"
    )

    plt.xlabel(
        "Mean CV MAE (INR)"
    )

    plt.title(
        "Combined Ensemble Ranking: 108 Candidates"
    )

    plt.legend()

    save_figure(
        "01_combined_adaptive_ranking.png"
    )

    # Figure 2: Overall-premium trade-off.

    plt.figure(
        figsize=(10, 7)
    )

    for method in GATES:

        group = ranking.loc[
            ranking["Gate"] == method
        ]

        plt.scatter(
            group["Mean_MAE_INR"],
            group["Premium_MAE_INR"],
            s=90,
            label=method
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

    plt.ylabel("Premium MAE (INR)")

    plt.title(
        "Adaptive Overall-Premium Trade-off"
    )

    plt.legend()

    save_figure(
        "02_adaptive_premium_tradeoff.png"
    )

    # Figure 3: Paired equal-weight comparison.

    selected = paired.loc[
        paired["Reference_Type"]
        == "Equal_Weight"
    ].sort_values(
        "Mean_AE_Reduction_INR"
    )

    plt.figure(
        figsize=(15, 7)
    )

    plt.barh(
        selected["Model_ID"],
        selected["Mean_AE_Reduction_INR"],

        color=[
            "#16a34a"
            if value > 0
            else "#dc2626"

            for value in selected[
                "Mean_AE_Reduction_INR"
            ]
        ]
    )

    plt.axvline(
        0,
        color="black"
    )

    plt.xlabel(
        "MAE Reduction vs Matching Equal Ensemble (INR)"
    )

    plt.title(
        "Adaptive Paired Model Comparison"
    )

    save_figure(
        "03_adaptive_paired_comparison.png"
    )

    # Figure 4: Best candidate segment weights.

    best_id = ranking.iloc[0][
        "Model_ID"
    ]

    selected_weights = stability.loc[
        stability["Model_ID"]
        == best_id
    ]

    weight_table = (
        selected_weights.pivot(
            index="Region",
            columns="Alias",
            values="Mean_Weight"
        ).reindex(REGIONS)
    )

    ax = weight_table.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        colormap="tab20"
    )

    ax.set_ylim(
        0,
        1
    )

    ax.set_ylabel(
        "Mean Ensemble Weight"
    )

    ax.set_title(
        "Best Adaptive Model: Segment Weights"
    )

    plt.xticks(
        rotation=0
    )

    save_figure(
        "04_best_adaptive_segment_weights.png"
    )

    # Figure 5: Routing confusion matrix.

    selected_oof = results[
        "OOF"
    ].loc[
        results["OOF"][
            "Model_ID"
        ] == best_id
    ]

    confusion = pd.crosstab(
        selected_oof["Actual_Region"],
        selected_oof["Routed_Region"]
    ).reindex(
        index=REGIONS,
        columns=REGIONS,
        fill_value=0
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.imshow(
        confusion.to_numpy(),
        cmap="Blues"
    )

    for i in range(3):

        for j in range(3):

            value = int(
                confusion.iloc[i, j]
            )

            plt.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > confusion.to_numpy().max() / 2
                    else "black"
                )
            )

    plt.xticks(
        range(3),
        REGIONS
    )

    plt.yticks(
        range(3),
        REGIONS
    )

    plt.xlabel(
        "Prediction-Based Routed Region"
    )

    plt.ylabel(
        "Actual Price Region"
    )

    plt.title(
        "Adaptive Routing Diagnostics"
    )

    plt.colorbar()

    save_figure(
        "05_routing_confusion_matrix.png"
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

    args = parser.parse_args()

    started = time.perf_counter()

    sc.VALIDATION_RECORDS.clear()

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.2D: ADAPTIVE ENSEMBLE OPTIMIZATION"
    )

    print("=" * 80)

    base_sources, source_paths = (
        collect_sources()
    )

    fingerprints_before = (
        sc.fingerprints(
            source_paths
        )
    )

    sc.validate_previous_experiment()

    y, folds = (
        sc.load_training_reference()
    )

    outer_base, base_audit = (
        sc.load_outer_base_predictions(
            base_sources,
            y,
            folds
        )
    )

    matrices, split_audit = (
        sc.load_inner_matrices(
            y,
            folds
        )
    )

    (
        previous_configurations,
        previous_predictions,
        previous_ranking
    ) = sc.load_reference_ensembles(
        y,
        folds,
        outer_base
    )

    historical, historical_ranking = (
        load_previous_stacking(
            y,
            folds,
            previous_predictions
        )
    )

    validate_routing()

    check(
        "Expected 104 actual premium training records",
        int(
            (
                y >= PREMIUM_THRESHOLD
            ).sum()
        ) == 104
    )

    for pool_id, components in (
        POOLS.items()
    ):

        check(
            f"Pool components verified: {pool_id}",
            previous_configurations[
                pool_id + "_Equal"
            ] == components
        )

        for objective in OBJECTIVES:

            check(
                (
                    "Matching global reference available: "
                    f"{pool_id}_{objective}"
                ),

                (
                    pool_id
                    + "_"
                    + objective
                ) in historical
            )

    check(
        "Expected eight adaptive candidates",
        (
            len(POOLS)
            * len(GATES)
            * len(OBJECTIVES)
        ) == 8
    )

    print("\nPREFLIGHT CHECKS PASSED")

    print(
        f"Training records: {len(y)}"
    )

    print(
        "Historical ensemble candidates: 100"
    )

    print(
        "Adaptive candidates: 8"
    )

    print(
        "Global anchor optimizations: 20"
    )

    print(
        "Adaptive weight optimizations: 40"
    )

    print(
        "Additional base-model fits: 0"
    )

    if args.preflight:

        check(
            "Preflight source integrity verified",
            fingerprints_before
            == sc.fingerprints(
                source_paths
            )
        )

        print(
            "Preflight checks passed:",
            len(sc.VALIDATION_RECORDS)
        )

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print(
            "No model or weight optimization performed."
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

    results = run_adaptive_experiment(
        matrices,
        outer_base,
        y
    )

    ranking, predictions = (
        create_adaptive_ranking(
            results,
            y,
            folds
        )
    )

    paired, paired_folds = (
        create_paired_comparisons(
            ranking,
            predictions,
            historical,
            y,
            folds
        )
    )

    combined = rank_frame(
        pd.concat(
            [
                historical_ranking,
                ranking
            ],
            ignore_index=True,
            sort=False
        )
    )

    weight_stability = (
        summarize_weights(
            results[
                "Segment_Weights"
            ]
        )
    )

    routing_summary = (
        summarize_routing(
            results["OOF"]
        )
    )

    segments = (
        sc.price_segment_analysis(
            predictions,
            y
        )
    )

    validate_results(
        results,
        ranking,
        combined,
        paired,
        paired_folds,
        segments,
        y,
        folds
    )

    # Save experiment outputs.

    save_csv(
        results["OOF"],
        "adaptive_oof_predictions.csv"
    )

    save_csv(
        ranking,
        "adaptive_model_ranking.csv"
    )

    save_csv(
        combined,
        "combined_ensemble_ranking.csv"
    )

    save_csv(
        results["Fold_Results"],
        "adaptive_fold_results.csv"
    )

    save_csv(
        results["Segment_Weights"],
        "adaptive_fold_segment_weights.csv"
    )

    save_csv(
        results["Global_Weights"],
        "adaptive_global_anchor_weights.csv"
    )

    save_csv(
        weight_stability,
        "adaptive_weight_stability.csv"
    )

    save_csv(
        results["Effective_Weights"],
        "adaptive_effective_weights.csv"
    )

    save_csv(
        results["Optimization"],
        "adaptive_optimization_diagnostics.csv"
    )

    save_csv(
        results["Routing"],
        "adaptive_routing_confusion.csv"
    )

    save_csv(
        routing_summary,
        "adaptive_routing_summary.csv"
    )

    save_csv(
        paired,
        "adaptive_paired_comparison.csv"
    )

    save_csv(
        paired_folds,
        "adaptive_paired_fold_comparison.csv"
    )

    save_csv(
        segments,
        "adaptive_price_segment_metrics.csv"
    )

    save_csv(
        base_audit,
        "adaptive_base_prediction_validation.csv"
    )

    save_csv(
        split_audit,
        "adaptive_split_validation.csv"
    )

    save_json({
        "Experiment": "E06-D",

        "Training_Records": N,

        "Outer_Folds": 5,

        "Base_Model_Combinations": POOLS,

        "Gate_Methods": GATES,

        "Objectives": OBJECTIVES,

        "Budget_Threshold_INR": (
            BUDGET_THRESHOLD
        ),

        "Premium_Threshold_INR": (
            PREMIUM_THRESHOLD
        ),

        "Lower_Transition_Width_INR": (
            LOWER_TRANSITION_WIDTH
        ),

        "Upper_Transition_Width_INR": (
            UPPER_TRANSITION_WIDTH
        ),

        "Premium_Objective_Share": (
            PREMIUM_OBJECTIVE_SHARE
        ),

        "Regularization_Ratio": (
            REGULARIZATION_RATIO
        ),

        "Prediction_Proxy": (
            "Arithmetic mean of predictions "
            "from the selected base-model pool"
        ),

        "Actual_Price_Used_For_Routing": False,

        "Additional_Base_Model_Fits": 0,

        "Reserved_Test_Dataset_Accessed": False

    }, "adaptive_settings.json")

    figure_count = generate_figures(
        ranking,
        combined,
        paired,
        results,
        weight_stability
    )

    expected_figures = [
        "01_combined_adaptive_ranking.png",

        "02_adaptive_premium_tradeoff.png",

        "03_adaptive_paired_comparison.png",

        "04_best_adaptive_segment_weights.png",

        "05_routing_confusion_matrix.png"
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
        sc.fingerprints(
            source_paths
        )
    )

    check(
        "Historical source integrity preserved",
        fingerprints_before
        == fingerprints_after
    )

    manifest = pd.DataFrame([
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
        manifest,
        "adaptive_source_manifest.csv"
    )

    validation = pd.DataFrame(
        sc.VALIDATION_RECORDS
    )

    save_csv(
        validation,
        "adaptive_validation.csv"
    )

    best = ranking.iloc[0]

    overall = combined.iloc[0]

    premium_best = combined.loc[
        combined[
            "Premium_MAE_INR"
        ].idxmin()
    ]

    adaptive_premium_best = ranking.loc[
        ranking[
            "Premium_MAE_INR"
        ].idxmin()
    ]

    rmse_best = combined.loc[
        combined[
            "OOF_RMSE_INR"
        ].idxmin()
    ]

    improvement = (
        100
        * (
            REFERENCE_MAE
            - best["Mean_MAE_INR"]
        )
        / REFERENCE_MAE
    )

    premium_improvement = (
        100
        * (
            REFERENCE_PREMIUM_MAE
            - adaptive_premium_best[
                "Premium_MAE_INR"
            ]
        )
        / REFERENCE_PREMIUM_MAE
    )

    summary = pd.DataFrame([
        (
            "Experiment",
            "E06-D"
        ),
        (
            "Training Records",
            N
        ),
        (
            "Base Model Pools",
            len(POOLS)
        ),
        (
            "Routing Methods",
            len(GATES)
        ),
        (
            "Optimization Objectives",
            len(OBJECTIVES)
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
            "Global Anchor Optimizations",
            results["Global_Fits"]
        ),
        (
            "Adaptive Weight Optimizations",
            results["Adaptive_Fits"]
        ),
        (
            "Adaptive Candidates",
            len(ranking)
        ),
        (
            "Adaptive OOF Predictions",
            len(results["OOF"])
        ),
        (
            "Historical Ensemble Candidates",
            len(historical_ranking)
        ),
        (
            "Combined Ensemble Candidates",
            len(combined)
        ),
        (
            "Best Adaptive Model",
            best["Model_ID"]
        ),
        (
            "Best Adaptive Gate",
            best["Gate"]
        ),
        (
            "Best Adaptive Objective",
            best["Objective"]
        ),
        (
            "Best Adaptive MAE INR",
            best["Mean_MAE_INR"]
        ),
        (
            "Best Adaptive OOF RMSE INR",
            best["OOF_RMSE_INR"]
        ),
        (
            "Best Adaptive OOF R2",
            best["OOF_R2"]
        ),
        (
            "Best Adaptive MAPE Percentage",
            best["OOF_MAPE_Percentage"]
        ),
        (
            "Best Adaptive Premium MAE INR",
            best["Premium_MAE_INR"]
        ),
        (
            "Best Adaptive Mean Error INR",
            best["Mean_Error_INR"]
        ),
        (
            "Best Adaptive Within 20 Percent",
            best["Within_20_Percent"]
        ),
        (
            "Best Adaptive Severe Error Percentage",
            best["Severe_Error_Percentage"]
        ),
        (
            "Best Adaptive Negative Predictions",
            best["Negative_Predictions"]
        ),
        (
            "Previous Best MAE INR",
            REFERENCE_MAE
        ),
        (
            "Overall MAE Improvement Percentage",
            improvement
        ),
        (
            "Beats Previous MAE Benchmark",
            bool(improvement > 0)
        ),
        (
            "Adaptive Candidates Beating MAE Benchmark",
            int(
                (
                    ranking["Mean_MAE_INR"]
                    < REFERENCE_MAE
                ).sum()
            )
        ),
        (
            "Best Adaptive Premium Model",
            adaptive_premium_best["Model_ID"]
        ),
        (
            "Minimum Adaptive Premium MAE INR",
            adaptive_premium_best[
                "Premium_MAE_INR"
            ]
        ),
        (
            "Premium MAE Improvement Percentage",
            premium_improvement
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
            "Best Overall Premium Candidate",
            premium_best["Model_ID"]
        ),
        (
            "Minimum Overall Premium MAE INR",
            premium_best["Premium_MAE_INR"]
        ),
        (
            "Best Overall RMSE Candidate",
            rmse_best["Model_ID"]
        ),
        (
            "Minimum Overall OOF RMSE INR",
            rmse_best["OOF_RMSE_INR"]
        ),
        (
            "Segment Weight Records",
            len(results["Segment_Weights"])
        ),
        (
            "Paired Comparison Records",
            len(paired)
        ),
        (
            "Validation Tests Passed",
            int(validation["Passed"].sum())
        ),
        (
            "Source Fingerprints Verified",
            len(manifest)
        ),
        (
            "Research Figures Generated",
            figure_count
        ),
        (
            "Actual Price Used For Routing",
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

    ], columns=["Metric", "Value"])

    save_csv(
        summary,
        "adaptive_experiment_summary.csv"
    )

    report = f"""
# E06-D: Adaptive Price-Segment Ensemble

## Experiment design

- Two predefined base-model pools.
- Hard and soft prediction-based routing.
- Overall and premium-aware MAE objectives.
- Twenty global anchor weight optimizations.
- Forty adaptive weight optimizations.
- Non-negative segment weights summing to one.
- L1 regularization toward global weights.
- No additional base-model fitting.

## Results

Best adaptive model: {best['Model_ID']}

Overall MAE: INR {best['Mean_MAE_INR']:,.2f}

OOF RMSE: INR {best['OOF_RMSE_INR']:,.2f}

OOF R2: {best['OOF_R2']:.6f}

MAE improvement versus previous benchmark:
{improvement:.4f}%

Best adaptive premium model:
{adaptive_premium_best['Model_ID']}

Minimum adaptive premium MAE:
INR {adaptive_premium_best['Premium_MAE_INR']:,.2f}

Premium MAE improvement:
{premium_improvement:.4f}%

## Research limitations

- Candidate pools were selected from previous
  exploratory training-set experiments.

- Small premium-region sample sizes may cause
  unstable learned weights.

- Predicted-price routing can misclassify vehicles
  near segment boundaries.

- Premium target prices are used only in the
  training optimization objective and evaluation.

- Actual validation prices are not used for routing.

- Historical base-model hyperparameter selections
  were reused.

- Results remain exploratory cross-validation
  estimates until final held-out evaluation.

- The reserved test dataset remains untouched.
"""

    (
        REPORT_DIR
        / "ADAPTIVE_ENSEMBLE_EXPERIMENT_REPORT.md"
    ).write_text(
        report.strip(),
        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "ADAPTIVE ENSEMBLE EXPERIMENT SUMMARY"
    )

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print(
        "\nADAPTIVE MODEL RANKING"
    )

    print(
        ranking[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "OOF_R2",
            "Premium_MAE_INR"
        ]].to_string(index=False)
    )

    print(
        "\nCOMBINED ENSEMBLE RANKING"
    )

    print(
        combined[[
            "Rank",
            "Model_ID",
            "Candidate_Type",
            "Mean_MAE_INR",
            "OOF_R2"
        ]].head(10).to_string(index=False)
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 7.2D COMPLETED SUCCESSFULLY"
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