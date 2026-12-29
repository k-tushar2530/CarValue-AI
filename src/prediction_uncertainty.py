
"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 10B: PREDICTION UNCERTAINTY

Experiment: E10-B

Approximate prediction intervals using historical
out-of-fold logarithmic error calibration.

No additional model training.
No reserved test dataset access.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from final_prediction_pipeline import (
    require,
    sha256_file,
    read_json,
    write_json,
    verify_manifest
)


# ============================================================
# 1. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

REPORTS = ROOT / "reports"

MODEL_DIR = ROOT / "models" / "final_ensemble"

TRAIN_PATH = (
    ROOT
    / "data"
    / "processed"
    / "train_physics_validated_features.csv"
)

RANDOM_OOF_PATH = (
    REPORTS
    / "ensemble_research"
    / "weighted_optimization"
    / "weighted_oof_predictions.csv"
)

GROUPED_OOF_PATH = (
    REPORTS
    / "ensemble_research"
    / "grouped_robustness"
    / "grouped_oof_predictions.csv"
)

REPORT_DIR = (
    REPORTS
    / "final_prediction_uncertainty"
)

PRIMARY_MODEL = (
    "Ridge_GB_GBRawF2_CBNative_Equal"
)

EXPECTED_MANIFEST_SHA256 = (
    "81bf59606ad56530232f0119e251617a266"
    "7b711e079a0ca4f7069ae642673b0"
)

EXPECTED_RECORDS = 5540

COVERAGE_LEVELS = [
    80,
    90,
    95
]

DEFAULT_COVERAGE = 90

MIN_SEGMENT_RECORDS = 100

PRICE_BOUNDARIES = [
    200000,
    500000,
    1000000,
    2000000
]

PRICE_SEGMENTS = [
    "Below_2_Lakh",
    "2_to_5_Lakh",
    "5_to_10_Lakh",
    "10_to_20_Lakh",
    "20_Lakh_And_Above"
]

PROFILES = [
    "Random_CV",
    "Grouped_CV"
]

METHODS = [
    "Global",
    "Predicted_Price_Segment"
]

VALIDATION_RECORDS = []


# ============================================================
# 2. VALIDATION AND SOURCE INTEGRITY
# ============================================================

def check(name, condition):

    passed = bool(condition)

    VALIDATION_RECORDS.append({
        "Test": name,
        "Passed": passed
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] "
        f"{name}"
    )

    require(
        passed,
        f"Validation failed: {name}"
    )


def artifact_fingerprints():

    return {

        path.name: sha256_file(path)

        for path in sorted(
            MODEL_DIR.iterdir()
        )

        if path.is_file()
    }


def verify_historical_sources(manifest):

    fingerprints = manifest[
        "Source_Fingerprints"
    ]

    for relative_path, expected_hash in (
        fingerprints.items()
    ):

        path = (
            ROOT / relative_path
        ).resolve()

        require(
            path.is_relative_to(ROOT),
            f"Invalid historical source: {path}"
        )

        require(
            path.is_file(),
            f"Missing historical source: {path}"
        )

        require(
            sha256_file(path) == expected_hash,
            f"Modified historical source: {path}"
        )

    return len(fingerprints)


# ============================================================
# 3. PRICE SEGMENT ASSIGNMENT
# ============================================================

def assign_price_segments(predictions):

    values = np.asarray(
        predictions,
        dtype=float
    )

    require(
        np.isfinite(values).all()
        and (values > 0).all(),
        "Invalid predicted prices"
    )

    positions = np.searchsorted(
        PRICE_BOUNDARIES,
        values,
        side="right"
    )

    return np.asarray(
        PRICE_SEGMENTS,
        dtype=object
    )[positions]


# ============================================================
# 4. LOAD HISTORICAL OOF PREDICTIONS
# ============================================================

def load_oof(
    path,
    fold_column,
    profile,
    training
):

    header = pd.read_csv(
        path,
        nrows=0
    )

    required = [
        "Model_ID",
        "Training_Row_Index",
        fold_column,
        "Actual_Price_INR",
        "Predicted_Price_INR"
    ]

    optional = [

        column

        for column in (
            "Brand_Model",
            "Brand",
            "Random_CV_Prediction_INR"
        )

        if column in header.columns
    ]

    check(
        f"{profile}: OOF schema verified",
        set(required).issubset(
            header.columns
        )
    )

    df = pd.read_csv(
        path,
        usecols=required + optional
    )

    df = df.loc[
        df["Model_ID"] == PRIMARY_MODEL
    ].copy()

    df = df.rename(
        columns={
            fold_column: "Fold"
        }
    )

    df = df.sort_values(
        "Training_Row_Index"
    ).reset_index(drop=True)

    check(
        f"{profile}: 5540 OOF predictions",
        len(df) == EXPECTED_RECORDS
    )

    check(
        f"{profile}: unique row indices",
        df[
            "Training_Row_Index"
        ].is_unique
    )

    check(
        f"{profile}: complete row alignment",
        np.array_equal(
            df[
                "Training_Row_Index"
            ].to_numpy(),

            np.arange(EXPECTED_RECORDS)
        )
    )

    check(
        f"{profile}: five outer folds",
        set(df["Fold"]) == {
            1, 2, 3, 4, 5
        }
    )

    actual = df[
        "Actual_Price_INR"
    ].to_numpy(dtype=float)

    predicted = df[
        "Predicted_Price_INR"
    ].to_numpy(dtype=float)

    check(
        f"{profile}: actual target alignment",
        np.array_equal(
            actual,

            training[
                "selling_price"
            ].to_numpy(dtype=float)
        )
    )

    check(
        f"{profile}: finite positive actual prices",
        np.isfinite(actual).all()
        and (actual > 0).all()
    )

    check(
        f"{profile}: finite positive predictions",
        np.isfinite(predicted).all()
        and (predicted > 0).all()
    )

    if profile == "Grouped_CV":

        check(
            "Grouped CV: brand-model alignment",
            np.array_equal(
                df["Brand_Model"]
                .astype(str)
                .to_numpy(),

                training["brand_model"]
                .astype(str)
                .to_numpy()
            )
        )

        check(
            "Grouped CV: brand alignment",
            np.array_equal(
                df["Brand"]
                .astype(str)
                .to_numpy(),

                training["brand"]
                .astype(str)
                .to_numpy()
            )
        )

        family_folds = df.groupby(
            "Brand_Model"
        )["Fold"].nunique()

        check(
            "Grouped CV: no family crosses folds",
            family_folds.max() == 1
        )

    df["Profile"] = profile

    df["Log_Error_Score"] = np.abs(
        np.log(actual)
        - np.log(predicted)
    )

    df["Predicted_Price_Segment"] = (
        assign_price_segments(
            predicted
        )
    )

    check(
        f"{profile}: valid calibration scores",
        np.isfinite(
            df["Log_Error_Score"]
        ).all()

        and (
            df["Log_Error_Score"] >= 0
        ).all()
    )

    mae = np.mean(
        np.abs(
            actual - predicted
        )
    )

    print(
        f"{profile} historical MAE: "
        f"INR {mae:,.2f}"
    )

    return df


# ============================================================
# 5. EXPERIMENT PREFLIGHT
# ============================================================

def prepare_experiment():

    status = read_json(
        REPORTS
        / "final_test_evaluation"
        / "evaluation_status.json"
    )

    check(
        "Independent evaluation completed",
        status["Status"] == "Completed"
    )

    explanation = pd.read_csv(
        REPORTS
        / "final_model_explainability"
        / "explainability_validation.csv"
    )

    passed = (
        explanation["Passed"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    check(
        "Phase 10A validation completed",
        len(explanation) == 40
        and passed.all()
    )

    manifest_path = (
        MODEL_DIR
        / "final_model_manifest.json"
    )

    check(
        "Original frozen manifest verified",
        sha256_file(manifest_path)
        == EXPECTED_MANIFEST_SHA256
    )

    manifest = read_json(
        manifest_path
    )

    check(
        "Frozen manifest valid",
        verify_manifest(manifest)
    )

    registry_path = (
        MODEL_DIR
        / "model_registry.json"
    )

    expected_registry_hash = (
        MODEL_DIR
        / "model_registry.sha256"
    ).read_text(
        encoding="utf-8"
    ).strip()

    check(
        "Model registry checksum verified",
        sha256_file(registry_path)
        == expected_registry_hash
    )

    registry = read_json(
        registry_path
    )

    check(
        "Registry references frozen model",
        registry[
            "Selection_Manifest_SHA256"
        ] == EXPECTED_MANIFEST_SHA256
    )

    for filename, expected_hash in registry[
        "Artifact_Fingerprints"
    ].items():

        check(
            f"Artifact integrity: {filename}",
            sha256_file(
                MODEL_DIR / filename
            ) == expected_hash
        )

    source_count = (
        verify_historical_sources(
            manifest
        )
    )

    check(
        "Historical source fingerprints verified",
        source_count == 180
    )

    training_hash = sha256_file(
        TRAIN_PATH
    )

    check(
        "Training dataset fingerprint verified",
        training_hash
        == manifest[
            "Training_Source_SHA256"
        ]
    )

    check(
        "Random OOF source exists",
        RANDOM_OOF_PATH.is_file()
    )

    check(
        "Grouped OOF source exists",
        GROUPED_OOF_PATH.is_file()
    )

    training = pd.read_csv(
        TRAIN_PATH
    ).reset_index(drop=True)

    check(
        "Expected training dataset size",
        len(training)
        == EXPECTED_RECORDS
    )

    check(
        "Complete vehicle family identifiers",
        training["brand_model"].notna().all()

        and training["brand"].notna().all()
    )

    random = load_oof(
        RANDOM_OOF_PATH,
        "Fold",
        "Random_CV",
        training
    )

    grouped = load_oof(
        GROUPED_OOF_PATH,
        "Grouped_Fold",
        "Grouped_CV",
        training
    )

    historical = manifest[
        "Historical_Research_Evidence"
    ]

    random_mae = np.mean(
        np.abs(
            random["Actual_Price_INR"]
            - random["Predicted_Price_INR"]
        )
    )

    grouped_mae = np.mean(
        np.abs(
            grouped["Actual_Price_INR"]
            - grouped["Predicted_Price_INR"]
        )
    )

    check(
        "Random CV historical MAE reproduced",
        np.isclose(
            random_mae,

            historical[
                "Random_CV_MAE_INR"
            ],

            atol=0.01,
            rtol=1e-10
        )
    )

    check(
        "Grouped CV historical MAE reproduced",
        np.isclose(
            grouped_mae,

            historical[
                "Grouped_CV_MAE_INR"
            ],

            atol=0.01,
            rtol=1e-10
        )
    )

    check(
        "Random reference predictions aligned",
        np.allclose(
            grouped[
                "Random_CV_Prediction_INR"
            ],

            random[
                "Predicted_Price_INR"
            ],

            atol=0.01,
            rtol=1e-10
        )
    )

    source_hashes = {

        str(
            path.relative_to(ROOT)
        ): sha256_file(path)

        for path in (
            TRAIN_PATH,
            RANDOM_OOF_PATH,
            GROUPED_OOF_PATH,
            manifest_path
        )
    }

    return (
        manifest,
        training,
        random,
        grouped,
        source_count,
        source_hashes
    )


# ============================================================
# 6. CALIBRATION QUANTILE
# ============================================================

def calibration_quantile(scores, coverage):

    values = np.asarray(
        scores,
        dtype=float
    )

    require(
        len(values) > 0,
        "Empty calibration data"
    )

    require(
        np.isfinite(values).all()
        and (values >= 0).all(),
        "Invalid calibration data"
    )

    # Finite-sample order-statistic convention.
    # This does not establish formal conformal validity
    # for historical dependent OOF predictions.

    rank = math.ceil(
        (len(values) + 1)
        * coverage
        / 100
    )

    require(
        rank <= len(values),
        "Insufficient calibration records"
    )

    return float(
        np.sort(values)[rank - 1]
    )


def create_calibration_profile(data):

    result = {}

    global_scores = data[
        "Log_Error_Score"
    ].to_numpy()

    for coverage in COVERAGE_LEVELS:

        global_q = calibration_quantile(
            global_scores,
            coverage
        )

        segments = {}

        for segment in PRICE_SEGMENTS:

            local = data.loc[

                data[
                    "Predicted_Price_Segment"
                ] == segment,

                "Log_Error_Score"
            ].to_numpy()

            if len(local) >= MIN_SEGMENT_RECORDS:

                q = calibration_quantile(
                    local,
                    coverage
                )

                source = "Segment"

                effective_n = len(local)

            else:

                q = global_q

                source = "Global_Fallback"

                effective_n = len(
                    global_scores
                )

            segments[segment] = {

                "Quantile": float(q),

                "Segment_Records": int(
                    len(local)
                ),

                "Effective_Calibration_Records": int(
                    effective_n
                ),

                "Calibration_Source": source
            }

        result[str(coverage)] = {

            "Global_Quantile": float(
                global_q
            ),

            "Global_Records": int(
                len(global_scores)
            ),

            "Segments": segments
        }

    return result


# ============================================================
# 7. CALCULATE MULTIPLICATIVE PRICE INTERVALS
# ============================================================

def calculate_intervals(
    predicted,
    profile,
    coverage,
    method
):

    p = np.asarray(
        predicted,
        dtype=float
    ).reshape(-1)

    segments = assign_price_segments(
        p
    )

    level = profile[
        str(coverage)
    ]

    quantiles = np.full(
        len(p),

        level["Global_Quantile"],

        dtype=float
    )

    sources = np.full(
        len(p),

        "Global",

        dtype=object
    )

    if method == "Predicted_Price_Segment":

        for segment in PRICE_SEGMENTS:

            mask = (
                segments == segment
            )

            information = level[
                "Segments"
            ][segment]

            quantiles[mask] = (
                information["Quantile"]
            )

            sources[mask] = information[
                "Calibration_Source"
            ]

    lower = p * np.exp(
        -quantiles
    )

    upper = p * np.exp(
        quantiles
    )

    require(
        np.isfinite(lower).all()
        and np.isfinite(upper).all(),
        "Non-finite prediction intervals"
    )

    require(
        (lower > 0).all()
        and (lower <= p).all()
        and (p <= upper).all(),
        "Invalid prediction interval ordering"
    )

    return (
        lower,
        upper,
        quantiles,
        sources
    )


# ============================================================
# 8. LEAVE-ONE-FOLD-OUT DIAGNOSTICS
# ============================================================

def evaluate_profile(data, profile_name):

    results = []

    for fold in sorted(
        data["Fold"].unique()
    ):

        calibration = data.loc[
            data["Fold"] != fold
        ]

        evaluation = data.loc[
            data["Fold"] == fold
        ].copy()

        check(
            f"{profile_name} fold {fold}: "
            "diagnostic calibration indices disjoint",

            not calibration[
                "Training_Row_Index"
            ].isin(
                evaluation[
                    "Training_Row_Index"
                ]
            ).any()
        )

        calibration_profile = (
            create_calibration_profile(
                calibration
            )
        )

        predicted = evaluation[
            "Predicted_Price_INR"
        ].to_numpy()

        actual = evaluation[
            "Actual_Price_INR"
        ].to_numpy()

        for method in METHODS:

            for coverage in COVERAGE_LEVELS:

                (
                    lower,
                    upper,
                    quantiles,
                    sources
                ) = calculate_intervals(
                    predicted,

                    calibration_profile,

                    coverage,

                    method
                )

                covered = (
                    (actual >= lower)
                    & (actual <= upper)
                )

                results.append(
                    pd.DataFrame({

                        "Profile": profile_name,

                        "Method": method,

                        "Target_Coverage_Percent": (
                            coverage
                        ),

                        "Training_Row_Index": (
                            evaluation[
                                "Training_Row_Index"
                            ].to_numpy()
                        ),

                        "Fold": fold,

                        "Predicted_Price_Segment": (
                            evaluation[
                                "Predicted_Price_Segment"
                            ].to_numpy()
                        ),

                        "Actual_Price_INR": actual,

                        "Predicted_Price_INR": predicted,

                        "Lower_Bound_INR": lower,

                        "Upper_Bound_INR": upper,

                        "Log_Error_Quantile": quantiles,

                        "Calibration_Source": sources,

                        "Calibration_Records": len(
                            calibration
                        ),

                        "Covered": covered,

                        "Below_Interval": (
                            actual < lower
                        ),

                        "Above_Interval": (
                            actual > upper
                        ),

                        "Interval_Width_INR": (
                            upper - lower
                        ),

                        "Relative_Width_Percentage": (
                            (upper - lower)
                            / predicted
                            * 100
                        )
                    })
                )

    return pd.concat(
        results,
        ignore_index=True
    )


# ============================================================
# 9. COVERAGE AND INTERVAL METRICS
# ============================================================

def summarize_intervals(data, group_columns):

    rows = []

    for group_values, frame in data.groupby(
        group_columns,
        sort=False
    ):

        if not isinstance(
            group_values,
            tuple
        ):

            group_values = (
                group_values,
            )

        row = dict(
            zip(
                group_columns,
                group_values
            )
        )

        row.update({

            "Records": len(frame),

            "Empirical_Coverage_Percent": (
                frame["Covered"].mean()
                * 100
            ),

            "Below_Interval_Percent": (
                frame["Below_Interval"].mean()
                * 100
            ),

            "Above_Interval_Percent": (
                frame["Above_Interval"].mean()
                * 100
            ),

            "Mean_Interval_Width_INR": (
                frame["Interval_Width_INR"].mean()
            ),

            "Median_Interval_Width_INR": (
                frame["Interval_Width_INR"].median()
            ),

            "Mean_Relative_Width_Percentage": (
                frame[
                    "Relative_Width_Percentage"
                ].mean()
            ),

            "Global_Fallback_Records": int(
                frame[
                    "Calibration_Source"
                ].eq(
                    "Global_Fallback"
                ).sum()
            )
        })

        rows.append(row)

    result = pd.DataFrame(rows)

    result["Coverage_Gap_Percentage_Points"] = (
        result["Empirical_Coverage_Percent"]

        - result["Target_Coverage_Percent"]
    )

    return result


def build_quantile_table(profiles):

    rows = []

    for profile_name, profile in (
        profiles.items()
    ):

        for coverage in COVERAGE_LEVELS:

            level = profile[
                str(coverage)
            ]

            global_q = level[
                "Global_Quantile"
            ]

            rows.append({

                "Profile": profile_name,

                "Method": "Global",

                "Target_Coverage_Percent": coverage,

                "Predicted_Price_Segment": (
                    "All_Prices"
                ),

                "Segment_Records": level[
                    "Global_Records"
                ],

                "Effective_Calibration_Records": (
                    level["Global_Records"]
                ),

                "Calibration_Source": "Global",

                "Log_Error_Quantile": global_q,

                "Lower_Multiplier": np.exp(
                    -global_q
                ),

                "Upper_Multiplier": np.exp(
                    global_q
                )
            })

            for segment, values in level[
                "Segments"
            ].items():

                q = values[
                    "Quantile"
                ]

                rows.append({

                    "Profile": profile_name,

                    "Method": (
                        "Predicted_Price_Segment"
                    ),

                    "Target_Coverage_Percent": coverage,

                    "Predicted_Price_Segment": segment,

                    "Segment_Records": values[
                        "Segment_Records"
                    ],

                    "Effective_Calibration_Records": (
                        values[
                            "Effective_Calibration_Records"
                        ]
                    ),

                    "Calibration_Source": (
                        values[
                            "Calibration_Source"
                        ]
                    ),

                    "Log_Error_Quantile": q,

                    "Lower_Multiplier": np.exp(
                        -q
                    ),

                    "Upper_Multiplier": np.exp(
                        q
                    )
                })

    return pd.DataFrame(rows)


# ============================================================
# 10. REUSABLE PRODUCTION INTERVAL POLICY
# ============================================================

def load_interval_policy(path=None):

    if path is None:

        path = (
            REPORT_DIR
            / "interval_policy.json"
        )

    path = Path(path)

    checksum_path = path.with_suffix(
        ".sha256"
    )

    expected_hash = checksum_path.read_text(
        encoding="utf-8"
    ).strip()

    require(
        sha256_file(path) == expected_hash,
        "Interval policy checksum mismatch"
    )

    policy = read_json(path)

    require(
        policy[
            "Selection_Manifest_SHA256"
        ] == EXPECTED_MANIFEST_SHA256,

        "Interval policy does not match frozen model"
    )

    return policy


def estimate_price_interval(
    policy,
    predicted_price,
    brand,
    brand_model,
    coverage=DEFAULT_COVERAGE
):

    price = float(
        predicted_price
    )

    require(
        np.isfinite(price)
        and price > 0,
        "Invalid selling price prediction"
    )

    require(
        coverage in policy[
            "Coverage_Levels"
        ],
        "Unsupported coverage level"
    )

    known_pairs = {
        tuple(item)

        for item in policy[
            "Known_Brand_Model_Pairs"
        ]
    }

    known_vehicle_family = (
        str(brand),
        str(brand_model)
    ) in known_pairs

    profile_name = (

        "Random_CV"

        if known_vehicle_family

        else "Grouped_CV"
    )

    profile = policy[
        "Profiles"
    ][profile_name]

    (
        lower,
        upper,
        quantiles,
        sources
    ) = calculate_intervals(

        [price],

        profile,

        coverage,

        "Predicted_Price_Segment"
    )

    return {

        "Predicted_Price_INR": price,

        "Estimated_Lower_Price_INR": float(
            lower[0]
        ),

        "Estimated_Upper_Price_INR": float(
            upper[0]
        ),

        "Target_Coverage_Percent": coverage,

        "Uncertainty_Profile": profile_name,

        "Known_Vehicle_Family": bool(
            known_vehicle_family
        ),

        "Calibration_Source": str(
            sources[0]
        ),

        "Predicted_Price_Segment": str(
            assign_price_segments(
                [price]
            )[0]
        ),

        "Formal_Coverage_Guarantee": False,

        "Warning": (

            "Historical OOF-calibrated estimate; "
            "coverage is not guaranteed."

            if known_vehicle_family

            else

            "Unfamiliar vehicle family. "
            "Grouped-CV uncertainty profile used. "
            "Prediction reliability may be reduced."
        )
    }


# ============================================================
# 11. RESEARCH FIGURES
# ============================================================

def generate_figures(
    directory,
    coverage_summary,
    segment_summary,
    random,
    grouped
):

    figures = directory / "figures"

    figures.mkdir()

    def save(filename):

        plt.tight_layout()

        plt.savefig(
            figures / filename,
            dpi=220,
            bbox_inches="tight"
        )

        plt.close()

    # --------------------------------------------------------
    # FIGURE 1: EMPIRICAL VS TARGET COVERAGE
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    for (
        profile,
        method
    ), frame in coverage_summary.groupby(
        ["Profile", "Method"]
    ):

        frame = frame.sort_values(
            "Target_Coverage_Percent"
        )

        plt.plot(

            frame[
                "Target_Coverage_Percent"
            ],

            frame[
                "Empirical_Coverage_Percent"
            ],

            marker="o",

            label=f"{profile} | {method}"
        )

    plt.plot(
        [80, 95],
        [80, 95],
        linestyle="--",
        color="black",
        label="Target coverage"
    )

    plt.xlabel(
        "Target coverage (%)"
    )

    plt.ylabel(
        "Observed OOF diagnostic coverage (%)"
    )

    plt.title(
        "Prediction Interval Coverage"
    )

    plt.legend(fontsize=8)

    save(
        "01_interval_coverage.png"
    )

    # --------------------------------------------------------
    # FIGURE 2: INTERVAL WIDTH
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    for (
        profile,
        method
    ), frame in coverage_summary.groupby(
        ["Profile", "Method"]
    ):

        frame = frame.sort_values(
            "Target_Coverage_Percent"
        )

        plt.plot(

            frame[
                "Target_Coverage_Percent"
            ],

            frame[
                "Mean_Relative_Width_Percentage"
            ],

            marker="o",

            label=f"{profile} | {method}"
        )

    plt.xlabel(
        "Target coverage (%)"
    )

    plt.ylabel(
        "Mean interval width / predicted price (%)"
    )

    plt.title(
        "Coverage and Interval Width Trade-off"
    )

    plt.legend(fontsize=8)

    save(
        "02_interval_width_tradeoff.png"
    )

    # --------------------------------------------------------
    # FIGURE 3: PRICE SEGMENT COVERAGE
    # --------------------------------------------------------

    selected = segment_summary.loc[

        (
            segment_summary[
                "Target_Coverage_Percent"
            ] == DEFAULT_COVERAGE
        )

        & (
            segment_summary["Method"]
            == "Predicted_Price_Segment"
        )
    ]

    matrix = selected.pivot(

        index="Predicted_Price_Segment",

        columns="Profile",

        values="Empirical_Coverage_Percent"
    ).reindex(PRICE_SEGMENTS)

    axis = matrix.plot(
        kind="bar",
        figsize=(11, 6),
        color=["#2563EB", "#16A34A"]
    )

    axis.axhline(
        DEFAULT_COVERAGE,
        linestyle="--",
        color="black"
    )

    axis.set_ylabel(
        "Observed coverage (%)"
    )

    axis.set_xlabel(
        "Predicted price segment"
    )

    axis.set_title(
        "90% Target Coverage by Price Segment"
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    save(
        "03_price_segment_coverage.png"
    )

    # --------------------------------------------------------
    # FIGURE 4: LOG ERROR DISTRIBUTIONS
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    for frame, label in (

        (random, "Random CV"),

        (grouped, "Grouped CV")
    ):

        scores = np.sort(
            frame["Log_Error_Score"]
        )

        cumulative = (
            np.arange(
                1,
                len(scores) + 1
            )
            / len(scores)
            * 100
        )

        plt.step(
            scores,
            cumulative,
            where="post",
            label=label
        )

    plt.xlabel(
        "Absolute logarithmic price error"
    )

    plt.ylabel(
        "Cumulative records (%)"
    )

    plt.title(
        "Historical Calibration Error Distributions"
    )

    plt.legend()

    save(
        "04_calibration_error_distribution.png"
    )

    count = len(
        list(figures.glob("*.png"))
    )

    check(
        "Four uncertainty figures generated",
        count == 4
    )

    return count


# ============================================================
# 12. MAIN EXPERIMENT
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true"
    )

    args = parser.parse_args()

    started = time.perf_counter()

    VALIDATION_RECORDS.clear()

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 10B: PREDICTION UNCERTAINTY"
    )

    print("=" * 80)

    (
        manifest,
        training,
        random,
        grouped,
        source_count,
        source_hashes
    ) = prepare_experiment()

    print("\nPREFLIGHT CHECKS PASSED")

    print("Training records: 5540")

    print("Random OOF predictions: 5540")

    print("Grouped OOF predictions: 5540")

    print("Calibration profiles: 2")

    print("Interval methods: 2")

    print("Coverage target levels: 80, 90, 95")

    print("Additional model fits: 0")

    print("Reserved test dataset access: False")

    if args.preflight:

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        return

    require(
        not REPORT_DIR.exists(),

        "Uncertainty reports already exist. "
        "Do not overwrite existing experiment outputs."
    )

    artifacts_before = (
        artifact_fingerprints()
    )

    # --------------------------------------------------------
    # DIAGNOSTIC EVALUATION
    # --------------------------------------------------------

    print(
        "\nEvaluating random CV uncertainty..."
    )

    random_intervals = evaluate_profile(

        random,

        "Random_CV"
    )

    print(
        "\nEvaluating grouped CV uncertainty..."
    )

    grouped_intervals = evaluate_profile(

        grouped,

        "Grouped_CV"
    )

    intervals = pd.concat(

        [
            random_intervals,
            grouped_intervals
        ],

        ignore_index=True
    )

    check(
        "Expected 66480 diagnostic intervals",

        len(intervals)
        == 5540 * 2 * 2 * 3
    )

    check(
        "Unique interval diagnostic records",

        not intervals.duplicated(
            subset=[
                "Profile",
                "Method",
                "Target_Coverage_Percent",
                "Training_Row_Index"
            ]
        ).any()
    )

    check(
        "Valid positive interval bounds",

        (
            intervals["Lower_Bound_INR"] > 0
        ).all()

        and (
            intervals["Upper_Bound_INR"]
            >= intervals["Lower_Bound_INR"]
        ).all()
    )

    check(
        "Consistent interval coverage indicators",

        (
            intervals[
                [
                    "Covered",
                    "Below_Interval",
                    "Above_Interval"
                ]
            ].astype(int).sum(axis=1)
            == 1
        ).all()
    )

    groups = intervals.groupby(
        [
            "Profile",
            "Method",
            "Target_Coverage_Percent"
        ]
    )["Training_Row_Index"].nunique()

    check(
        "Complete diagnostic coverage",

        len(groups) == 12

        and (
            groups == EXPECTED_RECORDS
        ).all()
    )

    # --------------------------------------------------------
    # COVERAGE SUMMARIES
    # --------------------------------------------------------

    aggregate_groups = [
        "Profile",
        "Method",
        "Target_Coverage_Percent"
    ]

    coverage_summary = summarize_intervals(
        intervals,
        aggregate_groups
    )

    segment_summary = summarize_intervals(

        intervals,

        aggregate_groups + [
            "Predicted_Price_Segment"
        ]
    )

    fold_summary = summarize_intervals(

        intervals,

        aggregate_groups + [
            "Fold"
        ]
    )

    check(
        "Twelve aggregate coverage records",

        len(coverage_summary) == 12
    )

    check(
        "Sixty fold coverage records",

        len(fold_summary) == 60
    )

    check(
        "Empirical coverage within valid range",

        coverage_summary[
            "Empirical_Coverage_Percent"
        ].between(0, 100).all()
    )

    # --------------------------------------------------------
    # BUILD FINAL HISTORICAL CALIBRATION PROFILES
    # --------------------------------------------------------

    profiles = {

        "Random_CV": (
            create_calibration_profile(
                random
            )
        ),

        "Grouped_CV": (
            create_calibration_profile(
                grouped
            )
        )
    }

    quantile_table = build_quantile_table(
        profiles
    )

    check(
        "Thirty-six calibration quantile records",

        len(quantile_table) == 36
    )

    for profile_name, profile in (
        profiles.items()
    ):

        global_quantiles = [

            profile[
                str(level)
            ]["Global_Quantile"]

            for level in COVERAGE_LEVELS
        ]

        check(
            f"{profile_name}: nested global intervals",

            np.all(
                np.diff(
                    global_quantiles
                ) >= 0
            )
        )

        for segment in PRICE_SEGMENTS:

            values = [

                profile[
                    str(level)
                ]["Segments"][segment]["Quantile"]

                for level in COVERAGE_LEVELS
            ]

            check(
                f"{profile_name}: nested intervals "
                f"for {segment}",

                np.all(
                    np.diff(values) >= 0
                )
            )

    known_pairs = (

        training[
            [
                "brand",
                "brand_model"
            ]
        ]
        .astype(str)
        .drop_duplicates()
        .sort_values(
            [
                "brand",
                "brand_model"
            ]
        )
        .values.tolist()
    )

    policy = {

        "Policy_Version": "1.0",

        "Experiment": "E10-B",

        "Primary_Model_ID": PRIMARY_MODEL,

        "Selection_Manifest_SHA256": (
            EXPECTED_MANIFEST_SHA256
        ),

        "Training_Source_SHA256": manifest[
            "Training_Source_SHA256"
        ],

        "Calibration_Source_Fingerprints": (
            source_hashes
        ),

        "Method": (
            "Historical_OOF_Log_Error_Calibration"
        ),

        "Coverage_Levels": COVERAGE_LEVELS,

        "Default_Coverage": DEFAULT_COVERAGE,

        "Price_Boundaries_INR": PRICE_BOUNDARIES,

        "Price_Segments": PRICE_SEGMENTS,

        "Minimum_Segment_Records": (
            MIN_SEGMENT_RECORDS
        ),

        "Known_Brand_Model_Pairs": known_pairs,

        "Known_Family_Profile": "Random_CV",

        "Unknown_Family_Profile": "Grouped_CV",

        "Profiles": profiles,

        "Formal_Coverage_Guarantee": False,

        "Final_Model_Changed": False,

        "Reserved_Test_Dataset_Accessed": False
    }

    # --------------------------------------------------------
    # VERIFY REUSABLE PRODUCTION INTERFACE
    # --------------------------------------------------------

    brand, family = known_pairs[0]

    known_example = estimate_price_interval(

        policy,
        650000,
        brand,
        family,
        90
    )

    unknown_example = estimate_price_interval(

        policy,
        650000,
        "__Unseen_Brand__",
        "__Unseen_Family__",
        90
    )

    check(
        "Known family uses random CV profile",

        known_example[
            "Uncertainty_Profile"
        ] == "Random_CV"
    )

    check(
        "Unseen family uses grouped CV profile",

        unknown_example[
            "Uncertainty_Profile"
        ] == "Grouped_CV"
    )

    check(
        "No formal coverage guarantee claimed",

        policy[
            "Formal_Coverage_Guarantee"
        ] is False
    )

    # --------------------------------------------------------
    # INTEGRITY CHECKS
    # --------------------------------------------------------

    check(
        "Frozen final model artifacts unchanged",

        artifact_fingerprints()
        == artifacts_before
    )

    for relative_path, expected_hash in (
        source_hashes.items()
    ):

        check(
            f"Calibration source unchanged: "
            f"{Path(relative_path).name}",

            sha256_file(
                ROOT / relative_path
            ) == expected_hash
        )

    check(
        "Historical research sources unchanged",

        verify_historical_sources(manifest)
        == source_count
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    intervals.to_csv(

        REPORT_DIR
        / "uncertainty_oof_intervals.csv",

        index=False
    )

    coverage_summary.to_csv(

        REPORT_DIR
        / "uncertainty_coverage_summary.csv",

        index=False
    )

    segment_summary.to_csv(

        REPORT_DIR
        / "uncertainty_price_segment_summary.csv",

        index=False
    )

    fold_summary.to_csv(

        REPORT_DIR
        / "uncertainty_fold_summary.csv",

        index=False
    )

    quantile_table.to_csv(

        REPORT_DIR
        / "uncertainty_calibration_quantiles.csv",

        index=False
    )

    pd.DataFrame([

        known_example,

        unknown_example

    ]).to_csv(

        REPORT_DIR
        / "illustrative_interval_examples.csv",

        index=False
    )

    policy_path = (
        REPORT_DIR
        / "interval_policy.json"
    )

    write_json(
        policy_path,
        policy
    )

    policy_hash = sha256_file(
        policy_path
    )

    (
        REPORT_DIR
        / "interval_policy.sha256"
    ).write_text(

        policy_hash + "\n",

        encoding="utf-8"
    )

    restored = load_interval_policy(
        policy_path
    )

    check(
        "Saved uncertainty policy reproduced",

        restored == policy
    )

    restored_example = estimate_price_interval(

        restored,
        650000,
        brand,
        family,
        90
    )

    check(
        "Serialized interval prediction reproduced",

        restored_example == known_example
    )

    figure_count = generate_figures(

        REPORT_DIR,

        coverage_summary,

        segment_summary,

        random,

        grouped
    )

    validation = pd.DataFrame(
        VALIDATION_RECORDS
    )

    validation.to_csv(

        REPORT_DIR
        / "uncertainty_validation.csv",

        index=False
    )

    require(
        validation["Passed"].all(),
        "Uncertainty validation failed"
    )

    # --------------------------------------------------------
    # EXPERIMENT SUMMARY
    # --------------------------------------------------------

    random_90 = coverage_summary.loc[

        (
            coverage_summary["Profile"]
            == "Random_CV"
        )

        & (
            coverage_summary["Method"]
            == "Predicted_Price_Segment"
        )

        & (
            coverage_summary[
                "Target_Coverage_Percent"
            ] == 90
        )
    ].iloc[0]

    grouped_90 = coverage_summary.loc[

        (
            coverage_summary["Profile"]
            == "Grouped_CV"
        )

        & (
            coverage_summary["Method"]
            == "Predicted_Price_Segment"
        )

        & (
            coverage_summary[
                "Target_Coverage_Percent"
            ] == 90
        )
    ].iloc[0]

    summary = pd.DataFrame(

        [

            ("Experiment", "E10-B"),

            ("Final Model", PRIMARY_MODEL),

            ("Training Records", len(training)),

            ("Random OOF Records", len(random)),

            ("Grouped OOF Records", len(grouped)),

            (
                "Total Historical OOF Predictions",

                len(random) + len(grouped)
            ),

            ("Calibration Profiles", 2),

            ("Uncertainty Methods", 2),

            ("Coverage Levels", 3),

            ("Default Target Coverage Percent", 90),

            (
                "Diagnostic Prediction Intervals",

                len(intervals)
            ),

            (
                "Aggregate Coverage Records",

                len(coverage_summary)
            ),

            (
                "Price Segment Coverage Records",

                len(segment_summary)
            ),

            (
                "Fold Coverage Records",

                len(fold_summary)
            ),

            (
                "Calibration Quantile Records",

                len(quantile_table)
            ),

            (
                "Minimum Segment Records",

                MIN_SEGMENT_RECORDS
            ),

            (
                "Random CV 90 Target Observed Coverage",

                random_90[
                    "Empirical_Coverage_Percent"
                ]
            ),

            (
                "Grouped CV 90 Target Observed Coverage",

                grouped_90[
                    "Empirical_Coverage_Percent"
                ]
            ),

            (
                "Random CV Mean Interval Width INR",

                random_90[
                    "Mean_Interval_Width_INR"
                ]
            ),

            (
                "Grouped CV Mean Interval Width INR",

                grouped_90[
                    "Mean_Interval_Width_INR"
                ]
            ),

            (
                "Known Brand Model Pairs",

                len(known_pairs)
            ),

            (
                "Historical Sources Verified",

                source_count
            ),

            (
                "Validation Tests Passed",

                int(
                    validation["Passed"].sum()
                )
            ),

            (
                "Research Figures Generated",

                figure_count
            ),

            (
                "Uncertainty Policy SHA256",

                policy_hash
            ),

            ("Additional Model Fits", 0),

            ("Final Model Changed", False),

            ("Model Artifacts Modified", False),

            ("Reserved Test Dataset Accessed", False),

            ("Formal Coverage Guarantee", False),

            ("Uncertainty Policy Saved", True),

            (
                "Total Runtime Seconds",

                time.perf_counter() - started
            )
        ],

        columns=[
            "Metric",
            "Value"
        ]
    )

    summary.to_csv(

        REPORT_DIR
        / "uncertainty_experiment_summary.csv",

        index=False
    )

    report = f"""
# Prediction Uncertainty Report

Experiment: E10-B

## Selected model

{PRIMARY_MODEL}

## Method

Historical out-of-fold log-error scores are used
to derive multiplicative price intervals.

Calibration profiles:

- Random cross-validation for familiar vehicle families.
- Grouped cross-validation for unfamiliar vehicle families.

Target coverage levels: 80%, 90%, 95%.

Price segments are assigned using predicted prices,
not true selling prices.

Segments containing fewer than
{MIN_SEGMENT_RECORDS} calibration records use
the corresponding global calibration quantile.

## Diagnostic results

Random CV observed coverage at 90% target:

{random_90["Empirical_Coverage_Percent"]:.2f}%

Grouped CV observed coverage at 90% target:

{grouped_90["Empirical_Coverage_Percent"]:.2f}%

## Important statistical limitations

The interval diagnostics use leave-one-fold-out
calibration on existing OOF predictions.

Calibration scores and evaluation scores are
not strictly independent because the historical
fold models used overlapping training datasets.

The historical OOF model-fitting protocols also
differ from the final model fitted on all records.

Consequently, these intervals are approximate
historical-error-calibrated estimates.

They are not guaranteed split-conformal
prediction intervals.

No reserved test data was accessed in this phase.
There is no independent test coverage estimate
for the interval procedure.

## Research integrity

- Additional model fits: 0
- Final model changed: False
- Model artifacts modified: False
- Reserved test accessed: False
- Reusable uncertainty policy saved: True
"""

    (
        REPORT_DIR
        / "FINAL_UNCERTAINTY_REPORT.md"
    ).write_text(

        report.strip() + "\n",

        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "UNCERTAINTY EXPERIMENT SUMMARY"
    )

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print(
        "\nINTERVAL COVERAGE COMPARISON"
    )

    print(
        coverage_summary[
            [
                "Profile",

                "Method",

                "Target_Coverage_Percent",

                "Empirical_Coverage_Percent",

                "Mean_Interval_Width_INR"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 10B COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)

    print(
        "No additional model training performed."
    )

    print(
        "Final saved model remains unchanged."
    )

    print(
        "Reserved test data not accessed."
    )

    print(
        "\nReports saved to:",
        REPORT_DIR
    )


if __name__ == "__main__":

    main()
