
"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 10A: FINAL MODEL EXPLAINABILITY

Experiment: E10-A

Methods:
1. Grouped permutation importance
2. Component-level sensitivity analysis
3. Exact grouped Shapley attribution
4. Local ensemble decomposition

No additional model training.
No reserved test dataset access in this phase.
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
    ALIASES,
    require,
    sha256_file,
    read_json,
    load_final_bundle,
    predict_components
)


# ============================================================
# 1. EXPERIMENT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    ROOT / "models" / "final_ensemble"
)

TRAIN_PATH = (
    ROOT
    / "data"
    / "processed"
    / "train_physics_validated_features.csv"
)

EVALUATION_DIR = (
    ROOT / "reports" / "final_test_evaluation"
)

REPORT_DIR = (
    ROOT / "reports" / "final_model_explainability"
)

EXPECTED_MANIFEST_SHA256 = (
    "81bf59606ad56530232f0119e251617a266"
    "7b711e079a0ca4f7069ae642673b0"
)

EXPECTED_TRAIN_RECORDS = 5540

RANDOM_SEED = 42

PERMUTATION_SAMPLE_SIZE = 1024

PERMUTATION_REPEATS = 5

BACKGROUND_SIZE = 24

LOCAL_CASE_QUANTILES = [
    0.10,
    0.40,
    0.70,
    0.95
]

PRIMARY = (
    "Ridge_GB_GBRawF2_CBNative_Equal"
)

VALIDATION_RECORDS = []


# ============================================================
# 2. FEATURE GROUP DEFINITIONS
# ============================================================

# Related engineered features are changed together
# to preserve relationships within each feature group.

FEATURE_GROUPS = {

    "Vehicle_Identity": [
        "brand",
        "brand_model",
        "name"
    ],

    "Vehicle_Age_And_Usage": [
        "year",
        "vehicle_age",
        "km_driven",
        "log_km_driven",
        "annual_km_estimate"
    ],

    "Engine_Power_And_Torque": [
        "engine_cc",
        "engine_litres",
        "max_power_bhp",
        "power_density",
        "torque_nm",
        "torque_density",
        "torque_rpm_min",
        "torque_rpm_max",
        "rpm_range",
        "rpm_midpoint",
        "engine_missing",
        "power_missing",
        "torque_missing",
        "rpm_missing"
    ],

    "Fuel_And_Mileage": [
        "fuel",
        "mileage_kmpl",
        "mileage_kmkg",
        "mileage_kmpl_applicable",
        "mileage_kmkg_applicable",
        "mileage_missing",
        "mileage_unit_unknown"
    ],

    "Seating_Capacity": [
        "seats",
        "seats_missing"
    ],

    "Ownership": [
        "owner"
    ],

    "Transmission": [
        "transmission"
    ],

    "Seller_Type": [
        "seller_type"
    ]
}


MODEL_LABELS = {
    "Ridge": "Ridge",
    "GB": "GB Log",
    "GBRawF2": "GB Raw",
    "CBNative": "CatBoost",
    PRIMARY: "Final Ensemble"
}


# ============================================================
# 3. VALIDATION AND INTEGRITY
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


def model_fingerprints():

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

    for relative_path, expected in (
        fingerprints.items()
    ):

        path = (
            ROOT / relative_path
        ).resolve()

        require(
            path.is_relative_to(ROOT),
            f"Invalid source path: {path}"
        )

        require(
            path.is_file(),
            f"Missing historical source: {path}"
        )

        require(
            sha256_file(path) == expected,
            f"Modified historical source: {path}"
        )

    return len(fingerprints)


# ============================================================
# 4. PREFLIGHT AND DATA LOADING
# ============================================================

def prepare_experiment():

    status = read_json(
        EVALUATION_DIR
        / "evaluation_status.json"
    )

    check(
        "Independent evaluation completed",
        status["Status"] == "Completed"
    )

    check(
        "Final model unchanged during evaluation",
        status["Final_Model_Changed"] is False
    )

    bundle = load_final_bundle(
        MODEL_DIR
    )

    manifest = bundle["manifest"]

    registry = bundle["registry"]

    check(
        "Frozen selection manifest verified",
        registry[
            "Selection_Manifest_SHA256"
        ] == EXPECTED_MANIFEST_SHA256
    )

    check(
        "Expected final primary model",
        manifest["Primary_Model_ID"]
        == PRIMARY
    )

    check(
        "Four frozen base models available",
        set(bundle["models"])
        == set(ALIASES)
    )

    source_count = verify_historical_sources(
        manifest
    )

    check(
        "Historical research sources verified",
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

    data = pd.read_csv(
        TRAIN_PATH
    ).reset_index(drop=True)

    check(
        "Expected training dataset shape",
        data.shape == (
            EXPECTED_TRAIN_RECORDS,
            45
        )
    )

    y = data[
        "selling_price"
    ].to_numpy(dtype=float)

    check(
        "Valid training targets",
        np.isfinite(y).all()
        and (y > 0).all()
    )

    specifications = manifest[
        "Base_Model_Specifications"
    ]

    input_columns = list(
        dict.fromkeys([
            column

            for alias in ALIASES

            for column in specifications[
                alias
            ]["Input_Columns"]
        ])
    )

    grouped_columns = [
        column

        for columns in FEATURE_GROUPS.values()

        for column in columns
    ]

    missing_groups = (
        set(input_columns)
        - set(grouped_columns)
    )

    unexpected_groups = (
        set(grouped_columns)
        - set(input_columns)
    )

    print(
        "\nUngrouped model inputs:",
        sorted(missing_groups)
    )

    print(
        "Unexpected grouped inputs:",
        sorted(unexpected_groups)
    )

    check(
        "Every model input assigned to a feature group",
        not missing_groups
        and not unexpected_groups
    )

    check(
        "Feature groups do not overlap",
        len(grouped_columns)
        == len(set(grouped_columns))
    )

    check(
        "Target excluded from explanatory inputs",
        "selling_price" not in input_columns
    )

    check(
        "Eight explanatory feature groups",
        len(FEATURE_GROUPS) == 8
    )

    X = data.loc[
        :,
        input_columns
    ].copy()

    print(
        "\nUnique ensemble input features:",
        len(input_columns)
    )

    group_rows = []

    for group_name, columns in (
        FEATURE_GROUPS.items()
    ):

        print(
            f"{group_name}: {len(columns)} features"
        )

        for column in columns:

            group_rows.append({
                "Feature_Group": group_name,

                "Input_Feature": column
            })

    return (
        bundle,
        data,
        X,
        y,
        training_hash,
        source_count,
        pd.DataFrame(group_rows)
    )


# ============================================================
# 5. FROZEN ENSEMBLE INFERENCE
# ============================================================

def predict_all(bundle, X):

    components = predict_components(
        bundle,
        X
    )

    predictions = {
        alias: components[
            alias
        ]["predicted"]

        for alias in ALIASES
    }

    predictions[PRIMARY] = np.mean(
        np.column_stack([
            predictions[alias]

            for alias in ALIASES
        ]),
        axis=1
    )

    corrections = {
        alias: int(
            components[
                alias
            ]["corrections"].sum()
        )

        for alias in ALIASES
    }

    require(
        all(
            len(predicted) == len(X)
            and np.isfinite(predicted).all()
            and (predicted > 0).all()

            for predicted in predictions.values()
        ),
        "Invalid explanation prediction output"
    )

    return predictions, corrections


# ============================================================
# 6. GROUPED PERMUTATION IMPORTANCE
# ============================================================

def grouped_permutation_importance(
    bundle,
    X,
    y
):

    generator = np.random.default_rng(
        RANDOM_SEED
    )

    sample_positions = np.sort(
        generator.choice(
            len(X),
            size=PERMUTATION_SAMPLE_SIZE,
            replace=False
        )
    )

    sample = X.iloc[
        sample_positions
    ].reset_index(drop=True)

    actual = y[
        sample_positions
    ]

    baseline, baseline_corrections = (
        predict_all(
            bundle,
            sample
        )
    )

    baseline_mae = {
        model_id: np.mean(
            np.abs(
                predicted - actual
            )
        )

        for model_id, predicted in (
            baseline.items()
        )
    }

    permutations = [
        generator.permutation(
            len(sample)
        )

        for _ in range(
            PERMUTATION_REPEATS
        )
    ]

    rows = []

    correction_count = sum(
        baseline_corrections.values()
    )

    for group_name, columns in (
        FEATURE_GROUPS.items()
    ):

        print("\n" + "-" * 70)

        print(
            "PERMUTATION GROUP:",
            group_name
        )

        for repeat, order in enumerate(
            permutations,
            start=1
        ):

            modified = sample.copy()

            modified[columns] = (
                sample[columns]
                .iloc[order]
                .reset_index(drop=True)
            )

            permuted, corrections = (
                predict_all(
                    bundle,
                    modified
                )
            )

            correction_count += sum(
                corrections.values()
            )

            for model_id, predicted in (
                permuted.items()
            ):

                permuted_mae = np.mean(
                    np.abs(
                        predicted - actual
                    )
                )

                mae_increase = (
                    permuted_mae
                    - baseline_mae[model_id]
                )

                prediction_change = np.mean(
                    np.abs(
                        predicted
                        - baseline[model_id]
                    )
                )

                rows.append({
                    "Model_ID": model_id,

                    "Feature_Group": group_name,

                    "Repeat": repeat,

                    "Sample_Records": len(sample),

                    "Baseline_MAE_INR": (
                        baseline_mae[model_id]
                    ),

                    "Permuted_MAE_INR": (
                        permuted_mae
                    ),

                    "MAE_Increase_INR": (
                        mae_increase
                    ),

                    "Mean_Prediction_Change_INR": (
                        prediction_change
                    )
                })

            ensemble_mae = np.mean(
                np.abs(
                    permuted[PRIMARY]
                    - actual
                )
            )

            print(
                f"Repeat {repeat}/"
                f"{PERMUTATION_REPEATS} | "
                f"Ensemble MAE increase: "
                f"INR "
                f"{ensemble_mae - baseline_mae[PRIMARY]:,.2f}"
            )

    details = pd.DataFrame(rows)

    summary = (
        details.groupby(
            [
                "Model_ID",
                "Feature_Group"
            ],
            as_index=False
        )
        .agg(

            Mean_Baseline_MAE_INR=(
                "Baseline_MAE_INR",
                "mean"
            ),

            Mean_Permuted_MAE_INR=(
                "Permuted_MAE_INR",
                "mean"
            ),

            Mean_MAE_Increase_INR=(
                "MAE_Increase_INR",
                "mean"
            ),

            SD_MAE_Increase_INR=(
                "MAE_Increase_INR",
                "std"
            ),

            Mean_Prediction_Change_INR=(
                "Mean_Prediction_Change_INR",
                "mean"
            )
        )
    )

    summary["MAE_Increase_Percentage"] = (
        summary["Mean_MAE_Increase_INR"]
        / summary["Mean_Baseline_MAE_INR"]
        * 100
    )

    summary = summary.sort_values(
        [
            "Model_ID",
            "Mean_MAE_Increase_INR"
        ],
        ascending=[
            True,
            False
        ]
    ).reset_index(drop=True)

    check(
        "Expected permutation detail records",
        len(details)
        == 8 * 5 * 5
    )

    check(
        "Expected aggregated importance records",
        len(summary)
        == 8 * 5
    )

    check(
        "All grouped importance values finite",
        np.isfinite(
            summary[
                "Mean_MAE_Increase_INR"
            ]
        ).all()
    )

    return (
        details,
        summary,
        sample_positions,
        sample,
        baseline,
        correction_count
    )


# ============================================================
# 7. EXACT GROUPED SHAPLEY VALUES
# ============================================================

def grouped_shapley_values(
    bundle,
    data,
    X,
    sample_positions,
    sample,
    baseline
):

    group_names = list(
        FEATURE_GROUPS.keys()
    )

    group_count = len(
        group_names
    )

    coalition_count = (
        2 ** group_count
    )

    prediction_order = np.argsort(
        baseline[PRIMARY],
        kind="stable"
    )

    case_positions = [
        prediction_order[
            int(
                quantile
                * (len(sample) - 1)
            )
        ]

        for quantile in LOCAL_CASE_QUANTILES
    ]

    training_case_positions = (
        sample_positions[
            case_positions
        ]
    )

    candidates = np.setdiff1d(
        np.arange(len(X)),
        training_case_positions
    )

    generator = np.random.default_rng(
        RANDOM_SEED + 1
    )

    background_positions = generator.choice(
        candidates,
        size=BACKGROUND_SIZE,
        replace=False
    )

    background = X.iloc[
        background_positions
    ].reset_index(drop=True)

    background_predictions, corrections = (
        predict_all(
            bundle,
            background
        )
    )

    background_reference = np.mean(
        background_predictions[PRIMARY]
    )

    correction_count = sum(
        corrections.values()
    )

    contribution_rows = []

    case_rows = []

    component_rows = []

    coalition_rows = []

    for case_number, sample_position in enumerate(
        case_positions,
        start=1
    ):

        case_id = (
            f"Case_{case_number:02d}"
        )

        original_position = int(
            sample_positions[
                sample_position
            ]
        )

        case = X.iloc[
            [original_position]
        ].reset_index(drop=True)

        # A fixed training donor background is used.
        # Features belonging to present coalitions
        # are replaced with the selected vehicle's values.

        repeated_case = pd.concat(
            [case] * BACKGROUND_SIZE,
            ignore_index=True
        )

        coalition_frames = []

        print("\n" + "=" * 70)

        print(
            "LOCAL EXPLANATION:",
            case_id
        )

        print(
            "Vehicle:",
            data.iloc[
                original_position
            ]["name"]
        )

        for mask in range(
            coalition_count
        ):

            hybrid = background.copy()

            for group_index, group_name in (
                enumerate(group_names)
            ):

                if mask & (
                    1 << group_index
                ):

                    columns = FEATURE_GROUPS[
                        group_name
                    ]

                    hybrid[columns] = (
                        repeated_case[columns]
                    )

            coalition_frames.append(
                hybrid
            )

        coalition_input = pd.concat(
            coalition_frames,
            ignore_index=True
        )

        # All 256 coalitions are evaluated exactly
        # against the same 24 donor backgrounds.

        predictions, corrections = (
            predict_all(
                bundle,
                coalition_input
            )
        )

        correction_count += sum(
            corrections.values()
        )

        values = predictions[
            PRIMARY
        ].reshape(
            coalition_count,
            BACKGROUND_SIZE
        ).mean(axis=1)

        shapley = np.zeros(
            group_count,
            dtype=float
        )

        for group_index in range(
            group_count
        ):

            group_bit = (
                1 << group_index
            )

            for mask in range(
                coalition_count
            ):

                if mask & group_bit:
                    continue

                coalition_size = (
                    mask.bit_count()
                )

                coefficient = (
                    1.0
                    / (
                        group_count
                        * math.comb(
                            group_count - 1,
                            coalition_size
                        )
                    )
                )

                next_mask = (
                    mask | group_bit
                )

                shapley[group_index] += (
                    coefficient
                    * (
                        values[next_mask]
                        - values[mask]
                    )
                )

        reference = float(
            values[0]
        )

        full_prediction = float(
            values[-1]
        )

        reconstructed = float(
            reference
            + shapley.sum()
        )

        original_prediction = float(
            baseline[
                PRIMARY
            ][sample_position]
        )

        reconstruction_error = abs(
            reconstructed
            - full_prediction
        )

        check(
            f"{case_id}: shared reference reproduced",
            np.isclose(
                reference,
                background_reference,
                atol=0.01,
                rtol=1e-10
            )
        )

        check(
            f"{case_id}: original prediction reproduced",
            np.isclose(
                original_prediction,
                full_prediction,
                atol=0.01,
                rtol=1e-10
            )
        )

        check(
            f"{case_id}: Shapley reconstruction",
            reconstruction_error <= 0.01
        )

        case_rows.append({
            "Case_ID": case_id,

            "Training_Row_Index": original_position,

            "Vehicle_Name": data.iloc[
                original_position
            ]["name"],

            "Predicted_Price_Quantile": (
                LOCAL_CASE_QUANTILES[
                    case_number - 1
                ]
            ),

            "Reference_Prediction_INR": reference,

            "Final_Prediction_INR": (
                full_prediction
            ),

            "Reconstructed_Prediction_INR": (
                reconstructed
            ),

            "Reconstruction_Error_INR": (
                reconstruction_error
            )
        })

        for group_name, value in zip(
            group_names,
            shapley
        ):

            contribution_rows.append({
                "Case_ID": case_id,

                "Feature_Group": group_name,

                "Shapley_Contribution_INR": value,

                "Absolute_Contribution_INR": (
                    abs(value)
                ),

                "Direction": (
                    "Increases_Prediction"

                    if value > 0

                    else "Decreases_Prediction"

                    if value < 0

                    else "No_Contribution"
                )
            })

        for alias in ALIASES:

            component_prediction = float(
                baseline[alias][
                    sample_position
                ]
            )

            component_rows.append({
                "Case_ID": case_id,

                "Alias": alias,

                "Component_Prediction_INR": (
                    component_prediction
                ),

                "Ensemble_Weight": 0.25,

                "Weighted_Contribution_INR": (
                    component_prediction * 0.25
                )
            })

        for mask, value in enumerate(
            values
        ):

            coalition_rows.append({
                "Case_ID": case_id,

                "Coalition_Mask": mask,

                "Present_Groups": "|".join([
                    group_name

                    for group_index, group_name in
                    enumerate(group_names)

                    if mask & (
                        1 << group_index
                    )
                ]),

                "Expected_Prediction_INR": value,

                "Background_Records": (
                    BACKGROUND_SIZE
                )
            })

        print(
            "Reference prediction: "
            f"INR {reference:,.2f}"
        )

        print(
            "Final prediction: "
            f"INR {full_prediction:,.2f}"
        )

        print(
            "Shapley reconstruction error: "
            f"INR {reconstruction_error:.10f}"
        )

    contribution_frame = pd.DataFrame(
        contribution_rows
    )

    cases_frame = pd.DataFrame(
        case_rows
    )

    component_frame = pd.DataFrame(
        component_rows
    )

    coalition_frame = pd.DataFrame(
        coalition_rows
    )

    check(
        "Four local vehicle explanations",
        len(cases_frame) == 4
    )

    check(
        "Thirty-two grouped Shapley contributions",
        len(contribution_frame)
        == 4 * 8
    )

    check(
        "All 1024 coalitions evaluated",
        len(coalition_frame)
        == 4 * 256
    )

    check(
        "Sixteen ensemble component contributions",
        len(component_frame)
        == 4 * 4
    )

    for case_id in cases_frame[
        "Case_ID"
    ]:

        component_sum = component_frame.loc[
            component_frame["Case_ID"]
            == case_id,

            "Weighted_Contribution_INR"
        ].sum()

        final_value = cases_frame.loc[
            cases_frame["Case_ID"]
            == case_id,

            "Final_Prediction_INR"
        ].iloc[0]

        check(
            f"{case_id}: weighted components sum correctly",
            np.isclose(
                component_sum,
                final_value,
                atol=0.01,
                rtol=1e-10
            )
        )

    return (
        contribution_frame,
        cases_frame,
        component_frame,
        coalition_frame,
        background_positions,
        background_reference,
        correction_count
    )


# ============================================================
# 8. RESEARCH FIGURES
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR
        / "figures"
        / filename,

        dpi=220,

        bbox_inches="tight"
    )

    plt.close()


def generate_figures(
    importance,
    contributions,
    cases,
    components
):

    primary_importance = (
        importance.loc[
            importance["Model_ID"]
            == PRIMARY
        ]
        .sort_values(
            "Mean_MAE_Increase_INR"
        )
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        primary_importance[
            "Feature_Group"
        ].str.replace("_", " "),

        primary_importance[
            "Mean_MAE_Increase_INR"
        ],

        color="#2563EB"
    )

    plt.axvline(
        0,
        color="black",
        linewidth=1
    )

    plt.xlabel(
        "Mean increase in training-sample MAE (INR)"
    )

    plt.title(
        "Final Ensemble: Grouped Permutation Importance"
    )

    save_figure(
        "01_grouped_permutation_importance.png"
    )

    # Component-level feature sensitivity heatmap.

    matrix = importance.pivot(
        index="Feature_Group",

        columns="Model_ID",

        values="Mean_Prediction_Change_INR"
    )

    matrix = matrix.reindex(
        columns=[
            *ALIASES,
            PRIMARY
        ]
    )

    plt.figure(figsize=(10, 7))

    plt.imshow(
        matrix.to_numpy(),
        cmap="Blues",
        aspect="auto"
    )

    plt.xticks(
        range(len(matrix.columns)),

        [
            MODEL_LABELS[name]

            for name in matrix.columns
        ],

        rotation=25,
        ha="right"
    )

    plt.yticks(
        range(len(matrix.index)),

        [
            name.replace("_", " ")

            for name in matrix.index
        ]
    )

    plt.colorbar(
        label="Mean absolute prediction change (INR)"
    )

    plt.title(
        "Feature-Group Sensitivity Across Models"
    )

    save_figure(
        "02_component_feature_sensitivity.png"
    )

    # Local signed Shapley contributions.

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(16, 11)
    )

    for axis, (_, case) in zip(
        axes.flat,
        cases.iterrows()
    ):

        selected = contributions.loc[
            contributions["Case_ID"]
            == case["Case_ID"]
        ].sort_values(
            "Absolute_Contribution_INR"
        )

        values = selected[
            "Shapley_Contribution_INR"
        ]

        colors = [
            "#16803D"
            if value >= 0
            else "#DC2626"

            for value in values
        ]

        axis.barh(
            selected[
                "Feature_Group"
            ].str.replace("_", " "),

            values,

            color=colors
        )

        axis.axvline(
            0,
            color="black",
            linewidth=1
        )

        axis.set_title(
            f"{case['Case_ID']}: "
            f"INR "
            f"{case['Final_Prediction_INR']:,.0f}"
        )

        axis.set_xlabel(
            "Shapley contribution (INR)"
        )

    figure.suptitle(
        "Local Grouped Shapley Explanations",
        fontsize=16
    )

    save_figure(
        "03_local_grouped_shapley.png"
    )

    # Model contributions to individual predictions.

    matrix = components.pivot(
        index="Case_ID",

        columns="Alias",

        values="Component_Prediction_INR"
    ).reindex(
        columns=list(ALIASES)
    )

    axis = matrix.plot(
        kind="bar",

        figsize=(12, 7),

        color=[
            "#64748B",
            "#2563EB",
            "#F59E0B",
            "#16A34A"
        ]
    )

    axis.set_ylabel(
        "Individual model prediction (INR)"
    )

    axis.set_xlabel(
        "Representative training vehicle"
    )

    axis.set_title(
        "Base Model Predictions for Local Cases"
    )

    plt.xticks(
        rotation=0
    )

    save_figure(
        "04_local_component_predictions.png"
    )

    figure_count = len(
        list(
            (
                REPORT_DIR / "figures"
            ).glob("*.png")
        )
    )

    check(
        "Four explainability figures generated",
        figure_count == 4
    )

    return figure_count


# ============================================================
# 9. MAIN EXPERIMENT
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
        "PHASE 10A: MODEL EXPLAINABILITY"
    )

    print("=" * 80)

    (
        bundle,
        data,
        X,
        y,
        training_hash,
        source_count,
        group_mapping
    ) = prepare_experiment()

    print("\nPREFLIGHT CHECKS PASSED")

    print(
        "Training records:",
        len(X)
    )

    print(
        "Unique model input features:",
        X.shape[1]
    )

    print(
        "Explanatory feature groups:",
        len(FEATURE_GROUPS)
    )

    print(
        "Model training required: 0"
    )

    print(
        "Reserved test dataset access: False"
    )

    if args.preflight:

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print(
            "No explainability analysis performed."
        )

        return

    require(
        not REPORT_DIR.exists(),
        "Explainability output already exists. "
        "Do not overwrite the existing research reports."
    )

    fingerprints_before = (
        model_fingerprints()
    )

    (
        permutation_details,
        importance,
        sample_positions,
        sample,
        baseline,
        permutation_corrections
    ) = grouped_permutation_importance(
        bundle,
        X,
        y
    )

    (
        contributions,
        cases,
        components,
        coalitions,
        background_positions,
        background_reference,
        shapley_corrections
    ) = grouped_shapley_values(
        bundle,
        data,
        X,
        sample_positions,
        sample,
        baseline
    )

    check(
        "Final model artifacts unchanged",
        model_fingerprints()
        == fingerprints_before
    )

    check(
        "Training dataset unchanged",
        sha256_file(TRAIN_PATH)
        == training_hash
    )

    check(
        "Historical sources unchanged",
        verify_historical_sources(
            bundle["manifest"]
        ) == source_count
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    (
        REPORT_DIR / "figures"
    ).mkdir()

    figure_count = generate_figures(
        importance,
        contributions,
        cases,
        components
    )

    tables = {

        "feature_group_mapping.csv":
            group_mapping,

        "permutation_importance_details.csv":
            permutation_details,

        "grouped_feature_importance.csv":
            importance,

        "local_shapley_contributions.csv":
            contributions,

        "local_vehicle_explanations.csv":
            cases,

        "local_component_contributions.csv":
            components,

        "shapley_coalition_values.csv":
            coalitions,

        "permutation_sample_indices.csv":
            pd.DataFrame({
                "Training_Row_Index":
                    sample_positions
            }),

        "shapley_background_indices.csv":
            pd.DataFrame({
                "Training_Row_Index":
                    background_positions
            })
    }

    for filename, table in tables.items():

        table.to_csv(
            REPORT_DIR / filename,
            index=False
        )

    primary_importance = (
        importance.loc[
            importance["Model_ID"]
            == PRIMARY
        ]
        .sort_values(
            "Mean_MAE_Increase_INR",
            ascending=False
        )
        .reset_index(drop=True)
    )

    primary_importance.insert(
        0,

        "Importance_Rank",

        np.arange(
            1,
            len(primary_importance) + 1
        )
    )

    primary_importance.to_csv(
        REPORT_DIR
        / "final_ensemble_feature_ranking.csv",

        index=False
    )

    validation = pd.DataFrame(
        VALIDATION_RECORDS
    )

    validation.to_csv(
        REPORT_DIR
        / "explainability_validation.csv",

        index=False
    )

    maximum_reconstruction_error = (
        cases[
            "Reconstruction_Error_INR"
        ].max()
    )

    summary = pd.DataFrame(
        [
            ("Experiment", "E10-A"),

            ("Final Model", PRIMARY),

            ("Training Records", len(X)),

            ("Unique Model Input Features", X.shape[1]),

            ("Feature Groups", 8),

            ("Frozen Base Models", 4),

            ("Permutation Sample Records", len(sample)),

            (
                "Permutation Repetitions",
                PERMUTATION_REPEATS
            ),

            (
                "Permutation Evaluations",
                8 * PERMUTATION_REPEATS
            ),

            (
                "Permutation Detail Records",
                len(permutation_details)
            ),

            (
                "Aggregated Importance Records",
                len(importance)
            ),

            (
                "Most Influential Feature Group",
                primary_importance.iloc[0][
                    "Feature_Group"
                ]
            ),

            (
                "Largest Mean MAE Increase INR",
                primary_importance.iloc[0][
                    "Mean_MAE_Increase_INR"
                ]
            ),

            ("Local Vehicles Explained", len(cases)),

            (
                "Shapley Background Records",
                BACKGROUND_SIZE
            ),

            ("Coalitions Per Local Vehicle", 256),

            (
                "Total Coalition Evaluations",
                len(coalitions)
            ),

            (
                "Grouped Shapley Contributions",
                len(contributions)
            ),

            (
                "Shared Reference Prediction INR",
                background_reference
            ),

            (
                "Maximum Shapley Reconstruction Error INR",
                maximum_reconstruction_error
            ),

            (
                "Explanation Prediction Corrections",
                permutation_corrections
                + shapley_corrections
            ),

            (
                "Validation Tests Passed",
                int(
                    validation["Passed"].sum()
                )
            ),

            (
                "Historical Sources Verified",
                source_count
            ),

            (
                "Research Figures Generated",
                figure_count
            ),

            ("Additional Model Fits", 0),

            ("Final Model Changed", False),

            ("Model Artifacts Modified", False),

            ("Training Dataset Modified", False),

            ("Reserved Test Dataset Accessed", False),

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
        / "explainability_experiment_summary.csv",
        index=False
    )

    top_group = primary_importance.iloc[0][
        "Feature_Group"
    ]

    report = f"""
# Final Model Explainability Report

Experiment: E10-A

## Model

{PRIMARY}

## Global analysis

Grouped permutation importance was calculated
on a fixed sample of {len(sample)} training records.

Five permutations were performed per feature group.

The most influential feature group was:

{top_group}

Importance measures in-sample MAE changes and
prediction sensitivity, not causal effects.

## Local explanations

Four representative training vehicles were
selected using predicted-price quantiles.

Eight disjoint feature groups were evaluated
with exact Shapley averaging over all 256
coalitions and a fixed 24-record background.

The reference prediction was:

INR {background_reference:,.2f}

Maximum additive reconstruction error:

INR {maximum_reconstruction_error:.10f}

These are exact grouped Shapley values for the
specified finite-background prediction function.

They are not individual-feature TreeSHAP values.

## Limitations

Feature groups preserve related variables within
each group, but combining groups from different
vehicles can produce unrealistic combinations.

Results are conditional on the frozen model,
selected training sample, and donor background.

No causal interpretation should be made.

## Research integrity

- Additional model fits: 0
- Final model changed: False
- Model artifacts modified: False
- Reserved test dataset accessed: False
"""

    (
        REPORT_DIR
        / "FINAL_EXPLAINABILITY_REPORT.md"
    ).write_text(
        report.strip() + "\n",
        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "EXPLAINABILITY EXPERIMENT SUMMARY"
    )

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print("\nFINAL ENSEMBLE FEATURE RANKING")

    print(
        primary_importance[
            [
                "Importance_Rank",
                "Feature_Group",
                "Mean_MAE_Increase_INR",
                "Mean_Prediction_Change_INR"
            ]
        ].to_string(index=False)
    )

    print("\nLOCAL VEHICLE EXPLANATIONS")

    print(
        cases.to_string(index=False)
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 10A COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)

    print(
        "No additional model training performed."
    )

    print(
        "Final saved model remains unchanged."
    )

    print(
        "\nReports saved to:",
        REPORT_DIR
    )


if __name__ == "__main__":

    main()
