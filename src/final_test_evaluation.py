
"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 9: INDEPENDENT RESERVED TEST EVALUATION

Experiment: E09

Evaluates the frozen final model and seven
predeclared comparison candidates.

No model training or model selection is performed.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import stacking_ensemble_optimization as sc

from final_prediction_pipeline import (
    ALIASES,
    require,
    sha256_file,
    read_json,
    write_json,
    load_final_bundle,
    predict_components,
    build_candidate_predictions,
    predict_final
)


# ============================================================
# 1. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    ROOT / "models" / "final_ensemble"
)

SELECTION_DIR = (
    ROOT / "reports" / "final_model_selection"
)

TRAINING_REPORT_DIR = (
    ROOT / "reports" / "final_model_training"
)

REPORT_DIR = (
    ROOT / "reports" / "final_test_evaluation"
)

TRAIN_PATH = (
    ROOT
    / "data"
    / "processed"
    / "train_physics_validated_features.csv"
)

TEST_PATH = (
    ROOT
    / "data"
    / "processed"
    / "test_physics_validated_features.csv"
)

EXPECTED_TRAIN_RECORDS = 5540

EXPECTED_TEST_RECORDS = 1386

EXPECTED_CANDIDATES = 8

BOOTSTRAP_REPETITIONS = 2000

RANDOM_SEED = 42

PREMIUM_THRESHOLD = 2_000_000

EXPECTED_MANIFEST_SHA256 = (
    "81bf59606ad56530232f0119e251617a266"
    "7b711e079a0ca4f7069ae642673b0"
)

VALIDATION_RECORDS = []


# ============================================================
# 2. VALIDATION FUNCTIONS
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


def directory_fingerprints(directory):

    return {
        path.name: sha256_file(path)

        for path in sorted(
            directory.iterdir()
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
            f"Invalid historical source: {path}"
        )

        require(
            path.is_file(),
            f"Missing historical source: {path}"
        )

        require(
            sha256_file(path) == expected,
            f"Historical source modified: {path}"
        )

    return len(fingerprints)


def verify_training_report():

    validation = pd.read_csv(
        TRAINING_REPORT_DIR
        / "final_training_validation.csv"
    )

    passed = (
        validation["Passed"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    check(
        "All 85 final training validations passed",
        len(validation) == 85
        and passed.all()
    )

    serialization = pd.read_csv(
        TRAINING_REPORT_DIR
        / "serialization_validation.csv"
    )

    check(
        "Four serialization checks passed",
        len(serialization) == 4
        and serialization[
            "Passed"
        ].astype(str).str.lower().eq(
            "true"
        ).all()
    )

    check(
        "Exact serialization reproduction",
        (
            serialization[
                "Maximum_Absolute_Difference_INR"
            ] == 0
        ).all()
    )

    summary = pd.read_csv(
        TRAINING_REPORT_DIR
        / "final_training_summary.csv"
    )

    values = dict(
        zip(
            summary["Metric"],
            summary["Value"]
        )
    )

    check(
        "Exactly four final models trained",
        int(
            values["Completed Final Model Fits"]
        ) == 4
    )

    check(
        "Reserved test excluded from final training",
        str(
            values[
                "Reserved Test Dataset Accessed"
            ]
        ).lower() == "false"
    )

    check(
        "Final model saved",
        str(
            values["Production Model Saved"]
        ).lower() == "true"
    )

    return values


# ============================================================
# 3. PREFLIGHT
# ============================================================

def preflight():

    check(
        "Final model directory exists",
        MODEL_DIR.is_dir()
    )

    check(
        "Final training reports exist",
        TRAINING_REPORT_DIR.is_dir()
    )

    check(
        "Eight final bundle files available",
        len(
            directory_fingerprints(MODEL_DIR)
        ) == 8
    )

    original_manifest = (
        SELECTION_DIR
        / "final_model_manifest.json"
    )

    check(
        "Original frozen selection unchanged",
        sha256_file(original_manifest)
        == EXPECTED_MANIFEST_SHA256
    )

    train_summary = verify_training_report()

    bundle = load_final_bundle(
        MODEL_DIR,
        strict_versions=True
    )

    manifest = bundle["manifest"]

    registry = bundle["registry"]

    check(
        "Saved model matches approved selection",
        registry["Selection_Manifest_SHA256"]
        == EXPECTED_MANIFEST_SHA256
    )

    check(
        "Four saved models loaded",
        set(bundle["models"]) == set(ALIASES)
    )

    check(
        "All component artifacts verified",
        len(
            registry["Artifact_Fingerprints"]
        ) == 5
    )

    check(
        "Primary ensemble weights unchanged",
        np.array_equal(
            manifest["Primary_Weights"],
            [0.25, 0.25, 0.25, 0.25]
        )
    )

    check(
        "Eight candidates predeclared",
        len(
            manifest[
                "Reserved_Test_Evaluation_Candidates"
            ]
        ) == EXPECTED_CANDIDATES
    )

    check(
        "Training dataset fingerprint unchanged",
        sha256_file(TRAIN_PATH)
        == manifest[
            "Training_Source_SHA256"
        ]
    )

    source_count = verify_historical_sources(
        manifest
    )

    check(
        "180 historical sources verified",
        source_count == 180
    )

    # Existence check only.
    # Test contents are not read during preflight.

    check(
        "Reserved test file exists",
        TEST_PATH.is_file()
    )

    check(
        "Training and test paths are different",
        TRAIN_PATH.resolve()
        != TEST_PATH.resolve()
    )

    return (
        bundle,
        train_summary,
        source_count
    )


# ============================================================
# 4. TEST DATA AND SPLIT AUDIT
# ============================================================

def load_test_data():

    train = pd.read_csv(
        TRAIN_PATH
    ).reset_index(drop=True)

    test_hash = sha256_file(
        TEST_PATH
    )

    test = pd.read_csv(
        TEST_PATH
    ).reset_index(drop=True)

    check(
        "Expected full training records",
        len(train) == EXPECTED_TRAIN_RECORDS
    )

    check(
        "Expected reserved test records",
        len(test) == EXPECTED_TEST_RECORDS
    )

    check(
        "Expected test dataset schema",
        list(train.columns)
        == list(test.columns)
        and test.shape[1] == 45
    )

    check(
        "Unique test column names",
        test.columns.is_unique
    )

    y = test[
        "selling_price"
    ].to_numpy(dtype=float)

    check(
        "Finite test selling prices",
        np.isfinite(y).all()
    )

    check(
        "Positive test selling prices",
        (y > 0).all()
    )

    check(
        "Complete test model-family information",
        test["brand_model"].notna().all()
    )

    check(
        "Complete test brand information",
        test["brand"].notna().all()
    )

    seen_family = test[
        "brand_model"
    ].isin(
        train["brand_model"]
    ).to_numpy()

    seen_brand = test[
        "brand"
    ].isin(
        train["brand"]
    ).to_numpy()

    # Audit exact matches of complete processed rows.
    # No records are removed or changed.

    combined = pd.concat(
        [train, test],
        ignore_index=True
    )

    row_hashes = pd.util.hash_pandas_object(
        combined,
        index=False
    )

    training_hashes = row_hashes.iloc[
        :len(train)
    ]

    testing_hashes = row_hashes.iloc[
        len(train):
    ]

    processed_overlap = testing_hashes.isin(
        training_hashes
    ).to_numpy()

    split_audit = pd.DataFrame({
        "Test_Row_Index": np.arange(len(test)),

        "Brand": test["brand"],

        "Brand_Model": test["brand_model"],

        "Family_Seen_In_Training": seen_family,

        "Brand_Seen_In_Training": seen_brand,

        "Identical_Processed_Training_Row": (
            processed_overlap
        )
    })

    print(
        "\nPreviously seen family records:",
        int(seen_family.sum())
    )

    print(
        "Previously unseen family records:",
        int((~seen_family).sum())
    )

    print(
        "Identical processed-row overlaps:",
        int(processed_overlap.sum())
    )

    if processed_overlap.any():

        print(
            "WARNING: Exact processed-row matches "
            "were detected across the split. "
            "This must be reported as a limitation."
        )

    X = test.drop(
        columns=["selling_price"]
    )

    check(
        "Target excluded from prediction input",
        "selling_price" not in X.columns
    )

    return (
        train,
        test,
        X,
        y,
        seen_family,
        seen_brand,
        split_audit,
        test_hash
    )


# ============================================================
# 5. GENERATE PREDICTIONS
# ============================================================

def evaluate_candidates(bundle, X, y):

    manifest = bundle["manifest"]

    components = predict_components(
        bundle,
        X
    )

    corrections = []

    for alias, item in components.items():

        check(
            f"{alias}: complete test predictions",
            len(item["predicted"])
            == EXPECTED_TEST_RECORDS
        )

        check(
            f"{alias}: finite predictions",
            np.isfinite(
                item["predicted"]
            ).all()
        )

        check(
            f"{alias}: positive predictions",
            (
                item["predicted"] > 0
            ).all()
        )

        positions = np.flatnonzero(
            item["corrections"]
        )

        for position in positions:

            corrections.append({
                "Alias": alias,

                "Test_Row_Index": int(
                    position
                ),

                "Original_Prediction_INR": float(
                    item["raw"][position]
                ),

                "Corrected_Prediction_INR": float(
                    item["predicted"][position]
                )
            })

    predictions = build_candidate_predictions(
        manifest,
        components
    )

    roles = {
        item["Model_ID"]: item["Role"]

        for item in manifest[
            "Reserved_Test_Evaluation_Candidates"
        ]
    }

    metric_rows = []

    prediction_frames = []

    for model_id, predicted in (
        predictions.items()
    ):

        metrics = sc.metrics(
            y,
            predicted
        )

        metric_rows.append({
            "Model_ID": model_id,

            "Role": roles[model_id],

            **metrics
        })

        prediction_frames.append(
            pd.DataFrame({
                "Model_ID": model_id,

                "Test_Row_Index": np.arange(
                    len(y)
                ),

                "Actual_Price_INR": y,

                "Predicted_Price_INR": predicted,

                "Residual_INR": (
                    y - predicted
                ),

                "Error_INR": (
                    predicted - y
                ),

                "Absolute_Error_INR": np.abs(
                    predicted - y
                ),

                "Percentage_Error": (
                    np.abs(predicted - y)
                    / y * 100
                )
            })
        )

    metrics = (
        pd.DataFrame(metric_rows)
        .sort_values(
            "MAE_INR",
            kind="stable"
        )
        .reset_index(drop=True)
    )

    metrics.insert(
        0,
        "Test_MAE_Rank",
        np.arange(1, len(metrics) + 1)
    )

    predictions_frame = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    primary_id = manifest[
        "Primary_Model_ID"
    ]

    primary = predictions[primary_id]

    manual = np.mean(
        np.column_stack([
            components[alias]["predicted"]

            for alias in ALIASES
        ]),
        axis=1
    )

    check(
        "Frozen primary ensemble reproduced",
        np.allclose(
            primary,
            manual,
            atol=0.01,
            rtol=1e-10
        )
    )

    check(
        "Reusable final prediction interface reproduced",
        np.allclose(
            predict_final(
                bundle,
                X
            ).to_numpy(),

            primary,

            atol=0.01,
            rtol=1e-10
        )
    )

    check(
        "All eight candidates evaluated",
        len(metrics)
        == EXPECTED_CANDIDATES
    )

    check(
        "Expected 11088 test predictions",
        len(predictions_frame)
        == EXPECTED_TEST_RECORDS
        * EXPECTED_CANDIDATES
    )

    check(
        "Unique candidate-row pairs",
        not predictions_frame.duplicated(
            subset=[
                "Model_ID",
                "Test_Row_Index"
            ]
        ).any()
    )

    check(
        "All candidate predictions valid",
        np.isfinite(
            predictions_frame[
                "Predicted_Price_INR"
            ]
        ).all()
        and (
            predictions_frame[
                "Predicted_Price_INR"
            ] > 0
        ).all()
    )

    check(
        "Residual sign and reconstruction valid",
        np.allclose(
            predictions_frame[
                "Residual_INR"
            ],

            predictions_frame[
                "Actual_Price_INR"
            ]
            - predictions_frame[
                "Predicted_Price_INR"
            ]
        )
    )

    return (
        metrics,
        predictions_frame,
        predictions,
        pd.DataFrame(
            corrections,
            columns=[
                "Alias",
                "Test_Row_Index",
                "Original_Prediction_INR",
                "Corrected_Prediction_INR"
            ]
        )
    )


# ============================================================
# 6. PRICE SEGMENT AND GENERALIZATION ANALYSIS
# ============================================================

def slice_metrics(y, predicted, mask):

    actual = y[mask]

    estimates = predicted[mask]

    count = len(actual)

    if count == 0:

        return {
            "Records": 0,
            "MAE_INR": np.nan,
            "RMSE_INR": np.nan,
            "MAPE_Percentage": np.nan,
            "Mean_Error_INR": np.nan,
            "Within_20_Percent": np.nan
        }

    error = estimates - actual

    percentage_error = (
        np.abs(error)
        / actual * 100
    )

    return {
        "Records": count,

        "MAE_INR": np.mean(
            np.abs(error)
        ),

        "RMSE_INR": np.sqrt(
            np.mean(error ** 2)
        ),

        "MAPE_Percentage": np.mean(
            percentage_error
        ),

        "Mean_Error_INR": np.mean(
            error
        ),

        "Within_20_Percent": (
            np.mean(
                percentage_error <= 20
            ) * 100
        )
    }


def segment_analysis(predictions, y):

    segments = [
        (
            "Below 2 Lakh",
            y < 200_000
        ),

        (
            "2-5 Lakh",
            (y >= 200_000)
            & (y < 500_000)
        ),

        (
            "5-10 Lakh",
            (y >= 500_000)
            & (y < 1_000_000)
        ),

        (
            "10-20 Lakh",
            (y >= 1_000_000)
            & (y < 2_000_000)
        ),

        (
            "20 Lakh and Above",
            y >= PREMIUM_THRESHOLD
        )
    ]

    rows = []

    for model_id, predicted in (
        predictions.items()
    ):

        for segment, mask in segments:

            rows.append({
                "Model_ID": model_id,

                "Price_Segment": segment,

                **slice_metrics(
                    y,
                    predicted,
                    mask
                )
            })

    result = pd.DataFrame(rows)

    check(
        "Forty price-segment evaluation records",
        len(result) == 8 * 5
    )

    check(
        "Complete price-segment coverage",
        (
            result.groupby(
                "Model_ID"
            )["Records"].sum()
            == EXPECTED_TEST_RECORDS
        ).all()
    )

    return result


def generalization_analysis(
    predictions,
    y,
    seen_family,
    seen_brand
):

    subgroups = [
        (
            "Seen_Model_Family",
            seen_family
        ),

        (
            "Unseen_Model_Family",
            ~seen_family
        ),

        (
            "Seen_Brand",
            seen_brand
        ),

        (
            "Unseen_Brand",
            ~seen_brand
        )
    ]

    rows = []

    for model_id, predicted in (
        predictions.items()
    ):

        for subgroup, mask in subgroups:

            rows.append({
                "Model_ID": model_id,

                "Subgroup": subgroup,

                **slice_metrics(
                    y,
                    predicted,
                    mask
                )
            })

    return pd.DataFrame(rows)


def family_level_analysis(
    test,
    predictions,
    y,
    seen_family,
    primary_id
):

    predicted = predictions[
        primary_id
    ]

    frame = pd.DataFrame({
        "Brand_Model": test[
            "brand_model"
        ].to_numpy(),

        "Seen_In_Training": seen_family,

        "Actual_Price_INR": y,

        "Absolute_Error_INR": np.abs(
            predicted - y
        ),

        "Percentage_Error": (
            np.abs(predicted - y)
            / y * 100
        )
    })

    result = (
        frame.groupby(
            [
                "Brand_Model",
                "Seen_In_Training"
            ]
        )
        .agg(
            Records=(
                "Actual_Price_INR",
                "size"
            ),

            MAE_INR=(
                "Absolute_Error_INR",
                "mean"
            ),

            MAPE_Percentage=(
                "Percentage_Error",
                "mean"
            )
        )
        .reset_index()
        .sort_values(
            "MAE_INR",
            ascending=False
        )
    )

    check(
        "Complete model-family evaluation coverage",
        result["Records"].sum()
        == EXPECTED_TEST_RECORDS
    )

    return result


# ============================================================
# 7. FAMILY-CLUSTER BOOTSTRAP
# ============================================================

def bootstrap_analysis(
    predictions,
    y,
    families,
    primary_id
):

    groups, inverse = np.unique(
        np.asarray(
            families,
            dtype=str
        ),
        return_inverse=True
    )

    group_count = len(groups)

    require(
        group_count > 1,
        "Insufficient model families for bootstrap"
    )

    counts = np.bincount(
        inverse
    )

    random = np.random.default_rng(
        RANDOM_SEED
    )

    samples = random.integers(
        0,
        group_count,
        size=(
            BOOTSTRAP_REPETITIONS,
            group_count
        )
    )

    sampled_counts = (
        counts[samples].sum(axis=1)
    )

    bootstrap_mae = {}

    confidence_rows = []

    for model_id, predicted in (
        predictions.items()
    ):

        absolute_error = np.abs(
            predicted - y
        )

        group_error_sums = np.bincount(
            inverse,
            weights=absolute_error
        )

        estimates = (
            group_error_sums[samples]
            .sum(axis=1)
            / sampled_counts
        )

        bootstrap_mae[
            model_id
        ] = estimates

        lower, upper = np.percentile(
            estimates,
            [2.5, 97.5]
        )

        confidence_rows.append({
            "Model_ID": model_id,

            "Bootstrap_Method": (
                "Vehicle_Family_Cluster"
            ),

            "Bootstrap_Repetitions": (
                BOOTSTRAP_REPETITIONS
            ),

            "Vehicle_Families": group_count,

            "Observed_MAE_INR": (
                absolute_error.mean()
            ),

            "MAE_CI95_Lower_INR": lower,

            "MAE_CI95_Upper_INR": upper
        })

    paired_rows = []

    primary_error = np.abs(
        predictions[primary_id] - y
    )

    for model_id, predicted in (
        predictions.items()
    ):

        if model_id == primary_id:
            continue

        reference_error = np.abs(
            predicted - y
        )

        reduction = (
            reference_error
            - primary_error
        )

        sampled_reduction = (
            bootstrap_mae[model_id]
            - bootstrap_mae[primary_id]
        )

        lower, upper = np.percentile(
            sampled_reduction,
            [2.5, 97.5]
        )

        paired_rows.append({
            "Primary_Model_ID": primary_id,

            "Reference_Model_ID": model_id,

            "Mean_AE_Reduction_INR": (
                reduction.mean()
            ),

            "AE_Reduction_CI95_Lower_INR": lower,

            "AE_Reduction_CI95_Upper_INR": upper,

            "Records_Improved": int(
                (reduction > 0).sum()
            ),

            "Improved_Percentage": (
                np.mean(reduction > 0)
                * 100
            ),

            "Records_Tied": int(
                np.isclose(
                    reduction,
                    0,
                    atol=0.000001,
                    rtol=0
                ).sum()
            )
        })

    confidence = pd.DataFrame(
        confidence_rows
    )

    paired = pd.DataFrame(
        paired_rows
    )

    check(
        "Eight MAE confidence intervals",
        len(confidence) == 8
    )

    check(
        "Seven paired candidate comparisons",
        len(paired) == 7
    )

    check(
        "Finite bootstrap confidence intervals",
        np.isfinite(
            confidence[
                [
                    "MAE_CI95_Lower_INR",
                    "MAE_CI95_Upper_INR"
                ]
            ].to_numpy()
        ).all()
    )

    return confidence, paired


# ============================================================
# 8. RESEARCH FIGURES
# ============================================================

def save_figure(path):

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close()


def generate_figures(
    metrics,
    primary_id,
    y,
    primary,
    segments
):

    figures = REPORT_DIR / "figures"

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    labels = [
        model.replace(
            "_tuned",
            ""
        )
        for model in metrics["Model_ID"]
    ]

    colors = [
        "#16803D"
        if model == primary_id
        else "#788A9E"

        for model in metrics["Model_ID"]
    ]

    plt.figure(figsize=(12, 7))

    plt.barh(
        labels,
        metrics["MAE_INR"],
        color=colors
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Test MAE (INR)")

    plt.title(
        "Independent Reserved Test Comparison"
    )

    save_figure(
        figures / "01_test_model_mae.png"
    )

    plt.figure(figsize=(8, 7))

    plt.scatter(
        y,
        primary,
        alpha=0.45,
        s=17,
        color="#2563EB"
    )

    minimum = min(
        y.min(),
        primary.min()
    )

    maximum = max(
        y.max(),
        primary.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="black"
    )

    plt.xscale("log")

    plt.yscale("log")

    plt.xlabel("Actual selling price (INR)")

    plt.ylabel("Predicted selling price (INR)")

    plt.title(
        "Final Ensemble: Actual vs Predicted"
    )

    save_figure(
        figures / "02_actual_vs_predicted.png"
    )

    plt.figure(figsize=(9, 6))

    plt.scatter(
        primary,
        y - primary,
        alpha=0.45,
        s=17,
        color="#2563EB"
    )

    plt.axhline(
        0,
        linestyle="--",
        color="black"
    )

    plt.xscale("log")

    plt.xlabel("Predicted price (INR)")

    plt.ylabel(
        "Residual: Actual - Predicted (INR)"
    )

    plt.title("Final Ensemble Residual Analysis")

    save_figure(
        figures / "03_residual_analysis.png"
    )

    primary_segments = segments.loc[
        segments["Model_ID"] == primary_id
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(
        primary_segments[
            "Price_Segment"
        ],

        primary_segments["MAE_INR"],

        color="#2563EB"
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.ylabel("MAE (INR)")

    plt.title(
        "Final Ensemble Error by Price Segment"
    )

    save_figure(
        figures / "04_price_segment_mae.png"
    )

    ape = np.sort(
        np.abs(primary - y)
        / y * 100
    )

    cumulative = (
        np.arange(1, len(ape) + 1)
        / len(ape)
        * 100
    )

    plt.figure(figsize=(9, 6))

    plt.step(
        ape,
        cumulative,
        where="post",
        color="#16803D"
    )

    plt.axvline(
        20,
        linestyle="--",
        color="#2563EB",
        label="20% error threshold"
    )

    plt.axvline(
        50,
        linestyle="--",
        color="#DC2626",
        label="50% error threshold"
    )

    plt.xscale("symlog", linthresh=10)

    plt.xlabel(
        "Absolute percentage error (%)"
    )

    plt.ylabel("Cumulative test records (%)")

    plt.title(
        "Final Ensemble Prediction Reliability"
    )

    plt.legend()

    save_figure(
        figures / "05_error_reliability.png"
    )

    figure_count = len(
        list(figures.glob("*.png"))
    )

    check(
        "Five research figures generated",
        figure_count == 5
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
        "PHASE 9: INDEPENDENT RESERVED TEST EVALUATION"
    )

    print("=" * 80)

    if not args.preflight:

        require(
            not REPORT_DIR.exists(),
            "Evaluation directory already exists. "
            "Do not repeat or overwrite the "
            "reserved test experiment."
        )

    (
        bundle,
        training_summary,
        source_count
    ) = preflight()

    manifest = bundle["manifest"]

    primary_id = manifest[
        "Primary_Model_ID"
    ]

    print("\nPREFLIGHT CHECKS PASSED")

    print("Saved base models: 4")

    print("Predeclared evaluation candidates: 8")

    print(
        "Expected reserved test records: 1386"
    )

    print(
        "Additional model fits required: 0"
    )

    print("Reserved test contents accessed: False")

    if args.preflight:

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print(
            "No reserved test predictions generated."
        )

        return

    artifacts_before = (
        directory_fingerprints(MODEL_DIR)
    )

    training_reports_before = (
        directory_fingerprints(
            TRAINING_REPORT_DIR
        )
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    status_path = (
        REPORT_DIR
        / "evaluation_status.json"
    )

    write_json(
        status_path,
        {
            "Experiment": "E09",

            "Status": "Started",

            "Primary_Model_ID": primary_id,

            "Model_Selection_Allowed": False,

            "Hyperparameter_Tuning_Allowed": False,

            "Reserved_Test_Access_Started": True
        }
    )

    try:

        print(
            "\nOpening reserved test dataset "
            "for independent evaluation..."
        )

        (
            train,
            test,
            X,
            y,
            seen_family,
            seen_brand,
            split_audit,
            test_hash
        ) = load_test_data()

        (
            metrics,
            test_predictions,
            predictions,
            corrections
        ) = evaluate_candidates(
            bundle,
            X,
            y
        )

        segments = segment_analysis(
            predictions,
            y
        )

        generalization = (
            generalization_analysis(
                predictions,
                y,
                seen_family,
                seen_brand
            )
        )

        family_metrics = family_level_analysis(
            test,
            predictions,
            y,
            seen_family,
            primary_id
        )

        (
            confidence,
            paired
        ) = bootstrap_analysis(
            predictions,
            y,
            test["brand_model"],
            primary_id
        )

        primary = metrics.loc[
            metrics["Model_ID"]
            == primary_id
        ].iloc[0]

        primary_ci = confidence.loc[
            confidence["Model_ID"]
            == primary_id
        ].iloc[0]

        dummy_mae = metrics.loc[
            metrics["Model_ID"]
            == "Dummy_Median_Training",
            "MAE_INR"
        ].iloc[0]

        historical = manifest[
            "Historical_Research_Evidence"
        ]

        comparison = pd.DataFrame([
            {
                "Evaluation": (
                    "Full_Training_In_Sample"
                ),

                "Records": 5540,

                "MAE_INR": float(
                    training_summary[
                        "Final In-Sample Training MAE INR"
                    ]
                ),

                "R2": float(
                    training_summary[
                        "Final In-Sample Training R2"
                    ]
                )
            },

            {
                "Evaluation": (
                    "Historical_Random_CV"
                ),

                "Records": 5540,

                "MAE_INR": historical[
                    "Random_CV_MAE_INR"
                ],

                "R2": historical[
                    "Random_OOF_R2"
                ]
            },

            {
                "Evaluation": (
                    "Historical_Grouped_CV"
                ),

                "Records": 5540,

                "MAE_INR": historical[
                    "Grouped_CV_MAE_INR"
                ],

                "R2": historical[
                    "Grouped_OOF_R2"
                ]
            },

            {
                "Evaluation": (
                    "Independent_Reserved_Test"
                ),

                "Records": 1386,

                "MAE_INR": primary["MAE_INR"],

                "R2": primary["R2"]
            }
        ])

        check(
            "Primary model remains predeclared model",
            primary_id
            == "Ridge_GB_GBRawF2_CBNative_Equal"
        )

        check(
            "No final model artifacts changed",
            directory_fingerprints(MODEL_DIR)
            == artifacts_before
        )

        check(
            "Final training reports unchanged",
            directory_fingerprints(
                TRAINING_REPORT_DIR
            ) == training_reports_before
        )

        check(
            "Reserved test dataset unchanged",
            sha256_file(TEST_PATH) == test_hash
        )

        check(
            "Historical sources unchanged",
            verify_historical_sources(manifest)
            == source_count
        )

        figure_count = generate_figures(
            metrics,
            primary_id,
            y,
            predictions[primary_id],
            segments
        )

        metrics.to_csv(
            REPORT_DIR
            / "final_test_model_comparison.csv",
            index=False
        )

        test_predictions.to_csv(
            REPORT_DIR
            / "final_test_predictions.csv",
            index=False
        )

        test_predictions.loc[
            test_predictions["Model_ID"]
            == primary_id
        ].to_csv(
            REPORT_DIR
            / "primary_model_test_predictions.csv",
            index=False
        )

        segments.to_csv(
            REPORT_DIR
            / "final_test_price_segments.csv",
            index=False
        )

        generalization.to_csv(
            REPORT_DIR
            / "final_test_generalization.csv",
            index=False
        )

        family_metrics.to_csv(
            REPORT_DIR
            / "final_test_family_metrics.csv",
            index=False
        )

        confidence.to_csv(
            REPORT_DIR
            / "final_test_bootstrap_intervals.csv",
            index=False
        )

        paired.to_csv(
            REPORT_DIR
            / "final_test_paired_comparison.csv",
            index=False
        )

        comparison.to_csv(
            REPORT_DIR
            / "research_performance_comparison.csv",
            index=False
        )

        corrections.to_csv(
            REPORT_DIR
            / "final_test_prediction_corrections.csv",
            index=False
        )

        split_audit.to_csv(
            REPORT_DIR
            / "reserved_test_split_audit.csv",
            index=False
        )

        pd.DataFrame([
            {
                "Source": str(
                    TEST_PATH.relative_to(ROOT)
                ),

                "SHA256": test_hash
            }
        ]).to_csv(
            REPORT_DIR
            / "reserved_test_source_manifest.csv",
            index=False
        )

        validation = pd.DataFrame(
            VALIDATION_RECORDS
        )

        validation.to_csv(
            REPORT_DIR
            / "final_test_validation.csv",
            index=False
        )

        require(
            validation["Passed"].all(),
            "Final evaluation validation failed"
        )

        improvement = (
            (
                dummy_mae
                - primary["MAE_INR"]
            )
            / dummy_mae * 100
        )

        exact_overlap_count = int(
            split_audit[
                "Identical_Processed_Training_Row"
            ].sum()
        )

        summary = pd.DataFrame(
            [
                ("Experiment", "E09"),

                ("Final Selected Model", primary_id),

                ("Training Records", 5540),

                ("Reserved Test Records", 1386),

                ("Evaluated Candidates", 8),

                (
                    "Total Test Predictions",
                    len(test_predictions)
                ),

                (
                    "Final Test MAE INR",
                    primary["MAE_INR"]
                ),

                (
                    "Final Test RMSE INR",
                    primary["RMSE_INR"]
                ),

                (
                    "Final Test R2",
                    primary["R2"]
                ),

                (
                    "Final Test MAPE Percentage",
                    primary["MAPE_Percentage"]
                ),

                (
                    "Final Test Premium MAE INR",
                    primary["Premium_MAE_INR"]
                ),

                (
                    "Final Test Mean Error INR",
                    primary["Mean_Error_INR"]
                ),

                (
                    "Final Test Within 20 Percent",
                    primary["Within_20_Percent"]
                ),

                (
                    "Final Test Severe Error Percentage",
                    primary["Severe_Error_Percentage"]
                ),

                (
                    "Final Test Negative Predictions",
                    primary["Negative_Predictions"]
                ),

                (
                    "Final Test MAE CI95 Lower INR",
                    primary_ci["MAE_CI95_Lower_INR"]
                ),

                (
                    "Final Test MAE CI95 Upper INR",
                    primary_ci["MAE_CI95_Upper_INR"]
                ),

                (
                    "MAE Reduction vs Dummy Percentage",
                    improvement
                ),

                (
                    "Primary Model Test MAE Rank",
                    primary["Test_MAE_Rank"]
                ),

                (
                    "Best Observed Test MAE Candidate",
                    metrics.iloc[0]["Model_ID"]
                ),

                (
                    "Previously Unseen Family Records",
                    int((~seen_family).sum())
                ),

                (
                    "Previously Unseen Brand Records",
                    int((~seen_brand).sum())
                ),

                (
                    "Identical Processed Row Overlaps",
                    exact_overlap_count
                ),

                (
                    "Macro Family MAE INR",
                    family_metrics["MAE_INR"].mean()
                ),

                (
                    "Non-Positive Component Corrections",
                    len(corrections)
                ),

                (
                    "Bootstrap Repetitions",
                    BOOTSTRAP_REPETITIONS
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

                ("Hyperparameter Search Performed", False),

                ("Final Model Changed", False),

                ("Model Artifacts Modified", False),

                ("Dataset Modified", False),

                ("Previous Reports Modified", False),

                ("Reserved Test Dataset Accessed", True),

                ("Independent Evaluation Completed", True),

                (
                    "Total Runtime Seconds",
                    time.perf_counter() - started
                )
            ],

            columns=["Metric", "Value"]
        )

        summary.to_csv(
            REPORT_DIR
            / "final_test_evaluation_summary.csv",
            index=False
        )

        report = f"""
# Independent Reserved Test Evaluation

Experiment: E09

## Final selected model

{primary_id}

The model was selected before reserved test access.

## Independent test performance

- Test records: {len(y)}
- MAE: INR {primary["MAE_INR"]:,.2f}
- RMSE: INR {primary["RMSE_INR"]:,.2f}
- R2: {primary["R2"]:.6f}
- MAPE: {primary["MAPE_Percentage"]:.2f}%
- Premium MAE: INR {primary["Premium_MAE_INR"]:,.2f}

## Baseline improvement

MAE reduction against the predeclared training-median
benchmark: {improvement:.2f}%.

## Uncertainty

Family-cluster bootstrap MAE interval:

INR {primary_ci["MAE_CI95_Lower_INR"]:,.2f}
to INR {primary_ci["MAE_CI95_Upper_INR"]:,.2f}.

This interval measures sampling variability of
the aggregate test MAE. It is not an individual
vehicle prediction interval.

## Generalization

Previously unseen model-family records:
{int((~seen_family).sum())}

Exact processed-row matches with training:
{exact_overlap_count}

The overlap audit does not by itself establish
complete independence of the original data preparation.

## Research integrity

- Additional model fits: 0
- Hyperparameter optimization: None
- Ensemble changes: None
- Model selection based on test results: None
- Original model artifacts: Unchanged

The comparison candidates are reported for research
purposes and are not used to replace the primary model.

Bootstrap intervals are descriptive and conditional
on the frozen model and observed vehicle families.

Historical training, random CV, grouped CV and test
performance are different evaluation protocols.
"""

        (
            REPORT_DIR
            / "FINAL_TEST_EVALUATION_REPORT.md"
        ).write_text(
            report.strip() + "\n",
            encoding="utf-8"
        )

        write_json(
            status_path,
            {
                "Experiment": "E09",

                "Status": "Completed",

                "Primary_Model_ID": primary_id,

                "Reserved_Test_SHA256": test_hash,

                "Additional_Model_Fits": 0,

                "Final_Model_Changed": False,

                "Reserved_Test_Dataset_Accessed": True,

                "Independent_Evaluation_Completed": True
            }
        )

    except Exception as error:

        write_json(
            status_path,
            {
                "Experiment": "E09",

                "Status": "Failed",

                "Error": str(error),

                "Reserved_Test_Access_Started": True,

                "Independent_Evaluation_Completed": False
            }
        )

        print(
            "\nEvaluation stopped. "
            "Existing results have been preserved."
        )

        print(
            "Do not delete the evaluation directory "
            "or change the frozen model."
        )

        raise

    print("\n" + "=" * 80)

    print("INDEPENDENT TEST EVALUATION SUMMARY")

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print("\nTEST MODEL COMPARISON")

    print(
        metrics[
            [
                "Test_MAE_Rank",
                "Model_ID",
                "MAE_INR",
                "RMSE_INR",
                "R2"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 9 COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)

    print(
        "\nFinal selected model remains unchanged."
    )

    print(
        "Additional model fits: 0"
    )

    print(
        "Independent evaluation completed."
    )

    print(
        "\nReports saved to:",
        REPORT_DIR
    )


if __name__ == "__main__":

    main()
