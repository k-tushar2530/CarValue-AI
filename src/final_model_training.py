
"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 8B: FINAL MODEL TRAINING

Experiment: E08-B

Four frozen models are fitted on all 5540
training records.

The reserved test dataset is not accessed.
"""

import argparse
import shutil
import tempfile
import time
import warnings

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import grouped_generalization_robustness as gr
import weighted_ensemble_optimization as we
import stacking_ensemble_optimization as sc

from preprocessing_pipeline import get_feature_columns

from final_prediction_pipeline import (
    ALIASES,
    require,
    sha256_file,
    read_json,
    write_json,
    software_versions,
    verify_manifest,
    select_features,
    predict_fitted_model,
    load_final_bundle,
    predict_components,
    build_candidate_predictions,
    predict_final
)


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

SRC_DIR = ROOT / "src"

SELECTION_DIR = (
    ROOT
    / "reports"
    / "final_model_selection"
)

MANIFEST_PATH = (
    SELECTION_DIR
    / "final_model_manifest.json"
)

MANIFEST_CHECKSUM_PATH = (
    SELECTION_DIR
    / "final_model_manifest.sha256"
)

TRAINING_PATH = (
    ROOT
    / "data"
    / "processed"
    / "train_physics_validated_features.csv"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "final_ensemble"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "final_model_training"
)

EXPECTED_RECORDS = 5540

EXPECTED_MANIFEST_SHA256 = (
    "81bf59606ad56530232f0119e251617a266"
    "7b711e079a0ca4f7069ae642673b0"
)

VALIDATION_RECORDS = []


# ============================================================
# VALIDATION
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


def verify_historical_sources(manifest):

    fingerprints = manifest[
        "Source_Fingerprints"
    ]

    require(
        len(fingerprints) > 0,
        "Source fingerprints are missing"
    )

    for relative_path, expected_hash in (
        fingerprints.items()
    ):

        path = (
            ROOT / relative_path
        ).resolve()

        require(
            path.is_relative_to(ROOT),
            f"Source outside project: {path}"
        )

        require(
            path.is_file(),
            f"Missing source: {path}"
        )

        require(
            sha256_file(path) == expected_hash,
            f"Changed historical source: {path}"
        )

    return len(fingerprints)


def load_frozen_selection():

    check(
        "Frozen selection manifest exists",
        MANIFEST_PATH.is_file()
    )

    check(
        "Manifest checksum exists",
        MANIFEST_CHECKSUM_PATH.is_file()
    )

    stored_hash = (
        MANIFEST_CHECKSUM_PATH.read_text(
            encoding="utf-8"
        ).strip()
    )

    actual_hash = sha256_file(
        MANIFEST_PATH
    )

    check(
        "Manifest checksum matches",
        stored_hash == actual_hash
    )

    check(
        "Manifest matches approved Phase 8A",
        actual_hash == EXPECTED_MANIFEST_SHA256
    )

    manifest = read_json(
        MANIFEST_PATH
    )

    check(
        "Frozen manifest structure valid",
        verify_manifest(manifest)
    )

    source_count = (
        verify_historical_sources(
            manifest
        )
    )

    check(
        "Historical source fingerprints verified",
        source_count > 0
    )

    check(
        "Manifest indicates test data untouched",
        manifest[
            "Reserved_Test_Dataset_Accessed"
        ] is False
    )

    return manifest, actual_hash, source_count


def load_training_data(manifest):

    expected_training_path = (
        ROOT / manifest["Training_Source"]
    ).resolve()

    check(
        "Training source matches frozen path",
        expected_training_path
        == TRAINING_PATH.resolve()
    )

    original_hash = sha256_file(
        TRAINING_PATH
    )

    check(
        "Training data fingerprint verified",
        original_hash
        == manifest["Training_Source_SHA256"]
    )

    (
        data,
        feature_sets,
        y,
        random_folds,
        groups,
        brands
    ) = gr.load_training_features()

    data = data.reset_index(drop=True)

    y = np.asarray(
        y,
        dtype=float
    ).reshape(-1)

    check(
        "Expected training records",
        len(data) == EXPECTED_RECORDS
        and len(y) == EXPECTED_RECORDS
    )

    check(
        "Expected dataset columns",
        data.shape[1] == 45
    )

    check(
        "Finite training targets",
        np.isfinite(y).all()
    )

    check(
        "Positive training targets",
        (y > 0).all()
    )

    check(
        "Training target alignment",
        np.array_equal(
            data["selling_price"].to_numpy(
                dtype=float
            ),
            y
        )
    )

    check(
        "Training median reproduced",
        np.median(y)
        == manifest[
            "Training_Median_Price_INR"
        ]
    )

    engineered_frame = data.drop(
        columns=["selling_price"]
    )

    specifications = manifest[
        "Base_Model_Specifications"
    ]

    training_features = {}

    for alias in ALIASES:

        specification = specifications[alias]

        configuration = specification[
            "Feature_Configuration"
        ]

        columns = specification[
            "Input_Columns"
        ]

        check(
            f"{alias}: frozen feature order verified",
            list(
                get_feature_columns(configuration)
            ) == columns
        )

        X = select_features(
            engineered_frame,
            specification
        )

        reference = feature_sets[
            configuration
        ].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            X.reset_index(drop=True),
            reference
        )

        check(
            f"{alias}: historical feature matrix reproduced",
            True
        )

        check(
            f"{alias}: expected feature count",
            X.shape == (
                EXPECTED_RECORDS,
                specification["Feature_Count"]
            )
        )

        check(
            f"{alias}: target excluded",
            "selling_price" not in X.columns
        )

        training_features[alias] = X

    return (
        data,
        engineered_frame,
        y,
        training_features,
        original_hash
    )


# ============================================================
# MODEL CONSTRUCTION AND FITTING
# ============================================================

def construct_final_models(manifest):

    models = {}

    for alias in ALIASES:

        specification = manifest[
            "Base_Model_Specifications"
        ][alias]

        parameters = specification[
            "Frozen_Parameters"
        ]

        model = we.construct_model(
            alias,
            parameters
        )

        check(
            f"{alias}: frozen constructor successful",
            model is not None
        )

        models[alias] = model

    return models


def fit_final_model(
    alias,
    model,
    X,
    y
):

    started = time.perf_counter()

    with warnings.catch_warnings(
        record=True
    ) as captured:

        warnings.simplefilter("always")

        if alias == "CBNative":

            preprocessor, estimator = model

            preprocessor.fit(X)

            transformed = (
                preprocessor.transform(X)
            )

            require(
                isinstance(
                    transformed,
                    pd.DataFrame
                ),
                "Invalid native preprocessing output"
            )

            require(
                transformed.index.equals(X.index),
                "Native training index changed"
            )

            categorical_columns = list(
                preprocessor.categorical_columns
            )

            require(
                len(categorical_columns) == 7,
                "Expected seven native categorical features"
            )

            estimator.fit(
                transformed,
                np.log(y),
                cat_features=categorical_columns,
                use_best_model=False
            )

            fitted_model = (
                preprocessor,
                estimator
            )

        else:

            # Existing verified constructor handles
            # raw or logarithmic target mode.

            model.fit(X, y)

            fitted_model = model

    elapsed = (
        time.perf_counter() - started
    )

    warning_records = [
        {
            "Alias": alias,
            "Category": item.category.__name__,
            "Message": str(item.message)
        }
        for item in captured
    ]

    return (
        fitted_model,
        elapsed,
        warning_records
    )


# ============================================================
# SERIALIZATION
# ============================================================

def save_fitted_model(
    alias,
    model,
    output_directory
):

    filenames = []

    if alias == "CBNative":

        preprocessor, estimator = model

        preprocessor_path = (
            output_directory
            / "CBNative_preprocessor.joblib"
        )

        model_path = (
            output_directory
            / "CBNative.cbm"
        )

        joblib.dump(
            preprocessor,
            preprocessor_path,
            compress=3
        )

        estimator.save_model(
            str(model_path)
        )

        filenames.extend([
            preprocessor_path.name,
            model_path.name
        ])

    else:

        model_path = (
            output_directory
            / f"{alias}.joblib"
        )

        joblib.dump(
            model,
            model_path,
            compress=3
        )

        filenames.append(
            model_path.name
        )

    for filename in filenames:

        path = output_directory / filename

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Model serialization failed: {filename}"
        )

    return filenames


def create_model_registry(
    manifest,
    manifest_hash,
    training_hash,
    staging_directory,
    artifact_names
):

    runtime_files = [
        "final_prediction_pipeline.py",
        "preprocessing_pipeline.py",
        "catboost_native_training.py"
    ]

    runtime_fingerprints = {}

    for filename in runtime_files:

        path = SRC_DIR / filename

        require(
            path.is_file(),
            f"Missing runtime dependency: {filename}"
        )

        runtime_fingerprints[filename] = (
            sha256_file(path)
        )

    artifact_fingerprints = {
        filename: sha256_file(
            staging_directory / filename
        )
        for filename in artifact_names
    }

    registry = {
        "Registry_Version": "1.0",

        "Experiment": "E08-B",

        "Training_Completed": True,

        "Primary_Model_ID": manifest[
            "Primary_Model_ID"
        ],

        "Training_Records": EXPECTED_RECORDS,

        "Training_Source_SHA256": training_hash,

        "Selection_Manifest_SHA256": (
            manifest_hash
        ),

        "Final_Base_Model_Fits": 4,

        "Primary_Components": list(ALIASES),

        "Primary_Weights": [
            0.25,
            0.25,
            0.25,
            0.25
        ],

        "Prediction_Currency": "INR",

        "Software_Versions": software_versions(),

        "Runtime_Source_Fingerprints": (
            runtime_fingerprints
        ),

        "Training_Script_SHA256": sha256_file(
            Path(__file__)
        ),

        "Artifact_Fingerprints": (
            artifact_fingerprints
        ),

        "Hyperparameter_Search_Performed": False,

        "Reserved_Test_Dataset_Accessed": False
    }

    registry_path = (
        staging_directory
        / "model_registry.json"
    )

    write_json(
        registry_path,
        registry
    )

    registry_hash = sha256_file(
        registry_path
    )

    (
        staging_directory
        / "model_registry.sha256"
    ).write_text(
        registry_hash + "\n",
        encoding="utf-8"
    )

    return registry


# ============================================================
# TRAINING DIAGNOSTICS
# ============================================================

def calculate_training_diagnostics(
    manifest,
    component_predictions,
    y
):

    candidates = build_candidate_predictions(
        manifest,
        component_predictions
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
        candidates.items()
    ):

        scores = sc.metrics(
            y,
            predicted
        )

        metric_rows.append({
            "Model_ID": model_id,
            "Role": roles[model_id],
            "Evaluation_Scope": (
                "In_Sample_Training_Diagnostic"
            ),
            **scores
        })

        prediction_frames.append(
            pd.DataFrame({
                "Model_ID": model_id,

                "Training_Row_Index": np.arange(
                    len(y)
                ),

                "Actual_Price_INR": y,

                "Predicted_Price_INR": predicted,

                "Residual_INR": y - predicted,

                "Error_INR": predicted - y,

                "Absolute_Error_INR": np.abs(
                    predicted - y
                ),

                "Percentage_Error": (
                    np.abs(predicted - y)
                    / y * 100
                )
            })
        )

    return (
        pd.DataFrame(metric_rows),

        pd.concat(
            prediction_frames,
            ignore_index=True
        ),

        candidates
    )


# ============================================================
# REPORT GENERATION
# ============================================================

def save_reports(
    directory,
    manifest,
    manifest_hash,
    source_count,
    registry,
    fit_records,
    warning_records,
    correction_records,
    roundtrip_records,
    metrics,
    predictions,
    runtime
):

    metrics.to_csv(
        directory
        / "final_training_metrics.csv",
        index=False
    )

    predictions.to_csv(
        directory
        / "final_training_predictions.csv",
        index=False
    )

    pd.DataFrame(
        fit_records
    ).to_csv(
        directory
        / "final_model_fit_records.csv",
        index=False
    )

    pd.DataFrame(
        warning_records,
        columns=[
            "Alias",
            "Category",
            "Message"
        ]
    ).to_csv(
        directory
        / "final_training_warnings.csv",
        index=False
    )

    pd.DataFrame(
        correction_records,
        columns=[
            "Alias",
            "Training_Row_Index",
            "Original_Prediction_INR",
            "Corrected_Prediction_INR"
        ]
    ).to_csv(
        directory
        / "final_prediction_corrections.csv",
        index=False
    )

    pd.DataFrame(
        roundtrip_records
    ).to_csv(
        directory
        / "serialization_validation.csv",
        index=False
    )

    validation = pd.DataFrame(
        VALIDATION_RECORDS
    )

    validation.to_csv(
        directory
        / "final_training_validation.csv",
        index=False
    )

    artifact_rows = [
        {
            "Artifact": filename,

            "SHA256": digest
        }

        for filename, digest in registry[
            "Artifact_Fingerprints"
        ].items()
    ]

    pd.DataFrame(
        artifact_rows
    ).to_csv(
        directory
        / "final_artifact_manifest.csv",
        index=False
    )

    pd.DataFrame([
        {
            "Source": path,
            "SHA256": digest
        }

        for path, digest in manifest[
            "Source_Fingerprints"
        ].items()
    ]).to_csv(
        directory
        / "final_training_source_manifest.csv",
        index=False
    )

    primary_id = manifest[
        "Primary_Model_ID"
    ]

    primary = metrics.loc[
        metrics["Model_ID"] == primary_id
    ].iloc[0]

    summary_values = [
        ("Experiment", "E08-B"),

        ("Final Model", primary_id),

        ("Training Records", EXPECTED_RECORDS),

        ("Frozen Base Models", 4),

        (
            "Completed Final Model Fits",
            len(fit_records)
        ),

        ("Ensemble Weight Per Model", 0.25),

        (
            "Training Diagnostic Candidates",
            len(metrics)
        ),

        (
            "Training Diagnostic Predictions",
            len(predictions)
        ),

        (
            "Final In-Sample Training MAE INR",
            primary["MAE_INR"]
        ),

        (
            "Final In-Sample Training RMSE INR",
            primary["RMSE_INR"]
        ),

        (
            "Final In-Sample Training R2",
            primary["R2"]
        ),

        (
            "Final In-Sample Training MAPE Percentage",
            primary["MAPE_Percentage"]
        ),

        (
            "Final In-Sample Premium MAE INR",
            primary["Premium_MAE_INR"]
        ),

        (
            "Final In-Sample Negative Predictions",
            primary["Negative_Predictions"]
        ),

        (
            "Non-Positive Component Corrections",
            len(correction_records)
        ),

        (
            "Serialization Tests Passed",
            sum(
                row["Passed"]
                for row in roundtrip_records
            )
        ),

        (
            "Historical Source Fingerprints Verified",
            source_count
        ),

        (
            "Frozen Manifest SHA256",
            manifest_hash
        ),

        (
            "Training Warning Records",
            len(warning_records)
        ),

        (
            "Validation Tests Passed",
            int(validation["Passed"].sum())
        ),

        ("Hyperparameter Search Performed", False),

        ("Ensemble Weight Optimization", False),

        ("Dataset Modified", False),

        ("Previous Reports Modified", False),

        ("Reserved Test Dataset Accessed", False),

        ("Final Parameters Frozen", True),

        ("Final Model Trained", True),

        ("Production Model Saved", True),

        ("Independent Evaluation Completed", False),

        ("Total Runtime Seconds", runtime)
    ]

    summary = pd.DataFrame(
        summary_values,
        columns=["Metric", "Value"]
    )

    summary.to_csv(
        directory
        / "final_training_summary.csv",
        index=False
    )

    report = f"""
# Final Model Training Report

## Experiment

E08-B: Final model training and serialization

## Selected model

{primary_id}

## Training protocol

- Training records: {EXPECTED_RECORDS}
- Final base models: 4
- Model fits: {len(fit_records)}
- Ensemble weights: 25% per model
- Hyperparameter optimization: Not performed
- Reserved test dataset: Not accessed

## Training diagnostics

- MAE: INR {primary["MAE_INR"]:,.2f}
- RMSE: INR {primary["RMSE_INR"]:,.2f}
- R2: {primary["R2"]:.6f}
- MAPE: {primary["MAPE_Percentage"]:.2f}%

These are in-sample training metrics and must
not be interpreted as independent test performance.

## Serialization

All four models and their fitted preprocessing
components have been serialized and checked.

The original Phase 8A selection manifest is preserved.

## Independent evaluation

The reserved test dataset will be evaluated
in the next research phase without modifying
the selected model or its parameters.
"""

    (
        directory
        / "FINAL_TRAINING_REPORT.md"
    ).write_text(
        report.strip() + "\n",
        encoding="utf-8"
    )

    return summary


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify configuration without training"
    )

    args = parser.parse_args()

    started = time.perf_counter()

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 8B: FINAL MODEL TRAINING"
    )

    print("=" * 80)

    VALIDATION_RECORDS.clear()

    (
        manifest,
        manifest_hash,
        source_count
    ) = load_frozen_selection()

    (
        data,
        engineered_frame,
        y,
        training_features,
        training_hash
    ) = load_training_data(manifest)

    models = construct_final_models(
        manifest
    )

    print("\nPREFLIGHT CHECKS PASSED")

    print(
        f"Training records: {len(y)}"
    )

    print(
        f"Verified historical sources: {source_count}"
    )

    print("Frozen final models: 4")

    print("Expected final model fits: 4")

    print("Reserved test dataset accessed: False")

    if args.preflight:

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print(
            "No model training performed."
        )

        return

    require(
        not MODEL_DIR.exists(),
        f"Final model directory already exists: {MODEL_DIR}"
    )

    require(
        not REPORT_DIR.exists(),
        f"Final training report directory already exists: {REPORT_DIR}"
    )

    MODEL_DIR.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    staging = Path(
        tempfile.mkdtemp(
            prefix="final_ensemble_staging_",
            dir=MODEL_DIR.parent
        )
    )

    report_staging = Path(
        tempfile.mkdtemp(
            prefix="final_training_staging_",
            dir=REPORT_DIR.parent
        )
    )

    fit_records = []

    warning_records = []

    correction_records = []

    roundtrip_records = []

    artifact_names = []

    original_components = {}

    try:

        # ====================================================
        # TRAIN THE FOUR FINAL BASE MODELS
        # ====================================================

        for number, alias in enumerate(
            ALIASES,
            start=1
        ):

            print("\n" + "=" * 80)

            print(
                f"TRAINING FINAL MODEL "
                f"{number}/4: {alias}"
            )

            print("=" * 80)

            specification = manifest[
                "Base_Model_Specifications"
            ][alias]

            X = training_features[alias]

            print(
                "Model:",
                specification["Model_ID"]
            )

            print(
                "Training shape:",
                X.shape
            )

            print(
                "Target mode:",
                specification["Target_Mode"]
            )

            print(
                "Frozen parameters:",
                specification["Frozen_Parameters"]
            )

            (
                fitted_model,
                elapsed,
                captured
            ) = fit_final_model(
                alias,
                models[alias],
                X,
                y
            )

            warning_records.extend(
                captured
            )

            (
                raw,
                predicted,
                corrections
            ) = predict_fitted_model(
                alias,
                fitted_model,
                X
            )

            original_components[alias] = {
                "raw": raw,

                "predicted": predicted,

                "corrections": corrections
            }

            for position in np.flatnonzero(
                corrections
            ):

                correction_records.append({
                    "Alias": alias,

                    "Training_Row_Index": int(
                        position
                    ),

                    "Original_Prediction_INR": (
                        float(raw[position])
                    ),

                    "Corrected_Prediction_INR": (
                        float(predicted[position])
                    )
                })

            filenames = save_fitted_model(
                alias,
                fitted_model,
                staging
            )

            artifact_names.extend(
                filenames
            )

            scores = sc.metrics(
                y,
                predicted
            )

            fit_records.append({
                "Alias": alias,

                "Model_ID": specification[
                    "Model_ID"
                ],

                "Training_Records": len(X),

                "Feature_Count": X.shape[1],

                "Target_Mode": specification[
                    "Target_Mode"
                ],

                "Fit_Time_Seconds": elapsed,

                "Non_Positive_Corrections": int(
                    corrections.sum()
                ),

                "Artifacts": "|".join(
                    filenames
                ),

                **scores
            })

            check(
                f"{alias}: full training prediction coverage",
                len(predicted) == EXPECTED_RECORDS
            )

            check(
                f"{alias}: finite training predictions",
                np.isfinite(predicted).all()
            )

            check(
                f"{alias}: positive training predictions",
                (predicted > 0).all()
            )

            check(
                f"{alias}: fitted artifact saved",
                all(
                    (staging / name).is_file()
                    for name in filenames
                )
            )

            print(
                f"In-sample MAE: "
                f"INR {scores['MAE_INR']:,.2f}"
            )

            print(
                f"Training runtime: "
                f"{elapsed:.2f} seconds"
            )

        check(
            "Exactly four final model fits",
            len(fit_records) == 4
        )

        check(
            "Five serialized component artifacts",
            len(artifact_names) == 5
        )

        # ====================================================
        # PRESERVE FROZEN SELECTION
        # ====================================================

        shutil.copy2(
            MANIFEST_PATH,
            staging / "final_model_manifest.json"
        )

        check(
            "Frozen manifest copied without modification",
            sha256_file(
                staging
                / "final_model_manifest.json"
            ) == manifest_hash
        )

        registry = create_model_registry(
            manifest,
            manifest_hash,
            training_hash,
            staging,
            artifact_names
        )

        # ====================================================
        # RELOAD SAVED MODELS
        # ====================================================

        print("\n" + "=" * 80)

        print("SERIALIZATION ROUND-TRIP VALIDATION")

        print("=" * 80)

        bundle = load_final_bundle(
            staging
        )

        reloaded_components = (
            predict_components(
                bundle,
                engineered_frame
            )
        )

        for alias in ALIASES:

            previous = original_components[
                alias
            ]["predicted"]

            restored = reloaded_components[
                alias
            ]["predicted"]

            difference = np.abs(
                previous - restored
            )

            passed = np.allclose(
                previous,
                restored,
                rtol=1e-10,
                atol=0.01
            )

            roundtrip_records.append({
                "Alias": alias,

                "Records_Compared": len(y),

                "Maximum_Absolute_Difference_INR": (
                    float(difference.max())
                ),

                "Mean_Absolute_Difference_INR": (
                    float(difference.mean())
                ),

                "Passed": bool(passed)
            })

            check(
                f"{alias}: serialized predictions reproduced",
                passed
            )

            check(
                f"{alias}: raw predictions reproduced",
                np.allclose(
                    original_components[alias]["raw"],
                    reloaded_components[alias]["raw"],
                    rtol=1e-10,
                    atol=0.01
                )
            )

            check(
                f"{alias}: correction mask reproduced",
                np.array_equal(
                    original_components[alias][
                        "corrections"
                    ],

                    reloaded_components[alias][
                        "corrections"
                    ]
                )
            )

        # ====================================================
        # CANDIDATE TRAINING DIAGNOSTICS
        # ====================================================

        (
            metrics,
            predictions,
            candidate_predictions
        ) = calculate_training_diagnostics(
            manifest,
            reloaded_components,
            y
        )

        original_candidates = (
            build_candidate_predictions(
                manifest,
                original_components
            )
        )

        for model_id, restored in (
            candidate_predictions.items()
        ):

            check(
                f"{model_id}: candidate predictions reproduced",
                np.allclose(
                    restored,
                    original_candidates[model_id],
                    rtol=1e-10,
                    atol=0.01
                )
            )

        check(
            "Eight predeclared candidates reproduced",
            len(metrics) == 8
        )

        check(
            "Complete training diagnostic predictions",
            len(predictions) == 5540 * 8
        )

        check(
            "Unique candidate-row combinations",
            not predictions.duplicated(
                subset=[
                    "Model_ID",
                    "Training_Row_Index"
                ]
            ).any()
        )

        check(
            "No invalid candidate predictions",
            np.isfinite(
                predictions[
                    "Predicted_Price_INR"
                ]
            ).all()
            and (
                predictions[
                    "Predicted_Price_INR"
                ] > 0
            ).all()
        )

        check(
            "Residual reconstruction",
            np.allclose(
                predictions["Residual_INR"],

                predictions["Actual_Price_INR"]
                - predictions["Predicted_Price_INR"],

                rtol=0,
                atol=0.000001
            )
        )

        primary_id = manifest[
            "Primary_Model_ID"
        ]

        manual_primary = np.mean(
            np.column_stack([
                reloaded_components[alias][
                    "predicted"
                ]
                for alias in ALIASES
            ]),
            axis=1
        )

        check(
            "Final ensemble weights reproduced",
            np.allclose(
                candidate_predictions[primary_id],
                manual_primary,
                rtol=1e-10,
                atol=0.01
            )
        )

        primary_prediction = predict_final(
            bundle,
            engineered_frame
        )

        check(
            "Reusable prediction interface verified",
            np.allclose(
                primary_prediction.to_numpy(),
                manual_primary,
                rtol=1e-10,
                atol=0.01
            )
        )

        # ====================================================
        # SOURCE INTEGRITY
        # ====================================================

        check(
            "Training dataset unchanged",
            sha256_file(TRAINING_PATH)
            == training_hash
        )

        check(
            "Original frozen manifest unchanged",
            sha256_file(MANIFEST_PATH)
            == manifest_hash
        )

        check(
            "Previous research sources unchanged",
            verify_historical_sources(manifest)
            == source_count
        )

        check(
            "All validation checks passed",
            all(
                row["Passed"]
                for row in VALIDATION_RECORDS
            )
        )

        runtime = (
            time.perf_counter() - started
        )

        summary = save_reports(
            report_staging,
            manifest,
            manifest_hash,
            source_count,
            registry,
            fit_records,
            warning_records,
            correction_records,
            roundtrip_records,
            metrics,
            predictions,
            runtime
        )

        # Publish only after all validation succeeds.

        require(
            not MODEL_DIR.exists()
            and not REPORT_DIR.exists(),
            "Final output directory conflict"
        )

        staging.rename(MODEL_DIR)

        report_staging.rename(REPORT_DIR)

    except Exception:

        print(
            "\nEXPERIMENT STOPPED"
        )

        print(
            "Intermediate artifacts have been preserved."
        )

        print(
            "Model staging directory:",
            staging
        )

        print(
            "Report staging directory:",
            report_staging
        )

        raise

    print("\n" + "=" * 80)

    print("FINAL TRAINING SUMMARY")

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print("\nIN-SAMPLE TRAINING DIAGNOSTICS")

    print(
        metrics[
            [
                "Model_ID",
                "MAE_INR",
                "RMSE_INR",
                "R2"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 8B COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)

    print("\nFinal models saved to:")

    print(MODEL_DIR)

    print("\nReports saved to:")

    print(REPORT_DIR)

    print(
        "\nReserved test dataset remains untouched."
    )

    print(
        "Independent evaluation has not been performed."
    )


if __name__ == "__main__":

    main()
