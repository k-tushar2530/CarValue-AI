
"""
Used Car Price Prediction
Final Ensemble Prediction Pipeline

Provides model loading, integrity verification,
feature selection and ensemble inference.
"""

import hashlib
import json
from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor


ALIASES = ("Ridge", "GB", "GBRawF2", "CBNative")

PACKAGE_NAMES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "catboost"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def write_json(path, content):

    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    temporary.replace(path)


def software_versions():

    return {
        package: version(package)
        for package in PACKAGE_NAMES
    }


def verify_manifest(manifest):

    require(
        manifest["Selection_Status"] == "Frozen",
        "Model manifest is not frozen"
    )

    require(
        manifest["Primary_Model_ID"]
        == "Ridge_GB_GBRawF2_CBNative_Equal",
        "Unexpected primary model"
    )

    require(
        manifest["Training_Records"] == 5540,
        "Unexpected training record count"
    )

    require(
        tuple(manifest["Primary_Components"])
        == ALIASES,
        "Unexpected ensemble components"
    )

    weights = np.asarray(
        manifest["Primary_Weights"],
        dtype=float
    )

    require(
        np.array_equal(
            weights,
            np.full(4, 0.25)
        ),
        "Unexpected final ensemble weights"
    )

    specifications = manifest[
        "Base_Model_Specifications"
    ]

    require(
        set(specifications) == set(ALIASES),
        "Unexpected base model specifications"
    )

    expected_configurations = {
        "Ridge": ("F6", 29, "log"),
        "GB": ("F5", 28, "log"),
        "GBRawF2": ("F2", 17, "raw"),
        "CBNative": ("F6", 29, "log")
    }

    for alias in ALIASES:

        spec = specifications[alias]

        config, count, target_mode = (
            expected_configurations[alias]
        )

        columns = spec["Input_Columns"]

        require(
            spec["Feature_Configuration"] == config,
            f"Feature configuration mismatch: {alias}"
        )

        require(
            spec["Feature_Count"] == count
            and len(columns) == count,
            f"Feature count mismatch: {alias}"
        )

        require(
            len(set(columns)) == count,
            f"Duplicate input features: {alias}"
        )

        require(
            "selling_price" not in columns,
            f"Target leakage: {alias}"
        )

        require(
            spec["Target_Mode"].lower()
            == target_mode,
            f"Target mode mismatch: {alias}"
        )

    candidates = manifest[
        "Reserved_Test_Evaluation_Candidates"
    ]

    require(
        len(candidates) == 8,
        "Expected eight evaluation candidates"
    )

    candidate_ids = [
        item["Model_ID"]
        for item in candidates
    ]

    require(
        len(set(candidate_ids)) == 8,
        "Duplicate candidate identifiers"
    )

    require(
        "Dummy_Median_Training" in candidate_ids,
        "Missing dummy benchmark"
    )

    return True


def select_features(frame, specification):

    require(
        isinstance(frame, pd.DataFrame),
        "Prediction input must be a DataFrame"
    )

    require(
        frame.columns.is_unique,
        "Duplicate input column names"
    )

    columns = specification["Input_Columns"]

    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    require(
        not missing,
        f"Missing engineered features: {missing}"
    )

    return frame.loc[:, columns].copy()


def apply_prediction_policy(alias, predictions):

    raw = np.asarray(
        predictions,
        dtype=float
    ).reshape(-1)

    require(
        np.isfinite(raw).all(),
        f"Non-finite predictions: {alias}"
    )

    corrected = raw.copy()

    non_positive = corrected <= 0

    if alias == "GBRawF2":

        corrected[non_positive] = 1.0

    else:

        require(
            not non_positive.any(),
            f"Non-positive log-model predictions: {alias}"
        )

    require(
        (corrected > 0).all(),
        f"Invalid corrected predictions: {alias}"
    )

    return corrected, non_positive


def predict_fitted_model(
    alias,
    fitted_model,
    X
):

    if alias == "CBNative":

        preprocessor, estimator = fitted_model

        processed = preprocessor.transform(X)

        require(
            isinstance(processed, pd.DataFrame),
            "Native CatBoost requires a DataFrame"
        )

        require(
            processed.index.equals(X.index),
            "Native prediction index changed"
        )

        raw_predictions = np.exp(
            estimator.predict(processed)
        )

    else:

        # The verified sklearn pipelines already
        # implement the relevant target transformation.

        raw_predictions = fitted_model.predict(X)

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=float
    ).reshape(-1)

    require(
        len(raw_predictions) == len(X),
        f"Prediction count mismatch: {alias}"
    )

    final_predictions, corrections = (
        apply_prediction_policy(
            alias,
            raw_predictions
        )
    )

    return (
        raw_predictions,
        final_predictions,
        corrections
    )


def load_final_bundle(
    bundle_directory,
    strict_versions=True
):

    bundle_directory = Path(bundle_directory)

    registry_path = (
        bundle_directory
        / "model_registry.json"
    )

    checksum_path = (
        bundle_directory
        / "model_registry.sha256"
    )

    require(
        registry_path.exists()
        and checksum_path.exists(),
        "Missing final model registry"
    )

    expected_hash = checksum_path.read_text(
        encoding="utf-8"
    ).strip()

    require(
        sha256_file(registry_path) == expected_hash,
        "Registry checksum mismatch"
    )

    registry = read_json(registry_path)

    require(
        registry["Training_Completed"] is True,
        "Final training has not completed"
    )

    manifest_path = (
        bundle_directory
        / "final_model_manifest.json"
    )

    require(
        sha256_file(manifest_path)
        == registry["Selection_Manifest_SHA256"],
        "Frozen manifest checksum mismatch"
    )

    manifest = read_json(manifest_path)

    verify_manifest(manifest)

    if strict_versions:

        require(
            software_versions()
            == registry["Software_Versions"],
            "Software version mismatch"
        )

    runtime_directory = Path(
        __file__
    ).resolve().parent

    for filename, expected in registry[
        "Runtime_Source_Fingerprints"
    ].items():

        path = runtime_directory / filename

        require(
            path.is_file()
            and sha256_file(path) == expected,
            f"Runtime source mismatch: {filename}"
        )

    # Verify every artifact before deserialization.

    for filename, expected in registry[
        "Artifact_Fingerprints"
    ].items():

        require(
            Path(filename).name == filename,
            "Invalid artifact filename"
        )

        path = bundle_directory / filename

        require(
            path.is_file(),
            f"Missing artifact: {filename}"
        )

        require(
            sha256_file(path) == expected,
            f"Artifact checksum mismatch: {filename}"
        )

    fitted_models = {}

    for alias in ALIASES:

        if alias == "CBNative":

            preprocessor = joblib.load(
                bundle_directory
                / "CBNative_preprocessor.joblib"
            )

            estimator = CatBoostRegressor()

            estimator.load_model(
                str(
                    bundle_directory
                    / "CBNative.cbm"
                )
            )

            fitted_models[alias] = (
                preprocessor,
                estimator
            )

        else:

            fitted_models[alias] = joblib.load(
                bundle_directory
                / f"{alias}.joblib"
            )

    return {
        "manifest": manifest,
        "registry": registry,
        "models": fitted_models
    }


def predict_components(bundle, engineered_frame):

    manifest = bundle["manifest"]

    results = {}

    for alias in ALIASES:

        specification = manifest[
            "Base_Model_Specifications"
        ][alias]

        X = select_features(
            engineered_frame,
            specification
        )

        raw, final, corrections = (
            predict_fitted_model(
                alias,
                bundle["models"][alias],
                X
            )
        )

        results[alias] = {
            "raw": raw,
            "predicted": final,
            "corrections": corrections
        }

    return results


def build_candidate_predictions(
    manifest,
    component_predictions
):

    candidates = manifest[
        "Reserved_Test_Evaluation_Candidates"
    ]

    row_count = len(
        component_predictions["Ridge"][
            "predicted"
        ]
    )

    predictions = {}

    for candidate in candidates:

        model_id = candidate["Model_ID"]

        components = candidate["Components"]

        weights = np.asarray(
            candidate["Weights"],
            dtype=float
        )

        if model_id == "Dummy_Median_Training":

            require(
                len(components) == 0,
                "Invalid dummy configuration"
            )

            predicted = np.full(
                row_count,
                manifest[
                    "Training_Median_Price_INR"
                ],
                dtype=float
            )

        else:

            require(
                len(components) == len(weights)
                and len(components) > 0,
                f"Invalid weights: {model_id}"
            )

            require(
                np.isfinite(weights).all()
                and (weights >= 0).all()
                and np.isclose(weights.sum(), 1.0),
                f"Invalid ensemble: {model_id}"
            )

            matrix = np.column_stack([
                component_predictions[alias][
                    "predicted"
                ]
                for alias in components
            ])

            predicted = matrix @ weights

        require(
            np.isfinite(predicted).all()
            and (predicted > 0).all(),
            f"Invalid candidate predictions: {model_id}"
        )

        predictions[model_id] = predicted

    return predictions


def predict_final(bundle, engineered_frame):

    components = predict_components(
        bundle,
        engineered_frame
    )

    candidates = build_candidate_predictions(
        bundle["manifest"],
        components
    )

    primary = bundle["manifest"][
        "Primary_Model_ID"
    ]

    return pd.Series(
        candidates[primary],
        index=engineered_frame.index,
        name="Predicted_Price_INR"
    )
