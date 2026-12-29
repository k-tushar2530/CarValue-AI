
"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 7.1G
Gradient Boosting F2 Raw Target Optimization

Experiment: E05-Gradient-Boosting-Raw-F2
"""

from pathlib import Path
from itertools import combinations
import hashlib
import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import gradient_boosting_raw_f5_optimization as engine

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy
)

from baseline_training import (
    get_verified_cv_splits
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OPTIMIZATION_DIR = (
    PROJECT_ROOT / "reports" / "optimization"
)

ENSEMBLE_DIR = (
    PROJECT_ROOT / "reports" / "ensemble_research"
)

F5_DIR = (
    OPTIMIZATION_DIR / "gradient_boosting_raw_f5"
)

REPORT_DIR = (
    OPTIMIZATION_DIR / "gradient_boosting_raw_f2"
)

FIGURE_DIR = REPORT_DIR / "figures"

EXPERIMENT_ID = "E05-Gradient-Boosting-Raw-F2"

MODEL_ID = "Gradient_Boosting_F2_raw_tuned"

REFERENCE_MODEL = "Gradient_Boosting_F2_raw"

FEATURE_CONFIGURATION = "F2"

TARGET_MODE = "raw"

EXPECTED_RECORDS = 5540
EXPECTED_FEATURES = 17
EXPECTED_CANDIDATES = 25
OUTER_FOLDS = 5
INNER_FOLDS = 3

PREMIUM_THRESHOLD = 2_000_000

RANDOM_STATE = 42

PARAMETER_NAMES = [
    "n_estimators",
    "learning_rate",
    "max_depth",
    "min_samples_leaf",
    "subsample"
]

INTEGER_PARAMETERS = {
    "n_estimators",
    "max_depth",
    "min_samples_leaf"
}

ORIGINAL_MAE = 88055.94024039325

REFERENCE_PATHS = {
    "Ridge_F6_log_tuned":
        OPTIMIZATION_DIR / "ridge"
        / "optimized_oof_predictions.csv",

    "Random_Forest_F6_log_tuned":
        OPTIMIZATION_DIR / "random_forest"
        / "optimized_oof_predictions.csv",

    "Gradient_Boosting_F5_log_tuned":
        OPTIMIZATION_DIR / "gradient_boosting"
        / "optimized_oof_predictions.csv",

    "XGBoost_F5_log_tuned":
        OPTIMIZATION_DIR / "xgboost"
        / "optimized_oof_predictions.csv",

    "LightGBM_F6_log_tuned":
        OPTIMIZATION_DIR / "lightgbm"
        / "optimized_oof_predictions.csv",

    "Gradient_Boosting_F5_raw_tuned":
        F5_DIR / "optimized_oof_predictions.csv"
}

EXPECTED_MAES = {
    REFERENCE_MODEL: ORIGINAL_MAE,

    "Ridge_F6_log_tuned":
        77134.90478663542,

    "Random_Forest_F6_log_tuned":
        78082.22646279757,

    "Gradient_Boosting_F5_log_tuned":
        74244.79012628451,

    "XGBoost_F5_log_tuned":
        74849.44940207581,

    "LightGBM_F6_log_tuned":
        75445.501372,

    "Gradient_Boosting_F5_raw_tuned":
        76528.49544349557
}

MODEL_ALIASES = {
    "Ridge_F6_log_tuned": "Ridge",
    "Random_Forest_F6_log_tuned": "RF",
    "Gradient_Boosting_F5_log_tuned": "GB",
    "XGBoost_F5_log_tuned": "XGB",
    "LightGBM_F6_log_tuned": "LGBM",
    "Gradient_Boosting_F5_raw_tuned": "GBRaw",
    MODEL_ID: "GBRawF2"
}


# ============================================================
# 2. OUTPUT UTILITIES
# ============================================================

def save_csv(frame, filename):

    path = REPORT_DIR / filename

    frame.to_csv(path, index=False)

    print(f"Saved: {filename}")


def save_json(data, filename):

    path = REPORT_DIR / filename

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str
        )


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ============================================================
# 3. CONFIGURE REUSABLE TRAINING ENGINE
# ============================================================

def configure_engine():

    # These changes affect the imported module only.
    # The original F5 Python file is not modified.

    engine.REPORT_DIR = REPORT_DIR
    engine.FIGURE_DIR = FIGURE_DIR

    engine.EXPERIMENT_ID = EXPERIMENT_ID
    engine.MODEL_ID = MODEL_ID
    engine.REFERENCE_MODEL = REFERENCE_MODEL

    engine.FEATURE_CONFIGURATION = "F2"
    engine.TARGET_MODE = "raw"

    engine.EXPECTED_RECORDS = EXPECTED_RECORDS
    engine.EXPECTED_FEATURES = EXPECTED_FEATURES

    engine.MODEL_ALIASES = MODEL_ALIASES.copy()

    engine.REFERENCE_PATHS = REFERENCE_PATHS.copy()


# ============================================================
# 4. SOURCE INTEGRITY
# ============================================================

def capture_source_fingerprints():

    paths = [
        PROJECT_ROOT / "data" / "processed"
        / "train_physics_validated_features.csv",

        PROJECT_ROOT / "reports" / "experiments"
        / "cv_fold_assignments.csv",

        ENSEMBLE_DIR / "complete_model_ranking.csv",

        ENSEMBLE_DIR / "complete_oof_predictions.csv",

        ENSEMBLE_DIR / "ensemble_source_manifest.csv",

        F5_DIR / "sampled_hyperparameter_candidates.csv",

        F5_DIR / "optimization_settings.json",

        F5_DIR / "optimization_validation.csv",

        F5_DIR / "optimization_source_manifest.csv",

        F5_DIR / "exploratory_ensemble_analysis.csv",

        PROJECT_ROOT / "src" / "preprocessing_pipeline.py",

        PROJECT_ROOT / "src" / "baseline_training.py",

        PROJECT_ROOT / "src" / "experiment_config.py",

        Path(engine.__file__).resolve(),

        Path(__file__).resolve()
    ]

    paths.extend(REFERENCE_PATHS.values())

    rows = []

    for path in paths:

        if not path.is_file():

            raise FileNotFoundError(path)

        rows.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "File_Size_Bytes": path.stat().st_size,
            "SHA256": sha256_file(path)
        })

    return pd.DataFrame(rows)


# ============================================================
# 5. REUSE EXACT F5 SEARCH CANDIDATES
# ============================================================

def load_candidates():

    path = (
        F5_DIR / "sampled_hyperparameter_candidates.csv"
    )

    candidates = pd.read_csv(path)

    required = {
        "Candidate_ID",
        "Is_Original",
        *PARAMETER_NAMES
    }

    missing = required.difference(candidates.columns)

    assert not missing, (
        f"Missing candidate columns: {missing}"
    )

    assert len(candidates) == EXPECTED_CANDIDATES

    assert candidates["Candidate_ID"].is_unique

    assert not candidates[
        PARAMETER_NAMES
    ].duplicated().any()

    search_grid = []

    for _, row in candidates.iterrows():

        parameters = {}

        for name in PARAMETER_NAMES:

            value = row[name]

            if name in INTEGER_PARAMETERS:

                value = int(value)

            else:

                value = float(value)

            parameters[f"model__{name}"] = [value]

        search_grid.append(parameters)

    # Verify the original baseline is present.

    original_matches = np.ones(
        len(candidates),
        dtype=bool
    )

    for name, value in engine.ORIGINAL_PARAMETERS.items():

        original_matches &= np.isclose(
            candidates[name].to_numpy(dtype=float),
            float(value)
        )

    assert original_matches.sum() == 1

    return candidates, search_grid


# ============================================================
# 6. LOAD VERIFIED TRAINING DATA
# ============================================================

def load_experiment_data():

    dataset = load_training_data()

    X, y = prepare_xy(
        dataset,
        configuration=FEATURE_CONFIGURATION
    )

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    assert X.shape == (
        EXPECTED_RECORDS,
        EXPECTED_FEATURES
    )

    assert "selling_price" not in X.columns

    assert np.isfinite(y.to_numpy()).all()

    assert (y > 0).all()

    outer_splits = list(
        get_verified_cv_splits(X, y)
    )

    assert len(outer_splits) == OUTER_FOLDS

    fold_assignments = np.zeros(
        len(X),
        dtype=int
    )

    for fold, (train_idx, valid_idx) in enumerate(
        outer_splits,
        start=1
    ):

        assert len(
            np.intersect1d(train_idx, valid_idx)
        ) == 0

        assert (
            fold_assignments[valid_idx] == 0
        ).all()

        fold_assignments[valid_idx] = fold

    assert (fold_assignments > 0).all()

    return X, y, outer_splits, fold_assignments


# ============================================================
# 7. LOAD PREVIOUS MODEL PREDICTIONS
# ============================================================

def load_reference_predictions(y, fold_assignments):

    references = {}

    baseline = pd.read_csv(
        ENSEMBLE_DIR / "complete_oof_predictions.csv"
    )

    baseline = baseline.loc[
        baseline["Model_ID"] == REFERENCE_MODEL
    ].copy()

    references[REFERENCE_MODEL] = (
        engine.normalize_predictions(
            baseline,
            REFERENCE_MODEL,
            y.to_numpy(),
            fold_assignments
        )
    )

    for model_id, path in REFERENCE_PATHS.items():

        frame = pd.read_csv(path)

        references[model_id] = (
            engine.normalize_predictions(
                frame,
                model_id,
                y.to_numpy(),
                fold_assignments
            )
        )

    for model_id, expected in EXPECTED_MAES.items():

        actual = references[model_id][
            "Absolute_Error_INR"
        ].mean()

        assert np.isclose(
            actual,
            expected,
            atol=0.01,
            rtol=0
        ), f"Benchmark mismatch: {model_id}"

        print(
            f"Verified {model_id}: "
            f"MAE = INR {actual:,.2f}"
        )

    return references


# ============================================================
# 8. INDIVIDUAL MODEL COMPARISON
# ============================================================

def compare_individual_models(all_predictions):

    rows = []

    for model_id, frame in all_predictions.items():

        summary = engine.summarize_predictions(
            model_id,
            frame
        )

        rows.append(summary)

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "Rank",
        np.arange(1, len(comparison) + 1)
    )

    return comparison


# ============================================================
# 9. EXPLORATORY ENSEMBLE ANALYSIS
# ============================================================

def analyze_ensembles(all_predictions):

    model_ids = list(MODEL_ALIASES)

    reference = all_predictions[MODEL_ID]

    actual = reference[
        "Actual_Price_INR"
    ].to_numpy()

    fold_values = reference[
        "Fold"
    ].to_numpy()

    prediction_matrix = pd.DataFrame({

        MODEL_ALIASES[model_id]:

            all_predictions[model_id][
                "Predicted_Price_INR"
            ].to_numpy()

        for model_id in model_ids
    })

    residual_matrix = prediction_matrix.apply(
        lambda prediction: actual - prediction
    )

    residual_correlation = residual_matrix.corr()

    summaries = []
    prediction_frames = []
    weights = []

    for size in range(2, len(model_ids) + 1):

        for members in combinations(model_ids, size):

            aliases = [
                MODEL_ALIASES[member]
                for member in members
            ]

            ensemble_id = (
                "_".join(aliases) + "_Equal"
            )

            predictions = prediction_matrix[
                aliases
            ].mean(axis=1).to_numpy()

            residual = actual - predictions

            frame = pd.DataFrame({
                "Training_Row_Index":
                    np.arange(len(actual)),

                "Model_ID": ensemble_id,

                "Fold": fold_values,

                "Actual_Price_INR": actual,

                "Predicted_Price_INR": predictions,

                "Residual_INR": residual,

                "Absolute_Error_INR":
                    np.abs(residual),

                "Percentage_Error":
                    np.abs(residual) / actual * 100
            })

            summary = engine.summarize_predictions(
                ensemble_id,
                frame
            )

            summary["Components"] = size

            summary["Includes_F2_Raw"] = (
                MODEL_ID in members
            )

            summary["Includes_F5_Raw"] = (
                "Gradient_Boosting_F5_raw_tuned"
                in members
            )

            summaries.append(summary)

            prediction_frames.append(frame)

            for member in members:

                weights.append({
                    "Ensemble_ID": ensemble_id,
                    "Component_Model": member,
                    "Weight": 1.0 / size
                })

    ranking = pd.DataFrame(summaries)

    ranking = ranking.sort_values(
        "Mean_MAE_INR"
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "Rank",
        np.arange(1, len(ranking) + 1)
    )

    return (
        ranking,
        pd.concat(
            prediction_frames,
            ignore_index=True
        ),
        pd.DataFrame(weights),
        residual_correlation
    )


# ============================================================
# 10. RESEARCH FIGURES
# ============================================================

def create_figures(
    individual,
    segments,
    ensembles,
    residual_correlation,
    results
):

    sns.set_theme(style="whitegrid")

    # Figure 1: Individual model MAE

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual,
        x="Mean_MAE_INR",
        y="Model_ID"
    )

    plt.title("Individual Model MAE Comparison")
    plt.xlabel("Mean MAE (INR)")
    plt.ylabel("Model")

    save_figure("01_individual_mae.png")

    # Figure 2: RMSE comparison

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual.sort_values(
            "Mean_RMSE_INR"
        ),
        x="Mean_RMSE_INR",
        y="Model_ID"
    )

    plt.title("Individual Model RMSE Comparison")

    save_figure("02_individual_rmse.png")

    # Figure 3: R2 comparison

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual.sort_values(
            "Mean_R2",
            ascending=False
        ),
        x="Mean_R2",
        y="Model_ID"
    )

    plt.title("Mean Cross-Validation R2")

    save_figure("03_individual_r2.png")

    # Figure 4: Premium vehicle MAE

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual.sort_values(
            "Premium_MAE_INR"
        ),
        x="Premium_MAE_INR",
        y="Model_ID"
    )

    plt.title("Premium Vehicle MAE Comparison")

    save_figure("04_premium_mae.png")

    # Figure 5: Prediction bias

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=individual,
        x="Mean_Error_INR",
        y="Model_ID"
    )

    plt.axvline(0, linestyle="--")

    plt.title("Overall Prediction Bias")

    save_figure("05_prediction_bias.png")

    # Figure 6: Price segment comparison

    selected = segments.loc[
        segments["Model_ID"].isin([
            REFERENCE_MODEL,
            MODEL_ID,
            "Gradient_Boosting_F5_raw_tuned",
            "Gradient_Boosting_F5_log_tuned"
        ])
    ]

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=selected,
        x="Price_Segment",
        y="MAE_INR",
        hue="Model_ID"
    )

    plt.xticks(rotation=20)
    plt.title("F2 and F5 Price Segment Comparison")

    save_figure("06_price_segment_mae.png")

    # Figure 7: Residual correlations

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        residual_correlation,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.title("Optimized Model Residual Correlation")

    save_figure("07_residual_correlation.png")

    # Figure 8: Top exploratory ensembles

    plt.figure(figsize=(13, 8))

    sns.barplot(
        data=ensembles.head(15),
        x="Mean_MAE_INR",
        y="Model_ID"
    )

    plt.title("Top 15 Exploratory Ensembles")

    save_figure("08_top_ensembles.png")

    # Figure 9: Actual versus predicted

    predictions = results["predictions"]

    plt.figure(figsize=(9, 8))

    plt.scatter(
        predictions["Actual_Price_INR"],
        predictions["Predicted_Price_INR"],
        alpha=0.35,
        s=12
    )

    upper = max(
        predictions["Actual_Price_INR"].max(),
        predictions["Predicted_Price_INR"].max()
    )

    plt.plot(
        [0, upper],
        [0, upper],
        linestyle="--"
    )

    plt.xlabel("Actual Price (INR)")
    plt.ylabel("Predicted Price (INR)")
    plt.title("Optimized F2 Raw Predictions")

    save_figure("09_actual_vs_predicted.png")

    # Figure 10: Residual distribution

    plt.figure(figsize=(11, 6))

    residuals = (
        predictions["Actual_Price_INR"]
        - predictions["Predicted_Price_INR"]
    )

    sns.histplot(
        residuals,
        bins=60,
        kde=True
    )

    plt.title("F2 Raw Residual Distribution")

    save_figure("10_residual_distribution.png")

    # Figure 11: Candidate selection stability

    plt.figure(figsize=(9, 6))

    sns.countplot(
        data=results["parameters"],
        x="Selected_Candidate_ID"
    )

    plt.title("Selected Hyperparameter Candidates")

    save_figure("11_candidate_stability.png")

    # Figure 12: Generalization gap

    folds = results["folds"]

    plt.figure(figsize=(10, 6))

    plt.plot(
        folds["Outer_Fold"],
        folds["Training_MAE_INR"],
        marker="o",
        label="Training MAE"
    )

    plt.plot(
        folds["Outer_Fold"],
        folds["MAE_INR"],
        marker="o",
        label="Outer validation MAE"
    )

    plt.xlabel("Outer fold")
    plt.ylabel("MAE (INR)")
    plt.title("Training and Validation MAE")
    plt.legend()

    save_figure("12_generalization_gap.png")


# ============================================================
# 11. AUTOMATED VALIDATION
# ============================================================

def validate_experiment(
    X,
    y,
    candidates,
    results,
    tuned,
    individual,
    segments,
    ensembles,
    ensemble_predictions,
    weights,
    residual_correlation,
    fingerprints_before,
    fingerprints_after,
    fold_assignments
):

    checks = []

    def check(name, condition):

        checks.append({
            "Test": name,
            "Passed": bool(condition)
        })

    check(
        "Expected training records",
        len(X) == 5540
    )

    check(
        "Expected F2 input features",
        X.shape[1] == 17
    )

    check(
        "Target excluded",
        "selling_price" not in X.columns
    )

    check(
        "Positive target",
        (y > 0).all()
    )

    check(
        "Previous sources unchanged",
        fingerprints_before.equals(
            fingerprints_after
        )
    )

    check(
        "Expected candidate count",
        len(candidates) == 25
    )

    check(
        "Unique candidate configurations",
        not candidates[
            PARAMETER_NAMES
        ].duplicated().any()
    )

    check(
        "Expected outer folds",
        len(results["folds"]) == 5
    )

    check(
        "Expected inner split audits",
        len(results["splits"]) == 15
    )

    check(
        "Expected search result records",
        len(results["search"]) == 125
    )

    check(
        "Complete candidates per fold",
        (
            results["search"]
            .groupby("Outer_Fold")
            .size() == 25
        ).all()
    )

    check(
        "One selected configuration per fold",
        len(results["parameters"]) == 5
        and results["parameters"][
            "Outer_Fold"
        ].is_unique
    )

    check(
        "Inner optimization no worse than original",
        (
            results["parameters"][
                "Selected_Inner_MAE_INR"
            ]
            <= results["parameters"][
                "Original_Inner_MAE_INR"
            ] + 1e-8
        ).all()
    )

    check(
        "Complete OOF predictions",
        len(tuned) == 5540
    )

    check(
        "Unique OOF row positions",
        tuned["Training_Row_Index"].is_unique
    )

    check(
        "OOF row alignment",
        np.array_equal(
            tuned["Training_Row_Index"].to_numpy(),
            np.arange(5540)
        )
    )

    check(
        "Original fold assignments retained",
        np.array_equal(
            tuned["Fold"].to_numpy(),
            fold_assignments
        )
    )

    check(
        "Actual prices match",
        np.allclose(
            tuned["Actual_Price_INR"],
            y.to_numpy()
        )
    )

    check(
        "Finite predictions",
        np.isfinite(
            tuned["Predicted_Price_INR"]
        ).all()
    )

    check(
        "Residual reconstruction",
        np.allclose(
            tuned["Residual_INR"],
            tuned["Actual_Price_INR"]
            - tuned["Predicted_Price_INR"]
        )
    )

    check(
        "Absolute error reconstruction",
        np.allclose(
            tuned["Absolute_Error_INR"],
            tuned["Residual_INR"].abs()
        )
    )

    check(
        "Eight individual models compared",
        len(individual) == 8
    )

    check(
        "Complete price segment coverage",
        len(segments) == 40
    )

    check(
        "Price segment records preserved",
        (
            segments.groupby("Model_ID")[
                "Records"
            ].sum() == 5540
        ).all()
    )

    check(
        "Expected ensemble combinations",
        len(ensembles) == 120
    )

    check(
        "Unique ensemble identifiers",
        ensembles["Model_ID"].is_unique
    )

    check(
        "Complete ensemble predictions",
        len(ensemble_predictions)
        == 120 * 5540
    )

    check(
        "Complete predictions per ensemble",
        (
            ensemble_predictions
            .groupby("Model_ID")
            .size() == 5540
        ).all()
    )

    check(
        "Ensemble weights sum to one",
        np.allclose(
            weights.groupby("Ensemble_ID")[
                "Weight"
            ].sum(),
            1.0
        )
    )

    check(
        "Expected F2-containing ensembles",
        ensembles["Includes_F2_Raw"].sum() == 63
    )

    check(
        "Finite ensemble predictions",
        np.isfinite(
            ensemble_predictions[
                "Predicted_Price_INR"
            ]
        ).all()
    )

    check(
        "Finite residual correlations",
        np.isfinite(
            residual_correlation.to_numpy()
        ).all()
    )

    previous_best = ensembles.loc[
        ensembles["Model_ID"] == "Ridge_GB_XGB_Equal",
        "Mean_MAE_INR"
    ]

    check(
        "Previous best ensemble reproduced",
        len(previous_best) == 1
        and np.isclose(
            previous_best.iloc[0],
            71686.65370508772,
            atol=0.01,
            rtol=0
        )
    )

    validation = pd.DataFrame(checks)

    save_csv(
        validation,
        "optimization_validation.csv"
    )

    failed = validation.loc[
        ~validation["Passed"]
    ]

    if not failed.empty:

        print(failed.to_string(index=False))

        raise AssertionError(
            "One or more validation checks failed."
        )

    return validation


# ============================================================
# 12. MAIN EXPERIMENT
# ============================================================

def main(preflight_only=False):

    start = time.perf_counter()

    configure_engine()

    print("=" * 80)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 7.1G: GRADIENT BOOSTING F2 RAW")
    print("=" * 80)

    previous_integrity = (
        engine.verify_previous_manifest()
    )

    fingerprints_before = (
        capture_source_fingerprints()
    )

    X, y, outer_splits, fold_assignments = (
        load_experiment_data()
    )

    candidates, search_grid = load_candidates()

    references = load_reference_predictions(
        y,
        fold_assignments
    )

    # Check that the reused pipeline accepts
    # the exact F2 candidate parameters.

    pipeline = engine.build_pipeline()

    pipeline.set_params(**{
        key: values[0]
        for key, values in search_grid[0].items()
    })

    selected_columns = pipeline.named_steps[
        "preprocessor"
    ]

    print("\nPreflight checks passed.")
    print(f"Training records: {len(X)}")
    print(f"Input features: {X.shape[1]}")
    print(f"Search candidates: {len(candidates)}")
    print(f"Reference models: {len(references)}")
    print(f"Source files: {len(fingerprints_before)}")
    print(f"Outer folds: {len(outer_splits)}")

    if preflight_only:

        print("\nPREFLIGHT COMPLETED SUCCESSFULLY")
        print("No model training performed.")

        return

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_csv(
        previous_integrity,
        "previous_source_integrity.csv"
    )

    save_csv(
        fingerprints_before,
        "optimization_source_manifest.csv"
    )

    save_csv(
        candidates,
        "sampled_hyperparameter_candidates.csv"
    )

    save_json({
        "Experiment": EXPERIMENT_ID,
        "Model_ID": MODEL_ID,
        "Feature_Configuration": "F2",
        "Target_Mode": "raw",
        "Random_State": RANDOM_STATE,
        "Outer_Folds": OUTER_FOLDS,
        "Inner_Folds": INNER_FOLDS,
        "Candidates": EXPECTED_CANDIDATES,
        "Candidate_Source": str(
            F5_DIR
            / "sampled_hyperparameter_candidates.csv"
        ),
        "Primary_Metric": "MAE_INR",
        "Reserved_Test_Used": False,
        "Ensembles_Exploratory_Only": True
    }, "optimization_settings.json")

    print("\nStarting nested optimization...")
    print("Expected inner fits: 375")
    print("Expected outer refits: 5")
    print("Expected total fits: 380")

    results = engine.run_nested_optimization(
        X,
        y,
        outer_splits,
        candidates,
        search_grid
    )

    tuned = engine.normalize_predictions(
        results["predictions"],
        MODEL_ID,
        y.to_numpy(),
        fold_assignments
    )

    # Save expensive training outputs immediately.

    save_csv(
        tuned,
        "optimized_oof_predictions.csv"
    )

    output_names = {
        "folds":
            "optimized_fold_results.csv",

        "search":
            "hyperparameter_search_results.csv",

        "parameters":
            "best_parameters_by_fold.csv",

        "splits":
            "nested_split_validation.csv",

        "warnings":
            "training_warnings.csv",

        "importance":
            "fold_feature_importance.csv",

        "learning":
            "boosting_learning_curves.csv"
    }

    for key, filename in output_names.items():

        save_csv(results[key], filename)

    all_predictions = references.copy()

    all_predictions[MODEL_ID] = tuned

    individual = compare_individual_models(
        all_predictions
    )

    save_csv(
        individual,
        "individual_model_comparison.csv"
    )

    tuned_summary = individual.loc[
        individual["Model_ID"] == MODEL_ID
    ].copy()

    save_csv(
        tuned_summary,
        "optimized_model_summary.csv"
    )

    segments = engine.analyze_price_segments(
        all_predictions
    )

    save_csv(
        segments,
        "price_segment_comparison.csv"
    )

    (
        ensembles,
        ensemble_predictions,
        weights,
        residual_correlation
    ) = analyze_ensembles(all_predictions)

    save_csv(
        ensembles,
        "exploratory_ensemble_analysis.csv"
    )

    save_csv(
        ensemble_predictions,
        "exploratory_ensemble_predictions.csv"
    )

    save_csv(
        weights,
        "exploratory_ensemble_weights.csv"
    )

    residual_correlation.to_csv(
        REPORT_DIR / "residual_correlation.csv"
    )

    # Independent candidate stability report.

    candidate_frequency = (
        results["parameters"]
        ["Selected_Candidate_ID"]
        .value_counts()
        .rename_axis("Candidate_ID")
        .reset_index(name="Selection_Count")
    )

    candidate_summary = candidates.merge(
        candidate_frequency,
        on="Candidate_ID",
        how="left"
    )

    candidate_summary["Selection_Count"] = (
        candidate_summary["Selection_Count"]
        .fillna(0)
        .astype(int)
    )

    save_csv(
        candidate_summary,
        "candidate_selection_frequency.csv"
    )

    learning_diagnostics = (
        engine.analyze_learning_curves(
            results["learning"]
        )
    )

    save_csv(
        learning_diagnostics,
        "learning_curve_diagnostics.csv"
    )

    # F2 versus F5 comparison.

    raw_comparison = individual.loc[
        individual["Model_ID"].isin([
            REFERENCE_MODEL,
            MODEL_ID,
            "Gradient_Boosting_F5_raw_tuned"
        ])
    ]

    save_csv(
        raw_comparison,
        "raw_feature_configuration_comparison.csv"
    )

    # Paired error comparison.

    paired_rows = []

    for reference_id, frame in references.items():

        old_errors = frame[
            "Absolute_Error_INR"
        ].to_numpy()

        new_errors = tuned[
            "Absolute_Error_INR"
        ].to_numpy()

        paired_rows.append({
            "Reference_Model": reference_id,

            "Reference_MAE_INR":
                old_errors.mean(),

            "Optimized_MAE_INR":
                new_errors.mean(),

            "MAE_Improvement_INR":
                old_errors.mean()
                - new_errors.mean(),

            "MAE_Improvement_Percentage":
                (
                    old_errors.mean()
                    - new_errors.mean()
                ) / old_errors.mean() * 100,

            "Vehicles_Improved_Percentage":
                (new_errors < old_errors).mean()
                * 100
        })

    save_csv(
        pd.DataFrame(paired_rows),
        "paired_model_comparison.csv"
    )

    fingerprints_after = (
        capture_source_fingerprints()
    )

    validation = validate_experiment(
        X,
        y,
        candidates,
        results,
        tuned,
        individual,
        segments,
        ensembles,
        ensemble_predictions,
        weights,
        residual_correlation,
        fingerprints_before,
        fingerprints_after,
        fold_assignments
    )

    create_figures(
        individual,
        segments,
        ensembles,
        residual_correlation,
        results
    )

    optimized = tuned_summary.iloc[0]

    best_ensemble = ensembles.iloc[0]

    best_f2_ensemble = ensembles.loc[
        ensembles["Includes_F2_Raw"]
    ].iloc[0]

    improvement = (
        ORIGINAL_MAE
        - optimized["Mean_MAE_INR"]
    ) / ORIGINAL_MAE * 100

    runtime = time.perf_counter() - start

    summary = {
        "Experiment": EXPERIMENT_ID,
        "Model": MODEL_ID,
        "Training Records": len(X),
        "Input Features": X.shape[1],
        "Search Candidates": len(candidates),
        "Outer Folds": OUTER_FOLDS,
        "Inner Folds": INNER_FOLDS,
        "Expected Total Model Fits": 380,
        "Search Result Records": len(results["search"]),
        "OOF Predictions": len(tuned),
        "Original F2 Raw MAE INR": ORIGINAL_MAE,

        "Optimized F2 Raw MAE INR":
            optimized["Mean_MAE_INR"],

        "Optimized F2 Raw RMSE INR":
            optimized["Mean_RMSE_INR"],

        "Optimized Mean R2":
            optimized["Mean_R2"],

        "Optimized MAPE Percentage":
            optimized["OOF_MAPE_Percentage"],

        "Optimized Premium MAE INR":
            optimized["Premium_MAE_INR"],

        "Optimized Mean Error INR":
            optimized["Mean_Error_INR"],

        "MAE Improvement Percentage":
            improvement,

        "Beats Optimized F5 Raw":
            optimized["Mean_MAE_INR"]
            < 76528.49544349557,

        "Training MAE INR":
            results["folds"][
                "Training_MAE_INR"
            ].mean(),

        "Generalization Gap INR":
            results["folds"][
                "MAE_Generalization_Gap_INR"
            ].mean(),

        "Exploratory Ensembles":
            len(ensembles),

        "Best Exploratory Ensemble":
            best_ensemble["Model_ID"],

        "Best Exploratory Ensemble MAE INR":
            best_ensemble["Mean_MAE_INR"],

        "Best F2 Raw Ensemble":
            best_f2_ensemble["Model_ID"],

        "Best F2 Raw Ensemble MAE INR":
            best_f2_ensemble["Mean_MAE_INR"],

        "Validation Tests Passed":
            int(validation["Passed"].sum()),

        "Training Warning Records":
            len(results["warnings"]),

        "Research Figures Generated": 12,

        "Source Fingerprints":
            len(fingerprints_before),

        "Reserved Test Dataset Accessed": False,

        "Final Model Selected": False,

        "Final Ensemble Selected": False,

        "Production Model Saved": False,

        "Total Runtime Seconds": runtime
    }

    summary_frame = pd.DataFrame({
        "Metric": list(summary.keys()),
        "Value": list(summary.values())
    })

    save_csv(
        summary_frame,
        "optimization_experiment_summary.csv"
    )

    report = [
        "# Gradient Boosting F2 Raw Optimization",
        "",
        "## Experimental methodology",
        "",
        "Five outer folds and three inner folds.",
        "Exact F5 Raw hyperparameter candidates reused.",
        "Preprocessing fitted within training partitions.",
        "Reserved test dataset excluded.",
        "",
        "## Experimental results",
        ""
    ]

    for key, value in summary.items():

        report.append(f"- {key}: {value}")

    report.extend([
        "",
        "## Research limitations",
        "",
        "- Exploratory ensemble rankings use development OOF predictions.",
        "- Repeated development-fold comparisons may introduce selection optimism.",
        "- Premium vehicle evaluation contains relatively few observations.",
        "- No final production model or ensemble has been selected."
    ])

    (
        REPORT_DIR
        / "GRADIENT_BOOSTING_RAW_F2_REPORT.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 80)
    print("FINAL EXPERIMENT SUMMARY")
    print("=" * 80)

    print(summary_frame.to_string(index=False))

    print("\nPHASE 7.1G COMPLETED SUCCESSFULLY")


# ============================================================
# 13. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify compatibility without training"
    )

    args = parser.parse_args()

    main(preflight_only=args.preflight)
