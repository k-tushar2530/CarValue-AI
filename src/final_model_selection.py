"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 8A:
FINAL MODEL SELECTION AND CONFIGURATION FREEZING

Experiment: E08-A

Objectives:
    1. Verify all historical research results.
    2. Select the final ensemble architecture.
    3. Freeze exact base-model hyperparameters.
    4. Freeze the feature configurations.
    5. Predeclare reserved-test evaluation candidates.
    6. Preserve a reproducible configuration manifest.

No model fitting.
No reserved test dataset access.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error

import grouped_generalization_robustness as gr
import stacking_ensemble_optimization as sc
import weighted_ensemble_optimization as we


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

GROUPED_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "grouped_robustness"
)

ADAPTIVE_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "adaptive_optimization"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "final_model_selection"
)

MANIFEST_PATH = (
    REPORT_DIR
    / "final_model_manifest.json"
)

DIGEST_PATH = (
    REPORT_DIR
    / "final_model_manifest.sha256"
)

PRIMARY_MODEL = (
    "Ridge_GB_GBRawF2_CBNative_Equal"
)

PRIMARY_COMPONENTS = [
    "Ridge",
    "GB",
    "GBRawF2",
    "CBNative"
]

PRIMARY_WEIGHTS = [
    0.25,
    0.25,
    0.25,
    0.25
]

EXPECTED_TRAINING_RECORDS = 5540

EXPECTED_RANDOM_MAE = 71305.47147525185

EXPECTED_GROUPED_MAE = 105367.46609443272

EXPECTED_GROUPED_R2 = 0.8536048867514259

check = sc.check

require = sc.require


# ============================================================
# 3. UTILITY FUNCTIONS
# ============================================================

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


def save_csv(frame, filename):

    frame.to_csv(
        REPORT_DIR / filename,
        index=False
    )


# ============================================================
# 4. VERIFY COMPLETED RESEARCH
# ============================================================

def verify_research_sources():

    check(
        "Grouped experiment validation passed",

        sc.csv_validation_passed(
            GROUPED_DIR
            / "grouped_validation.csv"
        )
    )

    check(
        "Adaptive experiment validation passed",

        sc.csv_validation_passed(
            ADAPTIVE_DIR
            / "adaptive_validation.csv"
        )
    )

    grouped_manifest = pd.read_csv(
        GROUPED_DIR
        / "grouped_source_manifest.csv"
    )

    check(
        "Expected 119 historical source fingerprints",

        len(grouped_manifest) == 119
    )

    sources = []

    for record in grouped_manifest.itertuples(
        index=False
    ):

        path = (
            ROOT
            / record.Source
        ).resolve()

        require(
            path.is_relative_to(ROOT),

            "Historical source outside project."
        )

        require(
            path.exists(),

            f"Historical source missing: {path}"
        )

        digest = sc.sha256_file(
            path
        )

        require(
            record.SHA256_Before
            == record.SHA256_After
            == digest,

            f"Historical source integrity failure: {path}"
        )

        sources.append(path)

    check(
        "All 119 historical source hashes verified",

        True
    )

    grouped_checkpoints = sorted(
        (
            GROUPED_DIR
            / "checkpoints"
        ).glob("*.json")
    )

    check(
        "All fifty grouped checkpoints available",

        len(grouped_checkpoints) == 50
    )

    sources.extend(
        grouped_checkpoints
    )

    sources.extend([
        Path(__file__).resolve(),

        GROUPED_DIR
        / "grouped_run_manifest.json",

        GROUPED_DIR
        / "grouped_experiment_summary.csv",

        GROUPED_DIR
        / "grouped_robustness_comparison.csv",

        GROUPED_DIR
        / "grouped_validation.csv",

        GROUPED_DIR
        / "grouped_source_manifest.csv",

        GROUPED_DIR
        / "grouped_oof_predictions.csv",

        GROUPED_DIR
        / "grouped_fold_assignments.csv",

        GROUPED_DIR
        / "grouped_prediction_corrections.csv",

        GROUPED_DIR
        / "frozen_base_parameters.json",

        GROUPED_DIR
        / "grouped_frozen_parameter_selection.csv",

        ADAPTIVE_DIR
        / "combined_ensemble_ranking.csv",

        ADAPTIVE_DIR
        / "adaptive_validation.csv"
    ])

    for path in sources:

        require(
            path.exists(),

            f"Missing final selection source: {path}"
        )

    print(
        "[PASS] Historical research integrity verified"
    )

    return sorted(set(sources))


# ============================================================
# 5. VERIFY MODEL SELECTION
# ============================================================

def select_primary_model():

    random_ranking = pd.read_csv(
        ADAPTIVE_DIR
        / "combined_ensemble_ranking.csv"
    )

    grouped_ranking = pd.read_csv(
        GROUPED_DIR
        / "grouped_robustness_comparison.csv"
    )

    check(
        "Expected 108 exploratory ensemble candidates",

        len(random_ranking) == 108
    )

    check(
        "Expected eight grouped candidates",

        len(grouped_ranking) == 8
    )

    random_best = random_ranking.sort_values(
        ["Mean_MAE_INR", "Model_ID"]
    ).iloc[0]

    grouped_best = grouped_ranking.sort_values(
        ["Grouped_OOF_MAE_INR", "Model_ID"]
    ).iloc[0]

    check(
        "Primary architecture selected by random CV",

        random_best["Model_ID"]
        == PRIMARY_MODEL
    )

    check(
        "Primary architecture selected by grouped CV",

        grouped_best["Model_ID"]
        == PRIMARY_MODEL
    )

    check(
        "Historical random CV MAE reproduced",

        sc.close_values(
            grouped_best[
                "Random_CV_MAE_INR"
            ],

            EXPECTED_RANDOM_MAE
        )
    )

    check(
        "Historical grouped CV MAE reproduced",

        sc.close_values(
            grouped_best[
                "Grouped_OOF_MAE_INR"
            ],

            EXPECTED_GROUPED_MAE
        )
    )

    check(
        "Historical grouped CV R2 reproduced",

        np.isclose(
            grouped_best[
                "Grouped_OOF_R2"
            ],

            EXPECTED_GROUPED_R2,

            atol=1e-10,

            rtol=1e-10
        )
    )

    print(
        "[PASS] Primary architecture wins both "
        "random and grouped MAE"
    )

    return grouped_ranking, grouped_best


# ============================================================
# 6. VERIFY THE GROUPED RUN SIGNATURE
# ============================================================

def verify_grouped_run():

    run = read_json(
        GROUPED_DIR
        / "grouped_run_manifest.json"
    )

    settings = run["Settings"]

    reproduced_signature = hashlib.sha256(
        canonical_json(
            settings
        ).encode("utf-8")
    ).hexdigest()

    check(
        "Grouped experiment signature reproduced",

        reproduced_signature
        == run["Signature"]
    )

    frozen = read_json(
        GROUPED_DIR
        / "frozen_base_parameters.json"
    )

    check(
        "Grouped frozen parameter manifest reproduced",

        canonical_json(frozen)
        == canonical_json(
            settings["Frozen_Parameters"]
        )
    )

    check(
        "Exactly four frozen base configurations",

        set(frozen)
        == set(PRIMARY_COMPONENTS)
    )

    reconstructed, _ = (
        gr.freeze_base_parameters()
    )

    check(
        "Historical parameter selection reproduced",

        canonical_json(frozen)
        == canonical_json(reconstructed)
    )

    print(
        "[PASS] Exact final base-model parameters verified"
    )

    return frozen


# ============================================================
# 7. VERIFY FINAL TRAINING FEATURES
# ============================================================

def verify_training_data():

    (
        data,
        feature_sets,
        y,
        random_folds,
        groups,
        brands
    ) = gr.load_training_features()

    check(
        "Final training record count",

        len(data)
        == EXPECTED_TRAINING_RECORDS
    )

    specifications = {}

    for alias in PRIMARY_COMPONENTS:

        configuration = (
            gr.BASE_CONFIGURATIONS[alias]
        )

        X = feature_sets[
            configuration
        ]

        expected_count = {
            "F2": 17,
            "F5": 28,
            "F6": 29

        }[configuration]

        check(
            f"Final feature schema verified: {alias}",

            X.shape[1]
            == expected_count
        )

        specifications[alias] = {
            "Model_ID": gr.BASE_IDS[alias],

            "Feature_Configuration": (
                configuration
            ),

            "Feature_Count": X.shape[1],

            "Input_Columns": list(X.columns),

            "Target_Mode": (
                "Raw"
                if alias == "GBRawF2"
                else "Log"
            ),

            "Prediction_Unit": "INR"
        }

    return (
        data,
        y,
        specifications
    )


# ============================================================
# 8. VERIFY GROUPED OOF EVIDENCE
# ============================================================

def verify_grouped_predictions(
    y,
    comparison
):

    oof = pd.read_csv(
        GROUPED_DIR
        / "grouped_oof_predictions.csv"
    )

    check(
        "Expected 44320 grouped prediction records",

        len(oof) == 44320
    )

    check(
        "Unique grouped model-row combinations",

        not oof.duplicated(
            ["Model_ID", sc.ROW]
        ).any()
    )

    for record in comparison.itertuples(
        index=False
    ):

        selected = oof.loc[
            oof["Model_ID"]
            == record.Model_ID
        ].sort_values(
            sc.ROW
        )

        require(
            len(selected)
            == EXPECTED_TRAINING_RECORDS,

            "Incomplete grouped reference predictions."
        )

        require(
            np.array_equal(
                selected[
                    sc.ROW
                ].to_numpy(),

                np.arange(
                    EXPECTED_TRAINING_RECORDS
                )
            ),

            "Grouped row alignment mismatch."
        )

        require(
            sc.close_values(
                selected[
                    sc.ACTUAL
                ].to_numpy(dtype=float),

                y
            ),

            "Grouped target alignment mismatch."
        )

        predictions = selected[
            sc.PREDICTED
        ].to_numpy(dtype=float)

        require(
            np.isfinite(predictions).all()
            and (predictions > 0).all(),

            "Invalid grouped reference predictions."
        )

        observed = mean_absolute_error(
            y,

            predictions
        )

        require(
            sc.close_values(
                observed,

                record.Grouped_OOF_MAE_INR
            ),

            (
                "Grouped MAE reproduction failed: "
                f"{record.Model_ID}"
            )
        )

    check(
        "All eight grouped candidate MAEs reproduced",

        True
    )


# ============================================================
# 9. PREDECLARE RESERVED-TEST BENCHMARKS
# ============================================================

def evaluation_candidates():

    candidates = [
        {
            "Model_ID": PRIMARY_MODEL,

            "Role": "Primary_Final_Model",

            "Type": "Equal_Ensemble",

            "Components": PRIMARY_COMPONENTS,

            "Weights": PRIMARY_WEIGHTS
        },

        {
            "Model_ID": "Ridge_GBRawF2_Equal",

            "Role": "Compact_Comparison",

            "Type": "Equal_Ensemble",

            "Components": [
                "Ridge",
                "GBRawF2"
            ],

            "Weights": [
                0.5,
                0.5
            ]
        },

        {
            "Model_ID": (
                "Ridge_GB_GBRawF2_Equal"
            ),

            "Role": "Three_Model_Comparison",

            "Type": "Equal_Ensemble",

            "Components": [
                "Ridge",
                "GB",
                "GBRawF2"
            ],

            "Weights": [
                1 / 3,
                1 / 3,
                1 / 3
            ]
        }
    ]

    for alias in PRIMARY_COMPONENTS:

        candidates.append({
            "Model_ID": gr.BASE_IDS[alias],

            "Role": "Individual_Comparison",

            "Type": "Individual",

            "Components": [alias],

            "Weights": [1.0]
        })

    candidates.append({
        "Model_ID": "Dummy_Median_Training",

        "Role": "Non_Learning_Benchmark",

        "Type": "Dummy_Median",

        "Components": [],

        "Weights": []
    })

    check(
        "Eight reserved-test candidates predeclared",

        len(candidates) == 8
    )

    for candidate in candidates:

        if candidate["Type"] == "Dummy_Median":

            continue

        require(
            len(candidate["Components"])
            == len(candidate["Weights"]),

            "Candidate weight dimensions invalid."
        )

        require(
            np.isclose(
                sum(candidate["Weights"]),
                1.0
            ),

            "Candidate weights do not sum to one."
        )

        require(
            all(
                weight >= 0

                for weight in candidate["Weights"]
            ),

            "Negative final candidate weight."
        )

    return candidates


# ============================================================
# 10. CONSTRUCT THE FROZEN MANIFEST
# ============================================================

def create_manifest(
    frozen,
    feature_specifications,
    fingerprints,
    y,
    grouped_best,
    candidates
):

    models = {}

    for alias in PRIMARY_COMPONENTS:

        specification = (
            feature_specifications[alias].copy()
        )

        specification[
            "Frozen_Parameters"
        ] = frozen[alias]

        models[alias] = specification

    manifest = {
        "Manifest_Version": "1.0",

        "Experiment": "E08-A",

        "Selection_Status": "Frozen",

        "Primary_Model_ID": PRIMARY_MODEL,

        "Primary_Selection_Metric": "MAE",

        "Selection_Rule": (
            "Lowest historical random CV MAE and "
            "lowest grouped CV MAE among the "
            "evaluated shortlisted candidates"
        ),

        "Base_Parameter_Selection_Rule": (
            "Most frequently selected historical "
            "parameter configuration; ties resolved "
            "by earliest historical fold"
        ),

        "Training_Records": len(y),

        "Training_Source": str(
            sc.TRAINING_PATH.relative_to(ROOT)
        ),

        "Training_Source_SHA256": (
            sc.sha256_file(
                sc.TRAINING_PATH
            )
        ),

        "Target_Column": "selling_price",

        "Prediction_Currency": "INR",

        "Base_Model_Specifications": models,

        "Primary_Components": PRIMARY_COMPONENTS,

        "Primary_Weights": PRIMARY_WEIGHTS,

        "Prediction_Policy": {
            "Non_Finite_Predictions": "Reject",

            "Non_Positive_Raw_Predictions": (
                "Replace_With_INR_1"
            ),

            "Non_Positive_Log_Predictions": (
                "Reject"
            ),

            "Positive_Predictions": (
                "Preserve_Unchanged"
            ),

            "Minimum_Replacement_Price_INR": 1.0
        },

        "Training_Median_Price_INR": float(
            np.median(y)
        ),

        "Historical_Research_Evidence": {
            "Random_CV_MAE_INR": float(
                grouped_best[
                    "Random_CV_MAE_INR"
                ]
            ),

            "Random_OOF_R2": float(
                grouped_best[
                    "Random_OOF_R2"
                ]
            ),

            "Grouped_CV_MAE_INR": float(
                grouped_best[
                    "Grouped_OOF_MAE_INR"
                ]
            ),

            "Grouped_OOF_R2": float(
                grouped_best[
                    "Grouped_OOF_R2"
                ]
            ),

            "Grouped_OOF_RMSE_INR": float(
                grouped_best[
                    "Grouped_OOF_RMSE_INR"
                ]
            )
        },

        "Reserved_Test_Evaluation_Candidates": (
            candidates
        ),

        "Final_Training_Protocol": {
            "Fit_All_Four_Base_Models_From_Scratch": True,

            "Training_Record_Count": len(y),

            "Hyperparameter_Search": False,

            "Fit_Preprocessing_On_Training_Only": True,

            "Expected_Final_Base_Model_Fits": 4
        },

        "Reserved_Test_Protocol": {
            "Reserved_Test_Records_Expected": 1386,

            "Primary_Model_Predeclared": True,

            "Test_Based_Model_Selection_Allowed": False,

            "Test_Based_Hyperparameter_Tuning_Allowed": False,

            "Evaluation_Only_After_Final_Training": True
        },

        "Historical_Results_Are_Exploratory": True,

        "Historical_Random_And_Grouped_Parameter_Policies_Differ": True,

        "Final_Model_Trained": False,

        "Reserved_Test_Dataset_Accessed": False,

        "Source_Fingerprints": fingerprints
    }

    check(
        "Final ensemble weights are non-negative",

        all(
            weight >= 0

            for weight in PRIMARY_WEIGHTS
        )
    )

    check(
        "Final ensemble weights sum to one",

        np.isclose(
            sum(PRIMARY_WEIGHTS),
            1.0
        )
    )

    return manifest


# ============================================================
# 11. IMMUTABLE CONFIGURATION STORAGE
# ============================================================

def freeze_manifest(manifest):

    manifest_exists = MANIFEST_PATH.exists()

    digest_exists = DIGEST_PATH.exists()

    require(
        manifest_exists == digest_exists,

        "Incomplete existing freeze. Inspect before continuing."
    )

    if manifest_exists:

        existing = read_json(
            MANIFEST_PATH
        )

        require(
            canonical_json(existing)
            == canonical_json(manifest),

            (
                "Existing frozen configuration differs. "
                "Do not overwrite it."
            )
        )

        actual_digest = sc.sha256_file(
            MANIFEST_PATH
        )

        saved_digest = DIGEST_PATH.read_text(
            encoding="utf-8"
        ).strip()

        require(
            actual_digest == saved_digest,

            "Existing frozen manifest hash mismatch."
        )

        print(
            "[PASS] Existing frozen manifest verified"
        )

        return actual_digest

    gr.write_json(
        MANIFEST_PATH,

        manifest
    )

    digest = sc.sha256_file(
        MANIFEST_PATH
    )

    temporary = DIGEST_PATH.with_suffix(
        ".tmp"
    )

    temporary.write_text(
        digest + "\n",

        encoding="utf-8"
    )

    temporary.replace(
        DIGEST_PATH
    )

    print(
        "[PASS] Final configuration frozen"
    )

    return digest


# ============================================================
# 12. MAIN FINAL MODEL SELECTION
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
        "PHASE 8A: FINAL MODEL CONFIGURATION FREEZING"
    )

    print("=" * 80)

    sources = verify_research_sources()

    fingerprints_before = (
        sc.fingerprints(sources)
    )

    comparison, grouped_best = (
        select_primary_model()
    )

    frozen = verify_grouped_run()

    data, y, specifications = (
        verify_training_data()
    )

    verify_grouped_predictions(
        y,

        comparison
    )

    candidates = evaluation_candidates()

    manifest = create_manifest(
        frozen,

        specifications,

        fingerprints_before,

        y,

        grouped_best,

        candidates
    )

    check(
        "Source fingerprints unchanged during selection",

        fingerprints_before
        == sc.fingerprints(sources)
    )

    print(
        "\nPREFLIGHT CHECKS PASSED"
    )

    print(
        f"Selected primary model: {PRIMARY_MODEL}"
    )

    print(
        "Final base models: 4"
    )

    print(
        "Final training records: 5540"
    )

    print(
        "Reserved-test evaluation candidates: 8"
    )

    print(
        "No test data accessed."
    )

    if args.preflight:

        print(
            "\nPREFLIGHT COMPLETED SUCCESSFULLY"
        )

        print(
            "Final configuration not yet written."
        )

        return

    REPORT_DIR.mkdir(
        parents=True,

        exist_ok=True
    )

    manifest_digest = freeze_manifest(
        manifest
    )

    check(
        "Frozen manifest SHA256 verified",

        sc.sha256_file(
            MANIFEST_PATH
        ) == manifest_digest
    )

    output_candidates = []

    for candidate in candidates:

        output_candidates.append({
            "Model_ID": candidate[
                "Model_ID"
            ],

            "Role": candidate[
                "Role"
            ],

            "Type": candidate[
                "Type"
            ],

            "Components": "|".join(
                candidate[
                    "Components"
                ]
            ),

            "Weights_JSON": canonical_json(
                candidate[
                    "Weights"
                ]
            )
        })

    save_csv(
        pd.DataFrame(output_candidates),

        "reserved_test_evaluation_plan.csv"
    )

    parameter_rows = []

    for alias in PRIMARY_COMPONENTS:

        record = manifest[
            "Base_Model_Specifications"
        ][alias]

        parameter_rows.append({
            "Alias": alias,

            "Model_ID": record[
                "Model_ID"
            ],

            "Feature_Configuration": record[
                "Feature_Configuration"
            ],

            "Feature_Count": record[
                "Feature_Count"
            ],

            "Target_Mode": record[
                "Target_Mode"
            ],

            "Ensemble_Weight": 0.25,

            "Frozen_Parameters_JSON": (
                canonical_json(
                    frozen[alias]
                )
            )
        })

    parameter_frame = pd.DataFrame(
        parameter_rows
    )

    save_csv(
        parameter_frame,

        "final_base_model_configuration.csv"
    )

    save_csv(
        comparison,

        "final_selection_evidence.csv"
    )

    source_manifest = pd.DataFrame([
        {
            "Source": name,

            "SHA256": digest
        }

        for name, digest
        in fingerprints_before.items()
    ])

    save_csv(
        source_manifest,

        "final_selection_source_manifest.csv"
    )

    validation = pd.DataFrame(
        sc.VALIDATION_RECORDS
    )

    save_csv(
        validation,

        "final_selection_validation.csv"
    )

    summary = pd.DataFrame([
        (
            "Experiment",
            "E08-A"
        ),

        (
            "Final Selected Model",
            PRIMARY_MODEL
        ),

        (
            "Selection Metric",
            "MAE"
        ),

        (
            "Selection Method",
            "Equal Weight Ensemble"
        ),

        (
            "Frozen Base Models",
            4
        ),

        (
            "Weight Per Model",
            0.25
        ),

        (
            "Final Training Records",
            len(data)
        ),

        (
            "Historical Random CV MAE INR",
            EXPECTED_RANDOM_MAE
        ),

        (
            "Historical Grouped CV MAE INR",
            EXPECTED_GROUPED_MAE
        ),

        (
            "Historical Grouped CV R2",
            EXPECTED_GROUPED_R2
        ),

        (
            "Reserved Test Evaluation Candidates",
            len(candidates)
        ),

        (
            "Training Median Price INR",
            float(np.median(y))
        ),

        (
            "Frozen Manifest SHA256",
            manifest_digest
        ),

        (
            "Verified Source Fingerprints",
            len(source_manifest)
        ),

        (
            "Validation Tests Passed",
            int(validation["Passed"].sum())
        ),

        (
            "Final Model Selected",
            True
        ),

        (
            "Final Parameters Frozen",
            True
        ),

        (
            "Final Model Trained",
            False
        ),

        (
            "Additional Model Fits",
            0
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
            "Production Model Saved",
            False
        ),

        (
            "Runtime Seconds",
            time.perf_counter() - started
        )

    ], columns=["Metric", "Value"])

    save_csv(
        summary,

        "final_model_selection_summary.csv"
    )

    report = f"""
# E08-A: Final Model Selection

## Selected architecture

{PRIMARY_MODEL}

- Ridge Regression F6 Log: 25%
- Gradient Boosting F5 Log: 25%
- Gradient Boosting F2 Raw: 25%
- Native CatBoost F6 Log: 25%

## Selection evidence

Historical random CV MAE:
INR {EXPECTED_RANDOM_MAE:,.2f}

Historical grouped CV MAE:
INR {EXPECTED_GROUPED_MAE:,.2f}

Historical grouped CV R2:
{EXPECTED_GROUPED_R2:.6f}

The primary ensemble has the lowest historical
MAE under both evaluated validation schemes.

## Configuration freezing

The exact parameter dictionaries, feature schemas,
prediction policy, ensemble weights and test
evaluation candidates have been frozen.

Manifest SHA256:
{manifest_digest}

No further hyperparameter optimization is planned.

## Remaining protocol

Train the four frozen base-model configurations
from scratch using the complete training dataset.

Evaluate the primary ensemble and predeclared
comparators on the reserved test dataset.

Do not change the primary model or tune parameters
in response to reserved test results.

## Research limitations

Historical validation scores are exploratory.

Random CV used fold-specific optimized settings
whereas grouped CV used frozen settings.

The final full-training configuration has not yet
received an independent reserved-test evaluation.

Reserved test records remain untouched.
"""

    (
        REPORT_DIR
        / "FINAL_MODEL_SELECTION_REPORT.md"
    ).write_text(
        report.strip(),

        encoding="utf-8"
    )

    print("\n" + "=" * 80)

    print(
        "FINAL MODEL SELECTION SUMMARY"
    )

    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print(
        "\nFINAL BASE MODEL CONFIGURATIONS"
    )

    print(
        parameter_frame[[
            "Alias",

            "Feature_Configuration",

            "Feature_Count",

            "Target_Mode",

            "Ensemble_Weight"
        ]].to_string(index=False)
    )

    print("\n" + "=" * 80)

    print(
        "PHASE 8A COMPLETED SUCCESSFULLY"
    )

    print("=" * 80)

    print(
        "Final parameters frozen."
    )

    print(
        "No final models trained yet."
    )

    print(
        "Reserved test dataset remains untouched."
    )

    print(
        f"\nReports saved to:\n{REPORT_DIR}"
    )


if __name__ == "__main__":

    main()