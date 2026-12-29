"""
INTELLIGENT USED CAR PRICE PREDICTION

PHASE 7.2B:
WEIGHTED ENSEMBLE OPTIMIZATION RECOVERY

Purpose:
    Recover the interrupted weighted ensemble experiment
    without modifying the original optimization source.

Prediction policy:
    - Preserve finite positive predictions.
    - Replace non-positive raw-target predictions with INR 1.
    - Reject non-finite predictions.
    - Reject invalid predictions from logarithmic models.
    - Preserve completed checkpoints.
    - Record all prediction corrections.
"""

from pathlib import Path
import hashlib
import inspect
import json
import functools
import sys

import numpy as np
import pandas as pd

import weighted_ensemble_optimization as original


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_SOURCE = (
    ROOT
    / "src"
    / "weighted_ensemble_optimization.py"
)

RECOVERY_SOURCE = Path(__file__).resolve()

REPORT_DIR = (
    ROOT
    / "reports"
    / "ensemble_research"
    / "weighted_optimization"
)

CHECKPOINT_DIR = REPORT_DIR / "checkpoints"

AUDIT_DIR = REPORT_DIR / "recovery_audit"

MANIFEST_PATH = (
    REPORT_DIR
    / "weighted_recovery_manifest.json"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RAW_ALIASES = {
    "GBRaw",
    "GBRawF2"
}

MINIMUM_PRICE = 1.0

EXPECTED_INITIAL_CHECKPOINTS = {
    "fold_1_Ridge.json",
    "fold_1_RF.json",
    "fold_1_GB.json",
    "fold_1_XGB.json",
    "fold_1_LGBM.json"
}

ACTIVE_OUTER_FOLD = None


# ============================================================
# 2. VALIDATION UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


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


# ============================================================
# 3. RECOVERY MANIFEST
# ============================================================

def initialize_manifest():

    require(
        ORIGINAL_SOURCE.exists(),
        "Original optimization source missing."
    )

    require(
        CHECKPOINT_DIR.exists(),
        "Original checkpoint directory missing."
    )

    original_hash = sha256_file(
        ORIGINAL_SOURCE
    )

    recovery_hash = sha256_file(
        RECOVERY_SOURCE
    )

    if MANIFEST_PATH.exists():

        manifest = read_json(
            MANIFEST_PATH
        )

        require(
            manifest["Original_Source_SHA256"]
            == original_hash,
            "Original optimization source changed."
        )

        require(
            manifest["Recovery_Source_SHA256"]
            == recovery_hash,
            "Recovery script changed after initialization."
        )

        require(
            manifest["Minimum_Price_INR"]
            == MINIMUM_PRICE,
            "Recovery prediction policy changed."
        )

        print(
            "[PASS] Existing recovery manifest verified"
        )

    else:

        available = {
            path.name
            for path in CHECKPOINT_DIR.glob("*.json")
        }

        require(
            available == EXPECTED_INITIAL_CHECKPOINTS,
            (
                "Unexpected initial checkpoint inventory. "
                "Inspect checkpoints before recovery."
            )
        )

        initial_hashes = {
            name: sha256_file(
                CHECKPOINT_DIR / name
            )
            for name in sorted(
                EXPECTED_INITIAL_CHECKPOINTS
            )
        }

        manifest = {
            "Experiment": "E06-B-Recovery",

            "Original_Source_SHA256": (
                original_hash
            ),

            "Recovery_Source_SHA256": (
                recovery_hash
            ),

            "Minimum_Price_INR": (
                MINIMUM_PRICE
            ),

            "Eligible_Raw_Models": (
                sorted(RAW_ALIASES)
            ),

            "Initial_Checkpoint_Count": (
                len(initial_hashes)
            ),

            "Initial_Completed_Model_Fits": 15,

            "Initial_Checkpoint_SHA256": (
                initial_hashes
            ),

            "Original_Source_Modified": False,

            "Non_Finite_Predictions_Allowed": False,

            "Target_Values_Modified": False,

            "Reserved_Test_Dataset_Accessed": False
        }

        write_json(
            MANIFEST_PATH,
            manifest
        )

        print(
            "[PASS] Recovery manifest created"
        )

    verify_original_integrity(manifest)

    return manifest


def verify_original_integrity(manifest):

    require(
        sha256_file(ORIGINAL_SOURCE)
        == manifest["Original_Source_SHA256"],
        "Original source integrity failure."
    )

    for name, expected_hash in (
        manifest[
            "Initial_Checkpoint_SHA256"
        ].items()
    ):

        path = CHECKPOINT_DIR / name

        require(
            path.exists(),
            f"Original checkpoint missing: {name}"
        )

        require(
            sha256_file(path) == expected_hash,
            f"Original checkpoint changed: {name}"
        )


# ============================================================
# 4. VERIFY RAW OUTER OOF PREDICTIONS
# ============================================================

def verify_raw_outer_predictions():

    configurations = [
        (
            "gradient_boosting_raw_f5",
            "Gradient_Boosting_F5_raw_tuned"
        ),
        (
            "gradient_boosting_raw_f2",
            "Gradient_Boosting_F2_raw_tuned"
        )
    ]

    for directory, model_id in configurations:

        path = (
            ROOT
            / "reports"
            / "optimization"
            / directory
            / "optimized_oof_predictions.csv"
        )

        require(
            path.exists(),
            f"Missing raw OOF source: {path}"
        )

        frame = pd.read_csv(path)

        if "Model_ID" in frame.columns:

            frame = frame.loc[
                frame["Model_ID"] == model_id
            ].copy()

        require(
            len(frame) == 5540,
            f"Unexpected OOF record count: {model_id}"
        )

        predictions = frame[
            "Predicted_Price_INR"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(predictions).all(),
            f"Non-finite outer predictions: {model_id}"
        )

        require(
            (predictions > 0).all(),
            (
                f"Non-positive outer predictions: "
                f"{model_id}. Further review required."
            )
        )

        print(
            f"[PASS] {model_id}: "
            "all 5540 outer predictions positive"
        )


# ============================================================
# 5. CONTROLLED PREDICTION CORRECTION
# ============================================================

def recover_raw_predictions(
    predictions,
    alias,
    validation_positions
):

    values = np.asarray(
        predictions,
        dtype=float
    ).reshape(-1).copy()

    positions = np.asarray(
        validation_positions,
        dtype=int
    ).reshape(-1)

    require(
        len(values) == len(positions),
        "Recovery prediction alignment failure."
    )

    require(
        np.isfinite(values).all(),
        (
            f"Non-finite predictions detected: "
            f"{alias}"
        )
    )

    invalid = values <= 0

    invalid_count = int(
        invalid.sum()
    )

    # Logarithmic and other models must
    # retain their original validity requirements.

    if alias not in RAW_ALIASES:

        require(
            invalid_count == 0,
            (
                "Non-positive predictions detected "
                f"in non-raw model: {alias}"
            )
        )

        return values

    require(
        ACTIVE_OUTER_FOLD is not None,
        "Outer fold context unavailable."
    )

    corrections = []

    for local_index in np.flatnonzero(
        invalid
    ):

        corrections.append({
            "Training_Row_Index": int(
                positions[local_index]
            ),

            "Original_Prediction_INR": float(
                values[local_index]
            ),

            "Corrected_Prediction_INR": (
                MINIMUM_PRICE
            )
        })

    # Modify only finite non-positive
    # raw-target predictions.

    values[invalid] = MINIMUM_PRICE

    require(
        np.isfinite(values).all()
        and (values > 0).all(),
        "Prediction recovery failed."
    )

    split_hash = hashlib.sha256(
        json.dumps(
            positions.tolist(),
            separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()[:20]

    audit = {
        "Outer_Fold": int(
            ACTIVE_OUTER_FOLD
        ),

        "Alias": alias,

        "Split_ID": split_hash,

        "Validation_Records": len(values),

        "Corrected_Predictions": invalid_count,

        "Correction_Percentage": float(
            100 * invalid_count / len(values)
        ),

        "Minimum_Allowed_Price_INR": (
            MINIMUM_PRICE
        ),

        "Non_Finite_Predictions": 0,

        "All_Recovered_Predictions_Positive": True,

        "Validation_Row_Positions": (
            positions.tolist()
        ),

        "Corrections": corrections
    }

    audit_path = (
        AUDIT_DIR
        / (
            f"fold_{ACTIVE_OUTER_FOLD}_"
            f"{alias}_{split_hash}.json"
        )
    )

    write_json(
        audit_path,
        audit
    )

    if invalid_count:

        print(
            "[RECOVERY] "
            f"Outer fold {ACTIVE_OUTER_FOLD} | "
            f"{alias} | "
            f"{invalid_count} non-positive "
            "predictions replaced with INR 1"
        )

    return values


# ============================================================
# 6. PATCH THE FIT FUNCTION IN MEMORY
# ============================================================

def install_recovery():

    function_source = inspect.getsource(
        original.fit_inner_model
    )

    original_guard = (
        '    require(\n'
        '        np.isfinite(p).all()\n'
        '        and (p > 0).all(),\n'
        '        f"Invalid predictions: {alias}"\n'
        '    )'
    )

    require(
        function_source.count(
            original_guard
        ) == 1,
        (
            "Expected prediction validation block "
            "not found exactly once."
        )
    )

    replacement_guard = (
        '    p = recover_raw_predictions(\n'
        '        p,\n'
        '        alias,\n'
        '        validation_positions\n'
        '    )\n\n'
        + original_guard
    )

    patched_source = (
        function_source.replace(
            original_guard,
            replacement_guard,
            1
        )
    )

    original.__dict__[
        "recover_raw_predictions"
    ] = recover_raw_predictions

    exec(
        compile(
            patched_source,
            str(ORIGINAL_SOURCE),
            "exec"
        ),
        original.__dict__
    )

    print(
        "[PASS] Prediction recovery installed in memory"
    )

    # Track the outer fold without modifying
    # the original cross-validation implementation.

    original_crossfit = (
        original.crossfit_outer_model
    )

    @functools.wraps(original_crossfit)
    def tracked_crossfit(
        alias,
        outer_fold,
        *args,
        **kwargs
    ):

        global ACTIVE_OUTER_FOLD

        ACTIVE_OUTER_FOLD = int(
            outer_fold
        )

        try:

            return original_crossfit(
                alias,
                outer_fold,
                *args,
                **kwargs
            )

        finally:

            ACTIVE_OUTER_FOLD = None

    original.crossfit_outer_model = (
        tracked_crossfit
    )

    print(
        "[PASS] Outer fold audit tracking installed"
    )


# ============================================================
# 7. EXPORT RECOVERY AUDIT
# ============================================================

def export_recovery_audit():

    split_records = []

    correction_records = []

    for path in sorted(
        AUDIT_DIR.glob("*.json")
    ):

        audit = read_json(path)

        split_records.append({
            key: value
            for key, value in audit.items()
            if key not in {
                "Corrections",
                "Validation_Row_Positions"
            }
        })

        for correction in audit[
            "Corrections"
        ]:

            correction_records.append({
                "Outer_Fold": audit[
                    "Outer_Fold"
                ],

                "Alias": audit[
                    "Alias"
                ],

                "Split_ID": audit[
                    "Split_ID"
                ],

                **correction
            })

    split_frame = pd.DataFrame(
        split_records,
        columns=[
            "Outer_Fold",
            "Alias",
            "Split_ID",
            "Validation_Records",
            "Corrected_Predictions",
            "Correction_Percentage",
            "Minimum_Allowed_Price_INR",
            "Non_Finite_Predictions",
            "All_Recovered_Predictions_Positive"
        ]
    )

    correction_frame = pd.DataFrame(
        correction_records,
        columns=[
            "Outer_Fold",
            "Alias",
            "Split_ID",
            "Training_Row_Index",
            "Original_Prediction_INR",
            "Corrected_Prediction_INR"
        ]
    )

    split_frame.to_csv(
        REPORT_DIR
        / "prediction_recovery_split_audit.csv",
        index=False
    )

    correction_frame.to_csv(
        REPORT_DIR
        / "prediction_recovery_records.csv",
        index=False
    )

    return split_frame, correction_frame


# ============================================================
# 8. FINAL RECOVERY VALIDATION
# ============================================================

def validate_recovery(
    manifest,
    split_frame,
    correction_frame,
    completed
):

    verify_original_integrity(
        manifest
    )

    checkpoint_count = len(
        list(
            CHECKPOINT_DIR.glob("*.json")
        )
    )

    checks = [
        {
            "Test": "Original source unchanged",

            "Passed": True
        },
        {
            "Test": "Five original checkpoints unchanged",

            "Passed": True
        },
        {
            "Test": "Only raw-target models corrected",

            "Passed": (
                correction_frame["Alias"]
                .isin(RAW_ALIASES)
                .all()
            )
        },
        {
            "Test": "Only non-positive predictions corrected",

            "Passed": (
                correction_frame[
                    "Original_Prediction_INR"
                ] <= 0
            ).all()
        },
        {
            "Test": "Corrected predictions equal INR 1",

            "Passed": (
                correction_frame[
                    "Corrected_Prediction_INR"
                ] == MINIMUM_PRICE
            ).all()
        },
        {
            "Test": "Audit correction counts consistent",

            "Passed": (
                int(
                    split_frame[
                        "Corrected_Predictions"
                    ].sum()
                )
                == len(correction_frame)
            )
        }
    ]

    if completed:

        checks.extend([
            {
                "Test": "All 40 model checkpoints available",

                "Passed": checkpoint_count == 40
            },
            {
                "Test": "All 30 raw inner splits audited",

                "Passed": len(split_frame) == 30
            }
        ])

    validation = pd.DataFrame(
        checks
    )

    validation.to_csv(
        REPORT_DIR
        / "weighted_recovery_validation.csv",
        index=False
    )

    require(
        validation["Passed"].all(),
        "Weighted recovery validation failed."
    )

    summary = pd.DataFrame([
        (
            "Original Checkpoints Preserved",
            5
        ),
        (
            "Original Completed Model Fits Preserved",
            15
        ),
        (
            "Current Checkpoint Count",
            checkpoint_count
        ),
        (
            "Raw Inner Splits Audited",
            len(split_frame)
        ),
        (
            "Non-Positive Predictions Corrected",
            len(correction_frame)
        ),
        (
            "Minimum Replacement Price INR",
            MINIMUM_PRICE
        ),
        (
            "Original Source Modified",
            False
        ),
        (
            "Original Checkpoints Modified",
            False
        ),
        (
            "Outer OOF Predictions Modified",
            False
        ),
        (
            "Reserved Test Dataset Accessed",
            False
        ),
        (
            "Experiment Completed",
            completed
        ),
        (
            "Recovery Validation Tests Passed",
            int(
                validation["Passed"].sum()
            )
        )
    ], columns=[
        "Metric",
        "Value"
    ])

    summary.to_csv(
        REPORT_DIR
        / "weighted_recovery_summary.csv",
        index=False
    )

    print("\nRECOVERY SUMMARY")

    print(
        summary.to_string(
            index=False
        )
    )

    print("\nRECOVERY VALIDATION")

    print(
        validation.to_string(
            index=False
        )
    )


# ============================================================
# 9. MAIN RECOVERY EXECUTION
# ============================================================

def main():

    print("=" * 80)

    print(
        "INTELLIGENT USED CAR PRICE PREDICTION"
    )

    print(
        "PHASE 7.2B: WEIGHTED ENSEMBLE RECOVERY"
    )

    print("=" * 80)

    manifest = initialize_manifest()

    verify_raw_outer_predictions()

    install_recovery()

    completed = False

    original_arguments = sys.argv.copy()

    try:

        # Force the original experiment to resume.
        # Preserve its original source path.

        sys.argv = [
            str(ORIGINAL_SOURCE),
            "--resume"
        ]

        print(
            "\nResuming original optimization..."
        )

        original.main()

        completed = True

    finally:

        sys.argv = original_arguments

        split_frame, correction_frame = (
            export_recovery_audit()
        )

        validate_recovery(
            manifest,
            split_frame,
            correction_frame,
            completed
        )

    print("\n" + "=" * 80)

    print(
        "WEIGHTED ENSEMBLE RECOVERY COMPLETED"
    )

    print("=" * 80)

    print(
        "Original optimization source preserved."
    )

    print(
        "Original checkpoints preserved."
    )

    print(
        "Reserved test dataset remains untouched."
    )

    print(
        f"\nReports saved to:\n{REPORT_DIR}"
    )


if __name__ == "__main__":

    main()