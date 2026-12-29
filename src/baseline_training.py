
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 5.1: BASELINE MACHINE LEARNING TRAINING
# Experiment: E01
# Level: MSc Data Science
# ==========================================================

import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing_pipeline import (
    load_training_data,
    prepare_xy
)

from experiment_config import (
    PROJECT_ROOT,
    EXPERIMENT_REPORT_DIR,
    get_baseline_models,
    build_experiment_pipeline,
    build_cv,
    CV_FOLDS
)


# ==========================================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================================

EXPERIMENT_ID = "E01"

FEATURE_CONFIGURATION = "F1"

TARGET_MODE = "raw"

BASELINE_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "baseline"
)

FIGURE_DIR = (
    BASELINE_REPORT_DIR / "figures"
)

DPI = 300


# ==========================================================
# 2. EVALUATION METRICS
# ==========================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    assert len(actual) == len(predicted)

    assert np.isfinite(actual).all()

    assert np.isfinite(predicted).all()

    assert (actual > 0).all()

    errors = predicted - actual

    return {

        "MAE_INR": mean_absolute_error(
            actual,
            predicted
        ),

        "RMSE_INR": np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        ),

        "R2": r2_score(
            actual,
            predicted
        ),

        "Median_AE_INR": np.median(
            np.abs(errors)
        ),

        "MAPE_Percentage": np.mean(
            np.abs(errors / actual)
        ) * 100,

        "Mean_Error_INR": np.mean(errors),

        "Negative_Predictions": int(
            (predicted < 0).sum()
        ),

        "Zero_Predictions": int(
            (predicted == 0).sum()
        )

    }


# ==========================================================
# 3. LOAD AND VERIFY FIXED CV SPLITS
# ==========================================================

def get_verified_cv_splits(X, y):

    assignment_path = (

        EXPERIMENT_REPORT_DIR

        / "cv_fold_assignments.csv"

    )

    assignments = pd.read_csv(
        assignment_path
    )

    assert len(assignments) == len(X)

    assert np.array_equal(

        assignments["Training_Row_Index"],

        np.arange(len(X))

    )

    assert set(
        assignments["Validation_Fold"]
    ) == set(
        range(1, CV_FOLDS + 1)
    )

    splits = []

    validation_counts = np.zeros(
        len(X),
        dtype=int
    )

    for fold in range(1, CV_FOLDS + 1):

        train_index = np.flatnonzero(

            assignments["Validation_Fold"]
            .to_numpy() != fold

        )

        validation_index = np.flatnonzero(

            assignments["Validation_Fold"]
            .to_numpy() == fold

        )

        assert not np.intersect1d(

            train_index,

            validation_index

        ).size

        validation_counts[
            validation_index
        ] += 1

        splits.append((

            train_index,

            validation_index

        ))

    assert np.all(
        validation_counts == 1
    )

    # Confirm the saved assignments agree
    # with the original experiment configuration.

    reference_splits = list(
        build_cv().split(X, y)
    )

    for saved, reference in zip(
        splits,
        reference_splits
    ):

        assert np.array_equal(
            saved[0],
            reference[0]
        )

        assert np.array_equal(
            saved[1],
            reference[1]
        )

    return splits


# ==========================================================
# 4. TRAIN AND EVALUATE ONE MODEL
# ==========================================================

def evaluate_model(

    model_name,

    model_definition,

    X,

    y,

    splits

):

    print("\n" + "=" * 75)

    print("TRAINING MODEL:", model_name)

    print("=" * 75)

    base_pipeline = build_experiment_pipeline(

        model_definition=model_definition,

        feature_configuration=FEATURE_CONFIGURATION,

        target_mode=TARGET_MODE

    )

    oof_predictions = np.full(

        len(X),

        np.nan,

        dtype=float

    )

    oof_folds = np.zeros(

        len(X),

        dtype=int

    )

    fold_records = []

    warning_records = []

    for fold, (
        train_index,
        validation_index
    ) in enumerate(splits, start=1):

        print(
            f"\nProcessing fold {fold}/{CV_FOLDS}"
        )

        X_train = X.iloc[train_index]

        y_train = y.iloc[train_index]

        X_validation = X.iloc[
            validation_index
        ]

        y_validation = y.iloc[
            validation_index
        ]

        # Every fold receives a fresh pipeline.

        pipeline = clone(base_pipeline)

        fit_start = time.perf_counter()

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            pipeline.fit(
                X_train,
                y_train
            )

        fit_time = (
            time.perf_counter() - fit_start
        )

        convergence_warnings = 0

        for warning in captured:

            is_convergence = issubclass(

                warning.category,

                ConvergenceWarning

            )

            convergence_warnings += int(
                is_convergence
            )

            warning_records.append({

                "Model": model_name,

                "Fold": fold,

                "Warning_Category":
                    warning.category.__name__,

                "Warning_Message":
                    str(warning.message)

            })

        # Validation predictions

        prediction_start = time.perf_counter()

        predictions = pipeline.predict(
            X_validation
        )

        prediction_time = (

            time.perf_counter()

            - prediction_start

        )

        assert np.isfinite(
            predictions
        ).all()

        # Training predictions for generalization
        # gap analysis.

        training_predictions = pipeline.predict(
            X_train
        )

        validation_metrics = calculate_metrics(

            y_validation,

            predictions

        )

        training_metrics = calculate_metrics(

            y_train,

            training_predictions

        )

        assert np.isnan(

            oof_predictions[
                validation_index
            ]

        ).all()

        oof_predictions[
            validation_index
        ] = predictions

        oof_folds[
            validation_index
        ] = fold

        encoded_features = len(

            pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()

        )

        record = {

            "Experiment": EXPERIMENT_ID,

            "Model": model_name,

            "Feature_Configuration":
                FEATURE_CONFIGURATION,

            "Target_Mode": TARGET_MODE,

            "Fold": fold,

            "Training_Records":
                len(train_index),

            "Validation_Records":
                len(validation_index),

            "Encoded_Features":
                encoded_features,

            **validation_metrics,

            "Training_MAE_INR":
                training_metrics["MAE_INR"],

            "Training_R2":
                training_metrics["R2"],

            "MAE_Generalization_Gap_INR": (

                validation_metrics["MAE_INR"]

                - training_metrics["MAE_INR"]

            ),

            "Fit_Time_Seconds":
                fit_time,

            "Prediction_Time_Seconds":
                prediction_time,

            "Convergence_Warnings":
                convergence_warnings

        }

        fold_records.append(record)

        print(

            "MAE: INR",

            round(
                validation_metrics["MAE_INR"],
                2
            )

        )

        print(

            "RMSE: INR",

            round(
                validation_metrics["RMSE_INR"],
                2
            )

        )

        print(

            "R2:",

            round(
                validation_metrics["R2"],
                4
            )

        )

        print(

            "Negative predictions:",

            validation_metrics[
                "Negative_Predictions"
            ]

        )

        print(

            "Fit time:",

            round(fit_time, 4),

            "seconds"

        )

        if convergence_warnings:

            print(

                "WARNING: Convergence warnings:",

                convergence_warnings

            )

    # Every record must have exactly one
    # out-of-fold prediction.

    assert np.isfinite(
        oof_predictions
    ).all()

    assert (oof_folds > 0).all()

    actual = y.to_numpy(dtype=float)

    oof_report = pd.DataFrame({

        "Training_Row_Index":
            np.arange(len(X)),

        "Model": model_name,

        "Fold": oof_folds,

        "Actual_Price_INR": actual,

        "Predicted_Price_INR":
            oof_predictions,

        "Residual_INR":
            actual - oof_predictions,

        "Absolute_Error_INR":
            np.abs(actual - oof_predictions),

        "Percentage_Error": (

            np.abs(actual - oof_predictions)

            / actual

        ) * 100

    })

    return (

        pd.DataFrame(fold_records),

        oof_report,

        warning_records

    )


# ==========================================================
# 5. AGGREGATE CROSS-VALIDATION RESULTS
# ==========================================================

def summarize_results(
    fold_results,
    oof_results
):

    records = []

    for model_name, group in (
        fold_results.groupby(
            "Model",
            sort=False
        )
    ):

        model_oof = oof_results.loc[

            oof_results["Model"] == model_name

        ]

        pooled_metrics = calculate_metrics(

            model_oof["Actual_Price_INR"],

            model_oof["Predicted_Price_INR"]

        )

        records.append({

            "Model": model_name,

            "Feature_Configuration":
                FEATURE_CONFIGURATION,

            "Target_Mode": TARGET_MODE,

            "CV_Folds": len(group),

            "Mean_MAE_INR":
                group["MAE_INR"].mean(),

            "SD_MAE_INR":
                group["MAE_INR"].std(ddof=1),

            "Mean_RMSE_INR":
                group["RMSE_INR"].mean(),

            "SD_RMSE_INR":
                group["RMSE_INR"].std(ddof=1),

            "Mean_R2":
                group["R2"].mean(),

            "SD_R2":
                group["R2"].std(ddof=1),

            "OOF_MAE_INR":
                pooled_metrics["MAE_INR"],

            "OOF_RMSE_INR":
                pooled_metrics["RMSE_INR"],

            "OOF_R2":
                pooled_metrics["R2"],

            "OOF_Median_AE_INR":
                pooled_metrics["Median_AE_INR"],

            "OOF_MAPE_Percentage":
                pooled_metrics["MAPE_Percentage"],

            "OOF_Mean_Error_INR":
                pooled_metrics["Mean_Error_INR"],

            "Mean_Training_MAE_INR":
                group["Training_MAE_INR"].mean(),

            "Mean_Training_R2":
                group["Training_R2"].mean(),

            "Mean_MAE_Gap_INR":
                group[
                    "MAE_Generalization_Gap_INR"
                ].mean(),

            "Negative_Predictions":
                pooled_metrics["Negative_Predictions"],

            "Negative_Prediction_Percentage": (

                pooled_metrics["Negative_Predictions"]

                / len(model_oof)

            ) * 100,

            "Zero_Predictions":
                pooled_metrics["Zero_Predictions"],

            "Mean_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].mean(),

            "Total_Fit_Time_Seconds":
                group["Fit_Time_Seconds"].sum(),

            "Mean_Prediction_Time_Seconds":
                group["Prediction_Time_Seconds"].mean(),

            "Convergence_Warnings":
                group["Convergence_Warnings"].sum()

        })

    summary = pd.DataFrame(records)

    summary = summary.sort_values(

        ["Mean_MAE_INR", "Mean_RMSE_INR", "Model"]

    ).reset_index(drop=True)

    summary.insert(

        0,

        "Rank",

        np.arange(1, len(summary) + 1)

    )

    dummy_mae = summary.loc[

        summary["Model"] == "Dummy_Median",

        "Mean_MAE_INR"

    ].iloc[0]

    summary["MAE_Improvement_vs_Dummy_Percentage"] = (

        (dummy_mae - summary["Mean_MAE_INR"])

        / dummy_mae

    ) * 100

    return summary


# ==========================================================
# 6. SAVE FIGURE UTILITY
# ==========================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR / filename,

        dpi=DPI,

        bbox_inches="tight"

    )

    plt.close(fig)


# ==========================================================
# 7. PERFORMANCE COMPARISON FIGURES
# ==========================================================

def create_comparison_figures(
    summary,
    fold_results,
    oof_results
):

    model_names = summary["Model"].str.replace(
        "_",
        " "
    )

    # ------------------------------------------------------
    # FIGURE 1: MAE comparison
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        model_names,

        summary["Mean_MAE_INR"],

        xerr=summary["SD_MAE_INR"],

        capsize=4

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean MAE (INR)")

    ax.set_title(
        "Baseline Model Comparison: MAE"
    )

    ax.grid(axis="x", alpha=0.25)

    save_figure(
        fig,
        "01_baseline_mae_comparison.png"
    )

    # ------------------------------------------------------
    # FIGURE 2: RMSE comparison
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        model_names,

        summary["Mean_RMSE_INR"],

        xerr=summary["SD_RMSE_INR"],

        capsize=4

    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean RMSE (INR)")

    ax.set_title(
        "Baseline Model Comparison: RMSE"
    )

    ax.grid(axis="x", alpha=0.25)

    save_figure(
        fig,
        "02_baseline_rmse_comparison.png"
    )

    # ------------------------------------------------------
    # FIGURE 3: R2 comparison
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        model_names,

        summary["Mean_R2"],

        xerr=summary["SD_R2"],

        capsize=4

    )

    ax.invert_yaxis()

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_xlabel("Mean R-squared")

    ax.set_title(
        "Baseline Model Comparison: R-squared"
    )

    ax.grid(axis="x", alpha=0.25)

    save_figure(
        fig,
        "03_baseline_r2_comparison.png"
    )

    # ------------------------------------------------------
    # FIGURE 4: Fold-level MAE stability
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 7))

    for model_name, group in (
        fold_results.groupby("Model")
    ):

        group = group.sort_values("Fold")

        ax.plot(

            group["Fold"],

            group["MAE_INR"],

            marker="o",

            label=model_name.replace("_", " ")

        )

    ax.set_xticks(
        range(1, CV_FOLDS + 1)
    )

    ax.set_xlabel("Cross-validation fold")

    ax.set_ylabel("MAE (INR)")

    ax.set_title(
        "Cross-validation Performance Stability"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "04_cv_fold_stability.png"
    )

    # ------------------------------------------------------
    # FIGURE 5: Training vs validation MAE
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 6))

    positions = np.arange(len(summary))

    width = 0.35

    ax.bar(

        positions - width / 2,

        summary["Mean_Training_MAE_INR"],

        width,

        label="Training MAE"

    )

    ax.bar(

        positions + width / 2,

        summary["Mean_MAE_INR"],

        width,

        label="Validation MAE"

    )

    ax.set_xticks(positions)

    ax.set_xticklabels(

        model_names,

        rotation=25,

        ha="right"

    )

    ax.set_ylabel("MAE (INR)")

    ax.set_title(
        "Training and Validation Error Comparison"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        "05_training_validation_gap.png"
    )

    # ------------------------------------------------------
    # FIGURE 6: Negative predictions
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        model_names,

        summary[
            "Negative_Prediction_Percentage"
        ]

    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Negative predictions (%)"
    )

    ax.set_title(
        "Economically Invalid Price Predictions"
    )

    ax.grid(axis="x", alpha=0.25)

    save_figure(
        fig,
        "06_negative_predictions.png"
    )

    # ------------------------------------------------------
    # FIGURE 7: Computational efficiency
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        model_names,

        summary["Mean_Fit_Time_Seconds"]

    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Mean pipeline fit time (seconds)"
    )

    ax.set_title(
        "Baseline Model Computational Efficiency"
    )

    ax.grid(axis="x", alpha=0.25)

    save_figure(
        fig,
        "07_training_time_comparison.png"
    )

    # ------------------------------------------------------
    # FIGURE 8: Improvement over dummy benchmark
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(

        model_names,

        summary[
            "MAE_Improvement_vs_Dummy_Percentage"
        ]

    )

    ax.invert_yaxis()

    ax.axvline(
        0,
        linestyle="--"
    )

    ax.set_xlabel(
        "MAE improvement over dummy (%)"
    )

    ax.set_title(
        "Improvement over Median Price Benchmark"
    )

    ax.grid(axis="x", alpha=0.25)

    save_figure(
        fig,
        "08_improvement_over_dummy.png"
    )

    # ------------------------------------------------------
    # FIGURES 9-14: Actual vs predicted prices
    # ------------------------------------------------------

    for number, model_name in enumerate(

        summary["Model"],

        start=9

    ):

        data = oof_results.loc[

            oof_results["Model"] == model_name

        ]

        actual = data["Actual_Price_INR"]

        predicted = data["Predicted_Price_INR"]

        lower = min(

            actual.min(),

            predicted.min()

        )

        upper = max(

            actual.max(),

            predicted.max()

        )

        fig, ax = plt.subplots(
            figsize=(8, 7)
        )

        ax.scatter(

            actual,

            predicted,

            alpha=0.35,

            s=12

        )

        ax.plot(

            [lower, upper],

            [lower, upper],

            linestyle="--",

            label="Perfect prediction"

        )

        ax.set_xlabel("Actual price (INR)")

        ax.set_ylabel("Predicted price (INR)")

        ax.set_title(

            "Actual vs Predicted: "

            + model_name.replace("_", " ")

        )

        ax.legend()

        ax.grid(alpha=0.20)

        save_figure(

            fig,

            f"{number:02d}_{model_name}_predictions.png"

        )


# ==========================================================
# 8. VALIDATE EXPERIMENT OUTPUTS
# ==========================================================

def validate_experiment(

    dataset,

    models,

    fold_results,

    oof_results,

    summary

):

    expected_fits = (
        len(models) * CV_FOLDS
    )

    expected_predictions = (
        len(models) * len(dataset)
    )

    assert len(fold_results) == expected_fits

    assert len(oof_results) == expected_predictions

    assert len(summary) == len(models)

    assert not oof_results.duplicated(

        subset=[
            "Model",
            "Training_Row_Index"
        ]

    ).any()

    for model_name, group in (

        oof_results.groupby("Model")

    ):

        assert len(group) == len(dataset)

        assert np.array_equal(

            np.sort(
                group["Training_Row_Index"]
            ),

            np.arange(len(dataset))

        )

        ordered = group.sort_values(
            "Training_Row_Index"
        )

        assert np.array_equal(

            ordered["Actual_Price_INR"],

            dataset["selling_price"].to_numpy()

        )

    assert np.isfinite(

        oof_results["Predicted_Price_INR"]

    ).all()

    assert np.isfinite(

        summary[[
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2"
        ]]

    ).all().all()

    assert np.allclose(

        summary["Mean_MAE_INR"],

        summary["OOF_MAE_INR"]

    )

    # Mean fold MAE equals pooled OOF MAE
    # because all five validation folds
    # contain exactly 1,108 records.

    print("\nAll experiment validation checks passed.")


# ==========================================================
# 9. MAIN EXECUTION
# ==========================================================

def main():

    BASELINE_REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    FIGURE_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    experiment_start = time.perf_counter()

    print("=" * 75)

    print("PHASE 5.1: BASELINE MODEL TRAINING")

    print("EXPERIMENT E01")

    print("=" * 75)

    # ------------------------------------------------------
    # A. Load training dataset
    # ------------------------------------------------------

    dataset = load_training_data()

    original_dataset = dataset.copy(
        deep=True
    )

    X, y = prepare_xy(

        dataset,

        FEATURE_CONFIGURATION

    )

    print("\nTraining dataset:", dataset.shape)

    print("Predictor matrix:", X.shape)

    print("Target vector:", y.shape)

    print("Feature configuration:", FEATURE_CONFIGURATION)

    print("Target mode:", TARGET_MODE)

    print("Reserved test dataset not loaded.")

    # ------------------------------------------------------
    # B. Fixed cross-validation splits
    # ------------------------------------------------------

    splits = get_verified_cv_splits(
        X,
        y
    )

    print("\nCross-validation splits verified.")

    for fold, (
        train_index,
        validation_index
    ) in enumerate(splits, start=1):

        print(

            f"Fold {fold}: "

            f"{len(train_index)} training, "

            f"{len(validation_index)} validation"

        )

    # ------------------------------------------------------
    # C. Model registry
    # ------------------------------------------------------

    models = get_baseline_models()

    all_fold_results = []

    all_oof_results = []

    all_warnings = []

    # ------------------------------------------------------
    # D. Model training
    # ------------------------------------------------------

    for model_name, model_definition in (
        models.items()
    ):

        fold_report, oof_report, model_warnings = (

            evaluate_model(

                model_name,

                model_definition,

                X,

                y,

                splits

            )

        )

        all_fold_results.append(
            fold_report
        )

        all_oof_results.append(
            oof_report
        )

        all_warnings.extend(
            model_warnings
        )

    fold_results = pd.concat(

        all_fold_results,

        ignore_index=True

    )

    oof_results = pd.concat(

        all_oof_results,

        ignore_index=True

    )

    # ------------------------------------------------------
    # E. Aggregate performance
    # ------------------------------------------------------

    summary = summarize_results(

        fold_results,

        oof_results

    )

    validate_experiment(

        dataset,

        models,

        fold_results,

        oof_results,

        summary

    )

    pd.testing.assert_frame_equal(

        dataset,

        original_dataset

    )

    # ------------------------------------------------------
    # F. Save CSV reports
    # ------------------------------------------------------

    fold_results.to_csv(

        BASELINE_REPORT_DIR

        / "baseline_fold_results.csv",

        index=False

    )

    oof_results.to_csv(

        BASELINE_REPORT_DIR

        / "baseline_oof_predictions.csv",

        index=False

    )

    summary.to_csv(

        BASELINE_REPORT_DIR

        / "baseline_model_comparison.csv",

        index=False

    )

    warning_report = pd.DataFrame(

        all_warnings,

        columns=[

            "Model",

            "Fold",

            "Warning_Category",

            "Warning_Message"

        ]

    )

    warning_report.to_csv(

        BASELINE_REPORT_DIR

        / "baseline_training_warnings.csv",

        index=False

    )

    # ------------------------------------------------------
    # G. Generate research figures
    # ------------------------------------------------------

    print("\nGenerating performance figures...")

    create_comparison_figures(

        summary,

        fold_results,

        oof_results

    )

    # ------------------------------------------------------
    # H. Display model ranking
    # ------------------------------------------------------

    display_columns = [

        "Rank",

        "Model",

        "Mean_MAE_INR",

        "Mean_RMSE_INR",

        "Mean_R2",

        "Negative_Predictions",

        "MAE_Improvement_vs_Dummy_Percentage"

    ]

    print("\n" + "=" * 75)

    print("BASELINE MODEL PERFORMANCE RANKING")

    print("=" * 75)

    print(

        summary[display_columns]

        .round(4)

        .to_string(index=False)

    )

    best_model = summary.iloc[0]

    elapsed = (

        time.perf_counter()

        - experiment_start

    )

    # ------------------------------------------------------
    # I. Experiment summary
    # ------------------------------------------------------

    experiment_summary = pd.DataFrame({

        "Metric": [

            "Experiment",

            "Feature Configuration",

            "Target Mode",

            "Training Records",

            "Input Features",

            "Models Evaluated",

            "Cross Validation Folds",

            "Total Model Fits",

            "Total OOF Predictions",

            "Best Baseline by Mean MAE",

            "Best Mean MAE INR",

            "Best Model Mean RMSE INR",

            "Best Model Mean R2",

            "Best Model Negative Predictions",

            "Convergence Warnings",

            "Expected Figures Generated",

            "Dataset Modified",

            "Reserved Test Dataset Accessed",

            "Production Model Saved",

            "Total Runtime Seconds"

        ],

        "Value": [

            EXPERIMENT_ID,

            FEATURE_CONFIGURATION,

            TARGET_MODE,

            len(dataset),

            X.shape[1],

            len(models),

            CV_FOLDS,

            len(fold_results),

            len(oof_results),

            best_model["Model"],

            best_model["Mean_MAE_INR"],

            best_model["Mean_RMSE_INR"],

            best_model["Mean_R2"],

            best_model["Negative_Predictions"],

            summary["Convergence_Warnings"].sum(),

            8 + len(models),

            False,

            False,

            False,

            elapsed

        ]

    })

    experiment_summary.to_csv(

        BASELINE_REPORT_DIR

        / "baseline_experiment_summary.csv",

        index=False

    )

    print("\nBASELINE EXPERIMENT SUMMARY")

    print(

        experiment_summary

        .to_string(index=False)

    )

    print("\nReports saved to:")

    print(BASELINE_REPORT_DIR)

    print("\nFigures saved to:")

    print(FIGURE_DIR)

    print("\nNo reserved test evaluation performed.")

    print("No final production model saved.")

    print("Original training dataset preserved.")

    print("\n" + "=" * 75)

    print("PHASE 5.1 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print("\nNEXT PHASE:")

    print("FEATURE CONFIGURATION ABLATION STUDY")


if __name__ == "__main__":

    main()
