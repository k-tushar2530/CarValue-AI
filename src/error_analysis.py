
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 5.4: ADVANCED PREDICTION ERROR ANALYSIS
# Level: MSc Data Science
# ==========================================================

import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from preprocessing_pipeline import load_training_data
from experiment_config import PROJECT_ROOT


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

REPORT_DIR = PROJECT_ROOT / "reports" / "error_analysis"
FIGURE_DIR = REPORT_DIR / "figures"

OOF_PATH = (
    PROJECT_ROOT
    / "reports"
    / "target_transformation"
    / "target_oof_predictions.csv"
)

SELECTED_MODELS = [
    ("Ridge", "F1", "raw"),
    ("Ridge", "F6", "raw"),
    ("Ridge", "F5", "log"),
    ("Ridge", "F6", "log"),
    ("Decision_Tree", "F2", "raw"),
    ("Decision_Tree", "F5", "log")
]

BEST_MODEL = "Ridge_F6_log"

MIN_GROUP_SIZE = 30
DPI = 300

PRICE_BINS = [
    0,
    200000,
    500000,
    1000000,
    2000000,
    np.inf
]

PRICE_LABELS = [
    "Below 2 Lakh",
    "2-5 Lakh",
    "5-10 Lakh",
    "10-20 Lakh",
    "20 Lakh and Above"
]

AGE_BINS = [
    -np.inf, 3, 6, 10, 15, np.inf
]

AGE_LABELS = [
    "0-3 Years",
    "4-6 Years",
    "7-10 Years",
    "11-15 Years",
    "Above 15 Years"
]


# ==========================================================
# 2. LOAD AND VALIDATE EXISTING OOF PREDICTIONS
# ==========================================================

def load_analysis_data(dataset):

    predictions = pd.read_csv(OOF_PATH)

    selected = []

    for model, configuration, target in SELECTED_MODELS:

        subset = predictions.loc[
            (predictions["Model"] == model)
            & (
                predictions["Feature_Configuration"]
                == configuration
            )
            & (predictions["Target_Mode"] == target)
        ].copy()

        assert len(subset) == len(dataset)

        subset = subset.sort_values(
            "Training_Row_Index"
        ).reset_index(drop=True)

        assert np.array_equal(
            subset["Training_Row_Index"].to_numpy(),
            np.arange(len(dataset))
        )

        assert np.array_equal(
            subset["Actual_Price_INR"].to_numpy(),
            dataset["selling_price"].to_numpy()
        )

        subset["Model_ID"] = (
            f"{model}_{configuration}_{target}"
        )

        selected.append(subset)

    data = pd.concat(selected, ignore_index=True)

    assert not data.duplicated([
        "Model_ID",
        "Training_Row_Index"
    ]).any()

    assert (
        data.groupby("Training_Row_Index")["Fold"]
        .nunique() == 1
    ).all()

    assert np.isfinite(
        data["Predicted_Price_INR"]
    ).all()

    assert (data["Actual_Price_INR"] > 0).all()

    metadata_columns = [
        "name",
        "brand",
        "brand_model",
        "year",
        "vehicle_age",
        "km_driven",
        "fuel",
        "transmission",
        "owner",
        "seller_type",
        "engine_cc",
        "max_power_bhp",
        "torque_nm"
    ]

    metadata = dataset[metadata_columns].copy()

    metadata.insert(
        0,
        "Training_Row_Index",
        np.arange(len(dataset))
    )

    # Prevent duplicate metadata column names.

    overlapping = [
        col for col in metadata_columns
        if col in data.columns
    ]

    data = data.drop(columns=overlapping)

    data = data.merge(
        metadata,
        on="Training_Row_Index",
        how="left",
        validate="many_to_one"
    )

    assert len(data) == (
        len(dataset) * len(SELECTED_MODELS)
    )

    return data


# ==========================================================
# 3. CALCULATE ERROR FEATURES
# ==========================================================

def add_error_features(data):

    data = data.copy()

    actual = data["Actual_Price_INR"]
    predicted = data["Predicted_Price_INR"]

    # Positive error means overprediction.
    # Negative error means underprediction.

    data["Signed_Error_INR"] = predicted - actual

    data["Residual_INR"] = actual - predicted

    data["Absolute_Error_INR"] = (
        data["Signed_Error_INR"].abs()
    )

    data["Squared_Error"] = (
        data["Signed_Error_INR"] ** 2
    )

    data["Percentage_Error"] = (
        data["Signed_Error_INR"] / actual * 100
    )

    data["Absolute_Percentage_Error"] = (
        data["Percentage_Error"].abs()
    )

    data["Prediction_Ratio"] = predicted / actual

    data["Price_Segment"] = pd.cut(
        actual,
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False
    )

    data["Age_Segment"] = pd.cut(
        data["vehicle_age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=True
    )

    data["Prediction_Direction"] = np.select(
        [
            data["Signed_Error_INR"] < 0,
            data["Signed_Error_INR"] > 0
        ],
        [
            "Underprediction",
            "Overprediction"
        ],
        default="Exact"
    )

    data["Within_10_Percent"] = (
        data["Absolute_Percentage_Error"] <= 10
    )

    data["Within_20_Percent"] = (
        data["Absolute_Percentage_Error"] <= 20
    )

    data["Within_30_Percent"] = (
        data["Absolute_Percentage_Error"] <= 30
    )

    data["Severe_Error"] = (
        data["Absolute_Percentage_Error"] > 50
    )

    assert np.isfinite(
        data["Absolute_Percentage_Error"]
    ).all()

    return data


# ==========================================================
# 4. ERROR METRIC FUNCTION
# ==========================================================

def calculate_error_metrics(group):

    signed = group["Signed_Error_INR"]
    absolute = group["Absolute_Error_INR"]
    percentage = group["Absolute_Percentage_Error"]

    return {

        "Records": len(group),

        "Mean_Actual_Price_INR":
            group["Actual_Price_INR"].mean(),

        "Mean_Predicted_Price_INR":
            group["Predicted_Price_INR"].mean(),

        "MAE_INR": absolute.mean(),

        "RMSE_INR":
            np.sqrt(group["Squared_Error"].mean()),

        "Median_AE_INR": absolute.median(),

        "MAPE_Percentage": percentage.mean(),

        "Median_APE_Percentage": percentage.median(),

        "Mean_Error_INR": signed.mean(),

        "Median_Error_INR": signed.median(),

        "Mean_Percentage_Error":
            group["Percentage_Error"].mean(),

        "Error_SD_INR": signed.std(ddof=1),

        "Residual_Skewness":
            group["Residual_INR"].skew(),

        "P90_Absolute_Error_INR":
            absolute.quantile(0.90),

        "P95_Absolute_Error_INR":
            absolute.quantile(0.95),

        "Underprediction_Percentage":
            (signed < 0).mean() * 100,

        "Overprediction_Percentage":
            (signed > 0).mean() * 100,

        "Within_10_Percent":
            group["Within_10_Percent"].mean() * 100,

        "Within_20_Percent":
            group["Within_20_Percent"].mean() * 100,

        "Within_30_Percent":
            group["Within_30_Percent"].mean() * 100,

        "Severe_Error_Percentage":
            group["Severe_Error"].mean() * 100,

        "Negative_Predictions":
            int((group["Predicted_Price_INR"] < 0).sum())

    }


# ==========================================================
# 5. OVERALL ERROR ANALYSIS
# ==========================================================

def create_overall_report(data):

    records = []

    for model, group in data.groupby("Model_ID"):

        records.append({
            "Model_ID": model,
            **calculate_error_metrics(group)
        })

    report = pd.DataFrame(records)

    report = report.sort_values(
        "MAE_INR"
    ).reset_index(drop=True)

    report.insert(
        0,
        "Rank",
        np.arange(1, len(report) + 1)
    )

    return report


# ==========================================================
# 6. SEGMENT-WISE ERROR ANALYSIS
# ==========================================================

def analyze_segments(data, column):

    records = []

    working = data.copy()

    working[column] = (
        working[column]
        .astype("string")
        .fillna("Unknown")
    )

    for (model, segment), group in working.groupby([
        "Model_ID",
        column
    ]):

        metrics = calculate_error_metrics(group)

        records.append({

            "Model_ID": model,

            "Segment": segment,

            "Sample_Reliability": (
                "Sufficient"
                if len(group) >= MIN_GROUP_SIZE
                else "Small Sample"
            ),

            **metrics

        })

    report = pd.DataFrame(records)

    return report.sort_values([
        "Model_ID",
        "Records"
    ], ascending=[True, False])


# ==========================================================
# 7. HETEROSCEDASTICITY DIAGNOSTICS
# ==========================================================

def analyze_heteroscedasticity(data):

    records = []

    for model, group in data.groupby("Model_ID"):

        predicted = group["Predicted_Price_INR"]
        absolute = group["Absolute_Error_INR"]
        actual = group["Actual_Price_INR"]

        predicted_rho, predicted_p = spearmanr(
            predicted,
            absolute
        )

        actual_rho, actual_p = spearmanr(
            actual,
            absolute
        )

        records.append({

            "Model_ID": model,

            "Records": len(group),

            "Predicted_Price_Absolute_Error_Rho":
                predicted_rho,

            "Predicted_Price_Nominal_P_Value":
                predicted_p,

            "Actual_Price_Absolute_Error_Rho":
                actual_rho,

            "Actual_Price_Nominal_P_Value":
                actual_p,

            "Diagnostic_Interpretation": (
                "Positive association"
                if predicted_rho > 0
                else "Negative association"
                if predicted_rho < 0
                else "No monotonic association"
            )

        })

    return pd.DataFrame(records)


# ==========================================================
# 8. PAIRED MODEL ERROR COMPARISON
# ==========================================================

def analyze_paired_errors(data):

    best = data.loc[
        data["Model_ID"] == BEST_MODEL
    ].set_index("Training_Row_Index").sort_index()

    records = []
    fold_records = []

    for model, group in data.groupby("Model_ID"):

        if model == BEST_MODEL:
            continue

        reference = group.set_index(
            "Training_Row_Index"
        ).sort_index()

        assert reference.index.equals(best.index)

        difference = (
            reference["Absolute_Error_INR"]
            - best["Absolute_Error_INR"]
        )

        fold_difference = difference.groupby(
            best["Fold"]
        ).mean()

        for fold, value in fold_difference.items():

            fold_records.append({

                "Reference_Model": model,

                "Candidate_Model": BEST_MODEL,

                "Fold": fold,

                "Mean_Absolute_Error_Reduction_INR":
                    value

            })

        records.append({

            "Reference_Model": model,

            "Candidate_Model": BEST_MODEL,

            "Paired_Records": len(difference),

            "Mean_AE_Reduction_INR":
                difference.mean(),

            "Median_AE_Reduction_INR":
                difference.median(),

            "Vehicles_Improved":
                int((difference > 0).sum()),

            "Vehicles_Worsened":
                int((difference < 0).sum()),

            "Vehicles_Unchanged":
                int((difference == 0).sum()),

            "Vehicles_Improved_Percentage":
                (difference > 0).mean() * 100,

            "Folds_Improved":
                int((fold_difference > 0).sum()),

            "SD_Fold_AE_Reduction_INR":
                fold_difference.std(ddof=1)

        })

    return (
        pd.DataFrame(records),
        pd.DataFrame(fold_records)
    )


# ==========================================================
# 9. LOG TARGET BIAS DIAGNOSTICS
# ==========================================================

def analyze_log_bias(data):

    log_data = data.loc[
        data["Target_Mode"] == "log"
    ].copy()

    assert (
        log_data["Predicted_Price_INR"] > 0
    ).all()

    log_data["Log_Residual"] = (
        np.log(log_data["Actual_Price_INR"])
        - np.log(log_data["Predicted_Price_INR"])
    )

    records = []

    for model, group in log_data.groupby("Model_ID"):

        residual = group["Log_Residual"]

        # Diagnostic only.
        # Do not apply these factors to the same OOF data.

        smearing_factor = np.exp(residual).mean()

        records.append({

            "Model_ID": model,

            "Records": len(group),

            "Mean_Log_Residual":
                residual.mean(),

            "Log_Residual_Variance":
                residual.var(ddof=1),

            "Log_Residual_SD":
                residual.std(ddof=1),

            "Diagnostic_Smearing_Factor":
                smearing_factor,

            "Normal_Error_Approximation_Factor":
                np.exp(residual.var(ddof=1) / 2),

            "Mean_Error_INR":
                group["Signed_Error_INR"].mean(),

            "Correction_Applied": False

        })

    return pd.DataFrame(records)


# ==========================================================
# 10. EXTREME PREDICTION ERROR ANALYSIS
# ==========================================================

def create_extreme_error_reports(data):

    best = data.loc[
        data["Model_ID"] == BEST_MODEL
    ].copy()

    columns = [

        "Training_Row_Index",
        "Fold",
        "name",
        "brand",
        "year",
        "vehicle_age",
        "km_driven",
        "fuel",
        "transmission",
        "Actual_Price_INR",
        "Predicted_Price_INR",
        "Signed_Error_INR",
        "Absolute_Error_INR",
        "Absolute_Percentage_Error",
        "Price_Segment"

    ]

    return {

        "largest_absolute_errors.csv":
            best.nlargest(
                50,
                "Absolute_Error_INR"
            )[columns],

        "largest_percentage_errors.csv":
            best.nlargest(
                50,
                "Absolute_Percentage_Error"
            )[columns],

        "largest_underpredictions.csv":
            best.nsmallest(
                50,
                "Signed_Error_INR"
            )[columns],

        "largest_overpredictions.csv":
            best.nlargest(
                50,
                "Signed_Error_INR"
            )[columns]

    }


# ==========================================================
# 11. FIGURE SAVING UTILITY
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
# 12. RESEARCH VISUALIZATIONS
# ==========================================================

def create_figures(data, overall, segments):

    best = data.loc[
        data["Model_ID"] == BEST_MODEL
    ].copy()

    # Figure 1: Overall MAE

    ordered = overall.sort_values("MAE_INR")

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        ordered["Model_ID"],
        ordered["MAE_INR"]
    )

    ax.invert_yaxis()
    ax.set_xlabel("OOF MAE (INR)")
    ax.set_title("Selected Model Error Comparison")

    save_figure(fig, "01_overall_mae.png")

    # Figure 2: Prediction bias

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        overall["Model_ID"],
        overall["Mean_Error_INR"]
    )

    ax.axvline(0, linestyle="--")
    ax.set_xlabel("Predicted minus actual price (INR)")
    ax.set_title("Mean Prediction Bias")

    save_figure(fig, "02_prediction_bias.png")

    # Figure 3: Actual versus predicted

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        best["Actual_Price_INR"],
        best["Predicted_Price_INR"],
        alpha=0.3,
        s=12
    )

    limit = max(
        best["Actual_Price_INR"].max(),
        best["Predicted_Price_INR"].max()
    )

    ax.plot([0, limit], [0, limit], linestyle="--")

    ax.set_xlabel("Actual price (INR)")
    ax.set_ylabel("Predicted price (INR)")
    ax.set_title("Actual versus Predicted: Ridge F6 Log")

    save_figure(fig, "03_actual_vs_predicted.png")

    # Figure 4: Residual distribution

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(best["Residual_INR"], bins=70)

    ax.axvline(0, linestyle="--")
    ax.set_xlabel("Actual minus predicted price (INR)")
    ax.set_ylabel("Frequency")
    ax.set_title("Residual Distribution")

    save_figure(fig, "04_residual_distribution.png")

    # Figure 5: Residual versus predicted price

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.scatter(
        best["Predicted_Price_INR"],
        best["Residual_INR"],
        alpha=0.3,
        s=12
    )

    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted price (INR)")
    ax.set_ylabel("Residual (INR)")
    ax.set_title("Residual versus Predicted Price")

    save_figure(fig, "05_residual_vs_predicted.png")

    # Figure 6: Absolute error versus price

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.scatter(
        best["Actual_Price_INR"],
        best["Absolute_Error_INR"],
        alpha=0.3,
        s=12
    )

    ax.set_xlabel("Actual price (INR)")
    ax.set_ylabel("Absolute error (INR)")
    ax.set_title("Error Magnitude across Vehicle Prices")

    save_figure(fig, "06_absolute_error_vs_price.png")

    # Figures 7-9: Price segment analysis

    price_data = segments["Price_Segment"]

    price_data = price_data.loc[
        price_data["Model_ID"] == BEST_MODEL
    ].set_index("Segment").reindex(PRICE_LABELS)

    for metric, label, filename in [

        (
            "MAE_INR",
            "MAE (INR)",
            "07_price_segment_mae.png"
        ),

        (
            "MAPE_Percentage",
            "MAPE (%)",
            "08_price_segment_mape.png"
        ),

        (
            "Mean_Error_INR",
            "Mean error (INR)",
            "09_price_segment_bias.png"
        )

    ]:

        fig, ax = plt.subplots(figsize=(11, 6))

        ax.bar(price_data.index, price_data[metric])

        ax.axhline(0, linestyle="--")
        ax.set_ylabel(label)
        ax.set_title(f"Price Segment Analysis: {label}")

        ax.tick_params(axis="x", rotation=20)

        save_figure(fig, filename)

    # Figures 10-14: Vehicle subgroup performance

    subgroup_settings = [

        ("brand", "10_brand_mae.png"),

        ("fuel", "11_fuel_mae.png"),

        ("Age_Segment", "12_age_segment_mae.png"),

        ("transmission", "13_transmission_mae.png"),

        ("owner", "14_owner_mae.png")

    ]

    for column, filename in subgroup_settings:

        subset = segments[column]

        subset = subset.loc[
            (subset["Model_ID"] == BEST_MODEL)
            & (subset["Records"] >= MIN_GROUP_SIZE)
        ].sort_values("MAE_INR")

        fig, ax = plt.subplots(figsize=(11, 7))

        if len(subset):

            ax.barh(
                subset["Segment"],
                subset["MAE_INR"]
            )

        else:

            ax.text(
                0.5,
                0.5,
                "No sufficiently large groups",
                transform=ax.transAxes,
                ha="center"
            )

        ax.set_xlabel("MAE (INR)")

        ax.set_title(
            f"Prediction Error by {column}"
            f" (n >= {MIN_GROUP_SIZE})"
        )

        save_figure(fig, filename)

    # Figure 15: Error tolerance comparison

    fig, ax = plt.subplots(figsize=(12, 7))

    positions = np.arange(len(overall))
    width = 0.25

    for i, tolerance in enumerate([10, 20, 30]):

        ax.bar(
            positions + (i - 1) * width,
            overall[f"Within_{tolerance}_Percent"],
            width,
            label=f"Within {tolerance}%"
        )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        overall["Model_ID"],
        rotation=25,
        ha="right"
    )

    ax.set_ylabel("Predictions within tolerance (%)")
    ax.set_title("Practical Prediction Error Tolerance")
    ax.legend()

    save_figure(fig, "15_error_tolerance.png")

    # Figure 16: Log residual distribution

    log_residual = (
        np.log(best["Actual_Price_INR"])
        - np.log(best["Predicted_Price_INR"])
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(log_residual, bins=60)

    ax.axvline(0, linestyle="--")
    ax.set_xlabel("Log actual minus log predicted")
    ax.set_ylabel("Frequency")
    ax.set_title("Log-Scale Residual Distribution")

    save_figure(fig, "16_log_residual_distribution.png")


# ==========================================================
# 13. INTEGRITY AND REPRODUCIBILITY CHECKS
# ==========================================================

def validate_analysis(dataset, data, overall, segments):

    tests = []

    def record(name, condition):

        passed = bool(condition)

        tests.append({
            "Test": name,
            "Passed": passed
        })

    record(
        "Expected prediction count",
        len(data) == len(dataset) * len(SELECTED_MODELS)
    )

    record(
        "Expected model count",
        len(overall) == len(SELECTED_MODELS)
    )

    record(
        "Unique model-row combinations",
        not data.duplicated([
            "Model_ID",
            "Training_Row_Index"
        ]).any()
    )

    record(
        "Residual sign consistency",
        np.allclose(
            data["Residual_INR"],
            -data["Signed_Error_INR"]
        )
    )

    record(
        "Finite absolute errors",
        np.isfinite(data["Absolute_Error_INR"]).all()
    )

    record(
        "Consistent fold assignments",
        (
            data.groupby("Training_Row_Index")["Fold"]
            .nunique() == 1
        ).all()
    )

    record(
        "Positive log predictions",
        (
            data.loc[
                data["Target_Mode"] == "log",
                "Predicted_Price_INR"
            ] > 0
        ).all()
    )

    # Reproduce previous pooled OOF MAE.

    previous = pd.read_csv(
        PROJECT_ROOT
        / "reports"
        / "target_transformation"
        / "target_model_comparison.csv"
    )

    previous["Model_ID"] = (
        previous["Model"]
        + "_"
        + previous["Feature_Configuration"]
        + "_"
        + previous["Target_Mode"]
    )

    reference = previous.set_index("Model_ID")

    for _, row in overall.iterrows():

        model = row["Model_ID"]

        record(
            f"OOF MAE reproduction: {model}",
            np.isclose(
                row["MAE_INR"],
                reference.loc[model, "OOF_MAE_INR"],
                rtol=1e-8,
                atol=1e-6
            )
        )

    # Every segment analysis must retain all rows.

    for column, report in segments.items():

        totals = report.groupby(
            "Model_ID"
        )["Records"].sum()

        record(
            f"Complete segment coverage: {column}",
            (totals == len(dataset)).all()
        )

    report = pd.DataFrame(tests)

    report.to_csv(
        REPORT_DIR / "error_analysis_validation.csv",
        index=False
    )

    assert report["Passed"].all(), (
        "One or more error analysis tests failed."
    )

    return report


# ==========================================================
# 14. MAIN EXECUTION
# ==========================================================

def main():

    start = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 5.4: ADVANCED ERROR ANALYSIS")
    print("=" * 75)

    dataset = load_training_data()

    original_dataset = dataset.copy(deep=True)

    data = load_analysis_data(dataset)

    data = add_error_features(data)

    print("\nTraining records:", len(dataset))
    print("OOF predictions loaded:", len(data))
    print("Reserved test dataset not loaded.")

    # A. Overall performance

    overall = create_overall_report(data)

    # B. Segment-wise analysis

    segment_columns = [

        "Price_Segment",
        "Age_Segment",
        "brand",
        "fuel",
        "transmission",
        "owner",
        "seller_type"

    ]

    segments = {}

    for column in segment_columns:

        segments[column] = analyze_segments(
            data,
            column
        )

    # C. Advanced diagnostics

    heteroscedasticity = (
        analyze_heteroscedasticity(data)
    )

    paired, paired_folds = (
        analyze_paired_errors(data)
    )

    log_bias = analyze_log_bias(data)

    extreme_reports = (
        create_extreme_error_reports(data)
    )

    # D. Validate integrity

    validation = validate_analysis(
        dataset,
        data,
        overall,
        segments
    )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    # E. Save reports

    reports = {

        "detailed_oof_error_records.csv":
            data,

        "overall_error_metrics.csv":
            overall,

        "heteroscedasticity_diagnostics.csv":
            heteroscedasticity,

        "paired_model_error_comparison.csv":
            paired,

        "paired_fold_error_comparison.csv":
            paired_folds,

        "log_target_bias_diagnostics.csv":
            log_bias

    }

    for column, report in segments.items():

        reports[
            f"{column.lower()}_error_analysis.csv"
        ] = report

    reports.update(extreme_reports)

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False
        )

    # F. Generate figures

    print("\nGenerating research figures...")

    create_figures(
        data,
        overall,
        segments
    )

    # G. Display overall results

    print("\nOVERALL ERROR METRICS")

    print(
        overall[[
            "Model_ID",
            "MAE_INR",
            "RMSE_INR",
            "MAPE_Percentage",
            "Mean_Error_INR",
            "Within_20_Percent"
        ]].round(4).to_string(index=False)
    )

    print("\nBEST MODEL PRICE SEGMENT ANALYSIS")

    price_report = segments["Price_Segment"]

    print(
        price_report.loc[
            price_report["Model_ID"] == BEST_MODEL,
            [
                "Segment",
                "Records",
                "MAE_INR",
                "MAPE_Percentage",
                "Mean_Error_INR"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nLOG TARGET BIAS DIAGNOSTICS")

    print(
        log_bias.round(4).to_string(index=False)
    )

    # H. Experiment summary

    best = overall.loc[
        overall["Model_ID"] == BEST_MODEL
    ].iloc[0]

    figure_count = len(
        list(FIGURE_DIR.glob("*.png"))
    )

    summary_values = {

        "Training Records": len(dataset),

        "Models Analyzed": len(overall),

        "OOF Predictions Analyzed": len(data),

        "Segment Analysis Categories":
            len(segment_columns),

        "Paired Model Comparisons": len(paired),

        "Paired Fold Comparisons": len(paired_folds),

        "Validation Tests Passed":
            int(validation["Passed"].sum()),

        "Best Model": BEST_MODEL,

        "Best OOF MAE INR": best["MAE_INR"],

        "Best OOF RMSE INR": best["RMSE_INR"],

        "Best MAPE Percentage":
            best["MAPE_Percentage"],

        "Best Mean Error INR":
            best["Mean_Error_INR"],

        "Best Median Absolute Error INR":
            best["Median_AE_INR"],

        "Best Within 10 Percent":
            best["Within_10_Percent"],

        "Best Within 20 Percent":
            best["Within_20_Percent"],

        "Best Within 30 Percent":
            best["Within_30_Percent"],

        "Best Severe Error Percentage":
            best["Severe_Error_Percentage"],

        "Best Underprediction Percentage":
            best["Underprediction_Percentage"],

        "Best Negative Predictions":
            best["Negative_Predictions"],

        "Research Figures Generated":
            figure_count,

        "Additional Models Trained": 0,

        "Bias Correction Applied": False,

        "Dataset Modified": False,

        "Reserved Test Dataset Accessed": False,

        "Production Model Saved": False,

        "Total Runtime Seconds":
            time.perf_counter() - start

    }

    summary = pd.DataFrame(
        list(summary_values.items()),
        columns=["Metric", "Value"]
    )

    summary.to_csv(
        REPORT_DIR / "error_analysis_summary.csv",
        index=False
    )

    print("\nERROR ANALYSIS SUMMARY")

    print(summary.to_string(index=False))

    print("\nReports saved to:", REPORT_DIR)
    print("Figures saved to:", FIGURE_DIR)

    print("\n" + "=" * 75)
    print("PHASE 5.4 COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nNEXT PHASE:")
    print("BASELINE RESEARCH FINDINGS")


if __name__ == "__main__":

    main()
