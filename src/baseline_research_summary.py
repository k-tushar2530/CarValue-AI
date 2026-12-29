
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 5.5: BASELINE RESEARCH CONSOLIDATION
# Level: MSc Data Science
# ==========================================================

import time
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment_config import PROJECT_ROOT
from preprocessing_pipeline import load_training_data


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

REPORTS = PROJECT_ROOT / "reports"

OUTPUT_DIR = REPORTS / "baseline_research"
FIGURE_DIR = OUTPUT_DIR / "figures"

BEST_MODEL_ID = "Ridge_F6_log"

DPI = 300

SOURCE_FILES = {

    "E01": REPORTS / "baseline"
    / "baseline_model_comparison.csv",

    "E02": REPORTS / "ablation"
    / "ablation_model_comparison.csv",

    "E03": REPORTS / "target_transformation"
    / "target_model_comparison.csv",

    "Errors": REPORTS / "error_analysis"
    / "overall_error_metrics.csv",

    "Price_Segments": REPORTS / "error_analysis"
    / "price_segment_error_analysis.csv",

    "Contributions": REPORTS / "ablation"
    / "feature_contribution_analysis.csv",

    "Target_Comparisons": REPORTS / "target_transformation"
    / "raw_vs_log_comparison.csv",

    "Paired_Errors": REPORTS / "error_analysis"
    / "paired_model_error_comparison.csv",

    "Log_Bias": REPORTS / "error_analysis"
    / "log_target_bias_diagnostics.csv",

    "Error_Validation": REPORTS / "error_analysis"
    / "error_analysis_validation.csv"

}


# ==========================================================
# 2. LOAD RESEARCH REPORTS
# ==========================================================

def load_reports():

    reports = {}

    for name, path in SOURCE_FILES.items():

        if not path.is_file():

            raise FileNotFoundError(
                f"Required research report missing: {path}"
            )

        reports[name] = pd.read_csv(path)

        print(
            f"Loaded {name}: "
            f"{reports[name].shape}"
        )

    return reports


# ==========================================================
# 3. CONSOLIDATE EXPERIMENT RESULTS
# ==========================================================

def consolidate_experiments(reports):

    frames = []

    for experiment in ["E01", "E02", "E03"]:

        frame = reports[experiment].copy()

        frame["Experiment"] = experiment

        if "Feature_Configuration" not in frame:

            frame["Feature_Configuration"] = "F1"

        if "Target_Mode" not in frame:

            frame["Target_Mode"] = "raw"

        columns = [

            "Experiment",
            "Model",
            "Feature_Configuration",
            "Target_Mode",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2",
            "Negative_Predictions"

        ]

        frames.append(frame[columns])

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    combined["Model_ID"] = (

        combined["Model"]
        + "_"
        + combined["Feature_Configuration"]
        + "_"
        + combined["Target_Mode"]

    )

    dummy = combined.loc[
        combined["Model"] == "Dummy_Median",
        "Mean_MAE_INR"
    ].iloc[0]

    combined["MAE_Improvement_vs_Dummy_Percentage"] = (

        (dummy - combined["Mean_MAE_INR"])
        / dummy * 100

    )

    combined = combined.sort_values(
        ["Mean_MAE_INR", "Experiment"]
    ).reset_index(drop=True)

    return combined


# ==========================================================
# 4. UNIQUE MODEL CONFIGURATION RANKING
# ==========================================================

def create_unique_ranking(combined):

    records = []

    metrics = [

        "Mean_MAE_INR",
        "Mean_RMSE_INR",
        "Mean_R2",
        "Negative_Predictions"

    ]

    for model_id, group in combined.groupby("Model_ID"):

        # Repeated configurations must reproduce
        # the same evaluation metrics.

        for metric in metrics:

            values = group[metric].to_numpy()

            assert np.allclose(
                values,
                values[0],
                rtol=1e-7,
                atol=1e-8
            ), (
                f"Inconsistent repeated results: "
                f"{model_id}, {metric}"
            )

        row = group.iloc[-1].to_dict()

        row["Experiments"] = ", ".join(
            sorted(group["Experiment"].unique())
        )

        row["Times_Evaluated"] = len(group)

        records.append(row)

    ranking = pd.DataFrame(records)

    ranking = ranking.sort_values(
        ["Mean_MAE_INR", "Mean_RMSE_INR"]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "Rank",
        np.arange(1, len(ranking) + 1)
    )

    return ranking


# ==========================================================
# 5. RESEARCH PERFORMANCE EVOLUTION
# ==========================================================

def create_performance_evolution(reports):

    baseline = reports["E01"]

    dummy = baseline.loc[
        baseline["Model"] == "Dummy_Median"
    ].iloc[0]

    linear = baseline.loc[
        baseline["Model"] == "Linear_Regression"
    ].iloc[0]

    best_e01 = baseline.loc[
        baseline["Mean_MAE_INR"].idxmin()
    ]

    best_e02 = reports["E02"].loc[
        reports["E02"]["Mean_MAE_INR"].idxmin()
    ]

    best_e03 = reports["E03"].loc[
        reports["E03"]["Mean_MAE_INR"].idxmin()
    ]

    stages = [

        ("Dummy benchmark", dummy),

        ("Linear Regression F1", linear),

        ("E01 best baseline", best_e01),

        ("E02 best feature configuration", best_e02),

        ("E03 best target configuration", best_e03)

    ]

    records = []

    previous_mae = None

    for stage, row in stages:

        mae = float(row["Mean_MAE_INR"])

        records.append({

            "Stage": stage,

            "Model": row["Model"],

            "Feature_Configuration":
                row.get("Feature_Configuration", "F1"),

            "Target_Mode":
                row.get("Target_Mode", "raw"),

            "Mean_MAE_INR": mae,

            "Mean_RMSE_INR":
                row["Mean_RMSE_INR"],

            "Mean_R2": row["Mean_R2"],

            "MAE_Improvement_vs_Dummy_Percentage": (

                (dummy["Mean_MAE_INR"] - mae)
                / dummy["Mean_MAE_INR"] * 100

            ),

            "MAE_Improvement_vs_Previous_Stage": (

                (previous_mae - mae)
                / previous_mae * 100

                if previous_mae is not None
                else 0.0

            )

        })

        previous_mae = mae

    return pd.DataFrame(records)


# ==========================================================
# 6. MODEL SHORTLIST
# ==========================================================

def create_model_shortlist(ranking, reports):

    candidates = {

        "Ridge_F6_log":
            "Current best overall MAE",

        "Ridge_F5_log":
            "Competitive model without full vehicle name",

        "Decision_Tree_F5_log":
            "Best observed decision tree configuration",

        "Decision_Tree_F2_raw":
            "Best raw-target decision tree",

        "Linear_Regression_F1_raw":
            "Traditional regression reference",

        "Dummy_Median_F1_raw":
            "Non-learning benchmark"

    }

    errors = reports["Errors"].set_index("Model_ID")

    records = []

    for model_id, reason in candidates.items():

        row = ranking.loc[
            ranking["Model_ID"] == model_id
        ]

        assert len(row) == 1

        row = row.iloc[0]

        record = {

            "Model_ID": model_id,

            "Model": row["Model"],

            "Feature_Configuration":
                row["Feature_Configuration"],

            "Target_Mode": row["Target_Mode"],

            "Mean_MAE_INR": row["Mean_MAE_INR"],

            "Mean_RMSE_INR": row["Mean_RMSE_INR"],

            "Mean_R2": row["Mean_R2"],

            "Negative_Predictions":
                row["Negative_Predictions"],

            "Selection_Reason": reason,

            "Selection_Status": "Research Candidate"

        }

        if model_id in errors.index:

            error = errors.loc[model_id]

            record["OOF_MAPE_Percentage"] = (
                error["MAPE_Percentage"]
            )

            record["Mean_Error_INR"] = (
                error["Mean_Error_INR"]
            )

            record["Within_20_Percent"] = (
                error["Within_20_Percent"]
            )

        records.append(record)

    return pd.DataFrame(records)


# ==========================================================
# 7. PRICE SEGMENT ERROR CONTRIBUTION
# ==========================================================

def analyze_error_concentration(reports):

    data = reports["Price_Segments"]

    data = data.loc[
        data["Model_ID"] == BEST_MODEL_ID
    ].copy()

    data["Total_Absolute_Error_INR"] = (

        data["Records"] * data["MAE_INR"]

    )

    data["Record_Share_Percentage"] = (

        data["Records"]
        / data["Records"].sum() * 100

    )

    data["Absolute_Error_Share_Percentage"] = (

        data["Total_Absolute_Error_INR"]
        / data["Total_Absolute_Error_INR"].sum()
        * 100

    )

    data["Error_Concentration_Ratio"] = (

        data["Absolute_Error_Share_Percentage"]
        / data["Record_Share_Percentage"]

    )

    return data


# ==========================================================
# 8. RESEARCH CONTRIBUTION EVIDENCE
# ==========================================================

def create_research_findings(reports, concentration):

    contribution = reports["Contributions"]

    target = reports["Target_Comparisons"]

    errors = reports["Errors"].set_index("Model_ID")

    best = errors.loc[BEST_MODEL_ID]

    def get_ablation(model, source, destination):

        result = contribution.loc[

            (contribution["Model"] == model)

            & (
                contribution["Source_Configuration"]
                == source
            )

            & (
                contribution["Destination_Configuration"]
                == destination
            )

        ]

        assert len(result) == 1

        return result.iloc[0]

    ridge_model = get_ablation(
        "Ridge", "F1", "F3"
    )

    tree_torque = get_ablation(
        "Decision_Tree", "F1", "F2"
    )

    ridge_combined = get_ablation(
        "Ridge", "F1", "F5"
    )

    ridge_name = get_ablation(
        "Ridge", "F5", "F6"
    )

    log_f6 = target.loc[

        (target["Model"] == "Ridge")

        & (
            target["Feature_Configuration"] == "F6"
        )

    ].iloc[0]

    premium = concentration.loc[
        concentration["Segment"] == "20 Lakh and Above"
    ].iloc[0]

    findings = [

        {

            "Finding_ID": "RF01",

            "Contribution":
                "Torque specification inclusion",

            "Evidence": (
                f"Decision Tree MAE improved by "
                f"{tree_torque['MAE_Improvement_Percentage']:.2f}%"
            ),

            "Source": "E02",

            "Interpretation":
                "Torque provides modest predictive value."

        },

        {

            "Finding_ID": "RF02",

            "Contribution":
                "Vehicle model extraction",

            "Evidence": (
                f"Ridge MAE improved by "
                f"{ridge_model['MAE_Improvement_Percentage']:.2f}%"
            ),

            "Source": "E02",

            "Interpretation":
                "Detailed model identity improves Ridge."

        },

        {

            "Finding_ID": "RF03",

            "Contribution":
                "Combined advanced features",

            "Evidence": (
                f"Ridge MAE improved by "
                f"{ridge_combined['MAE_Improvement_Percentage']:.2f}%"
            ),

            "Source": "E02",

            "Interpretation":
                "Feature effectiveness depends on algorithm."

        },

        {

            "Finding_ID": "RF04",

            "Contribution":
                "Full vehicle name information",

            "Evidence": (
                f"Additional Ridge MAE improvement of "
                f"{ridge_name['MAE_Improvement_Percentage']:.2f}%"
            ),

            "Source": "E02",

            "Interpretation":
                "Full name adds value under random CV."

        },

        {

            "Finding_ID": "RF05",

            "Contribution":
                "Logarithmic target transformation",

            "Evidence": (
                f"Ridge F6 MAE improved by "
                f"{log_f6['MAE_Improvement_Percentage']:.2f}%"
            ),

            "Source": "E03",

            "Interpretation":
                "Log target substantially improves Ridge."

        },

        {

            "Finding_ID": "RF06",

            "Contribution":
                "Economically valid predictions",

            "Evidence": (
                f"{int(target['Negative_Predictions_Eliminated'].sum())}"
                " negative prediction instances eliminated."
            ),

            "Source": "E03",

            "Interpretation":
                "Positive predictions achieved without clipping."

        },

        {

            "Finding_ID": "RF07",

            "Contribution":
                "Practical prediction reliability",

            "Evidence": (
                f"{best['Within_20_Percent']:.2f}% "
                "of predictions within 20% error."
            ),

            "Source": "Phase 5.4",

            "Interpretation":
                "Error tolerance complements R-squared."

        },

        {

            "Finding_ID": "RF08",

            "Contribution":
                "Premium segment error identification",

            "Evidence": (
                f"{premium['Record_Share_Percentage']:.2f}% "
                "of records contribute "
                f"{premium['Absolute_Error_Share_Percentage']:.2f}% "
                "of total absolute error."
            ),

            "Source": "Phase 5.4",

            "Interpretation":
                "High-price prediction remains challenging."

        },

        {

            "Finding_ID": "RF09",

            "Contribution":
                "Retransformation bias investigation",

            "Evidence": (
                f"Mean signed error: "
                f"{best['Mean_Error_INR']:.2f} INR"
            ),

            "Source": "Phase 5.4",

            "Interpretation":
                "Bias correction requires independent validation."

        }

    ]

    return pd.DataFrame(findings)


# ==========================================================
# 9. RESEARCH LIMITATIONS AND FUTURE WORK
# ==========================================================

def create_limitations():

    records = [

        (
            "RL01",
            "High-price segment imbalance",
            "Evaluate nonlinear ensemble models and segment errors."
        ),

        (
            "RL02",
            "Luxury vehicle underprediction",
            "Investigate flexible models and fold-safe calibration."
        ),

        (
            "RL03",
            "Unseen vehicle model generalization",
            "Perform grouped cross-validation by brand_model."
        ),

        (
            "RL04",
            "Logarithmic retransformation bias",
            "Evaluate correction using training-fold information."
        ),

        (
            "RL05",
            "Fixed model hyperparameters",
            "Perform training-only hyperparameter optimization."
        ),

        (
            "RL06",
            "Price-dependent prediction uncertainty",
            "Develop and validate prediction intervals."
        ),

        (
            "RL07",
            "Missing condition and service history",
            "Document unavailable explanatory variables."
        ),

        (
            "RL08",
            "Historical dataset and reference year",
            "Avoid claiming current-market valuation accuracy."
        ),

        (
            "RL09",
            "Physics correction contribution not isolated",
            "Perform corrected versus uncorrected feature ablation."
        ),

        (
            "RL10",
            "Model interpretability not yet established",
            "Apply explainable AI after model selection."
        ),

        (
            "RL11",
            "Final test performance unknown",
            "Evaluate only after freezing the final model."
        ),

        (
            "RL12",
            "Cross-validation dependence",
            "Treat paired improvements as descriptive evidence."
        )

    ]

    return pd.DataFrame(
        records,
        columns=[
            "Limitation_ID",
            "Limitation",
            "Planned_Investigation"
        ]
    )


# ==========================================================
# 10. ADVANCED MODEL BENCHMARK TARGETS
# ==========================================================

def create_benchmark_targets(ranking, reports, concentration):

    best = ranking.loc[
        ranking["Model_ID"] == BEST_MODEL_ID
    ].iloc[0]

    errors = reports["Errors"].set_index("Model_ID")

    error = errors.loc[BEST_MODEL_ID]

    premium = concentration.loc[
        concentration["Segment"] == "20 Lakh and Above"
    ].iloc[0]

    records = [

        (
            "Mean_CV_MAE_INR",
            best["Mean_MAE_INR"],
            "Lower",
            "Primary selection metric"
        ),

        (
            "Mean_CV_RMSE_INR",
            best["Mean_RMSE_INR"],
            "Lower",
            "Secondary metric"
        ),

        (
            "Mean_CV_R2",
            best["Mean_R2"],
            "Higher",
            "Secondary metric"
        ),

        (
            "OOF_RMSE_INR",
            error["RMSE_INR"],
            "Lower",
            "Pooled prediction error"
        ),

        (
            "OOF_MAPE_Percentage",
            error["MAPE_Percentage"],
            "Lower",
            "Relative prediction error"
        ),

        (
            "Absolute_Mean_Bias_INR",
            abs(error["Mean_Error_INR"]),
            "Lower",
            "Prediction bias diagnostic"
        ),

        (
            "Within_20_Percent",
            error["Within_20_Percent"],
            "Higher",
            "Practical reliability"
        ),

        (
            "Severe_Error_Percentage",
            error["Severe_Error_Percentage"],
            "Lower",
            "Absolute percentage error above 50%"
        ),

        (
            "Premium_Segment_MAE_INR",
            premium["MAE_INR"],
            "Lower",
            "Vehicles priced 20 lakh and above"
        ),

        (
            "Negative_Predictions",
            0,
            "Maintain Zero",
            "Economic validity"
        )

    ]

    return pd.DataFrame(
        records,
        columns=[
            "Metric",
            "Current_Benchmark",
            "Desired_Direction",
            "Purpose"
        ]
    )


# ==========================================================
# 11. PROPOSED ADVANCED MODEL EXPERIMENTS
# ==========================================================

def create_ensemble_plan():

    models = [

        ("Random_Forest", "Bagging"),

        ("Gradient_Boosting", "Boosting"),

        ("XGBoost", "Regularized Gradient Boosting"),

        ("LightGBM", "Histogram-based Gradient Boosting"),

        ("CatBoost", "Ordered Boosting")

    ]

    records = []

    for model, category in models:

        for configuration in ["F2", "F5", "F6"]:

            for target in ["raw", "log"]:

                records.append({

                    "Experiment": "E04",

                    "Model": model,

                    "Category": category,

                    "Feature_Configuration":
                        configuration,

                    "Target_Mode": target,

                    "CV_Folds": 5,

                    "Primary_Metric": "MAE_INR",

                    "Validation":
                        "Existing fixed random CV folds",

                    "Status": "Proposed"

                })

    return pd.DataFrame(records)


# ==========================================================
# 12. DATASET AND REPORT FINGERPRINTS
# ==========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def create_source_manifest():

    paths = dict(SOURCE_FILES)

    paths["Training_Dataset"] = (

        PROJECT_ROOT
        / "data"
        / "processed"
        / "train_physics_validated_features.csv"

    )

    paths["CV_Fold_Assignments"] = (

        REPORTS
        / "experiments"
        / "cv_fold_assignments.csv"

    )

    records = []

    for name, path in paths.items():

        assert path.is_file()

        records.append({

            "Source": name,

            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),

            "File_Size_Bytes": path.stat().st_size,

            "SHA256": sha256_file(path)

        })

    return pd.DataFrame(records)


# ==========================================================
# 13. RESEARCH FIGURES
# ==========================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close(fig)


def create_figures(
    evolution,
    shortlist,
    concentration
):

    # Figure 1: Research performance evolution

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        evolution["Stage"],
        evolution["Mean_MAE_INR"]
    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean CV MAE (INR)")

    ax.set_title(
        "Evolution of Baseline Model Performance"
    )

    save_figure(
        fig,
        "01_research_performance_evolution.png"
    )

    # Figure 2: R-squared evolution

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        evolution["Stage"],
        evolution["Mean_R2"]
    )

    ax.invert_yaxis()

    ax.axvline(0, linestyle="--")

    ax.set_xlabel("Mean CV R-squared")

    ax.set_title(
        "Evolution of Explained Price Variance"
    )

    save_figure(
        fig,
        "02_r2_performance_evolution.png"
    )

    # Figure 3: Shortlisted models

    ordered = shortlist.sort_values("Mean_MAE_INR")

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        ordered["Model_ID"],
        ordered["Mean_MAE_INR"]
    )

    ax.invert_yaxis()

    ax.set_xlabel("Mean CV MAE (INR)")

    ax.set_title("Shortlisted Research Benchmarks")

    save_figure(
        fig,
        "03_shortlisted_models.png"
    )

    # Figure 4: Error concentration

    labels = [

        "Below 2 Lakh",
        "2-5 Lakh",
        "5-10 Lakh",
        "10-20 Lakh",
        "20 Lakh and Above"

    ]

    segment = concentration.set_index(
        "Segment"
    ).reindex(labels)

    positions = np.arange(len(segment))

    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(

        positions - width / 2,

        segment["Record_Share_Percentage"],

        width,

        label="Dataset share"

    )

    ax.bar(

        positions + width / 2,

        segment["Absolute_Error_Share_Percentage"],

        width,

        label="Absolute error share"

    )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        labels,
        rotation=20
    )

    ax.set_ylabel("Percentage")

    ax.set_title(
        "Price Segment Error Concentration"
    )

    ax.legend()

    save_figure(
        fig,
        "04_price_segment_error_concentration.png"
    )


# ==========================================================
# 14. VALIDATE CONSOLIDATED RESEARCH
# ==========================================================

def validate_results(
    dataset,
    reports,
    combined,
    ranking,
    shortlist,
    concentration,
    ensemble_plan
):

    tests = []

    def record(name, condition):

        tests.append({

            "Test": name,

            "Passed": bool(condition)

        })

    record(
        "Training record count",
        len(dataset) == 5540
    )

    record(
        "E01 model results",
        len(reports["E01"]) == 6
    )

    record(
        "E02 model results",
        len(reports["E02"]) == 12
    )

    record(
        "E03 model results",
        len(reports["E03"]) == 12
    )

    record(
        "Combined experiment results",
        len(combined) == 30
    )

    record(
        "Unique configuration count",
        len(ranking) == 22
    )

    record(
        "Unique model identifiers",
        ranking["Model_ID"].is_unique
    )

    record(
        "Current best model reproduced",
        ranking.iloc[0]["Model_ID"] == BEST_MODEL_ID
    )

    record(
        "Shortlist size",
        len(shortlist) == 6
    )

    record(
        "Price segment record coverage",
        concentration["Records"].sum() == len(dataset)
    )

    record(
        "Price segment record shares",
        np.isclose(
            concentration["Record_Share_Percentage"].sum(),
            100
        )
    )

    record(
        "Price segment error shares",
        np.isclose(
            concentration["Absolute_Error_Share_Percentage"].sum(),
            100
        )
    )

    record(
        "Previous error validation passed",
        reports["Error_Validation"]["Passed"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all()
    )

    record(
        "Proposed ensemble combinations",
        len(ensemble_plan) == 30
    )

    record(
        "Finite benchmark MAE",
        np.isfinite(ranking["Mean_MAE_INR"]).all()
    )

    report = pd.DataFrame(tests)

    report.to_csv(

        OUTPUT_DIR / "research_validation.csv",

        index=False

    )

    assert report["Passed"].all(), (

        "Research consolidation validation failed."

    )

    return report


# ==========================================================
# 15. GENERATE MARKDOWN RESEARCH REPORT
# ==========================================================

def create_research_report(
    ranking,
    findings,
    limitations,
    concentration
):

    best = ranking.iloc[0]

    premium = concentration.loc[
        concentration["Segment"] == "20 Lakh and Above"
    ].iloc[0]

    lines = [

        "# Intelligent Used Car Price Prediction",

        "",

        "## Baseline Research Consolidation",

        "",

        "### Experimental methodology",

        "",

        "- Training records: 5,540",

        "- Validation: Fixed five-fold random CV",

        "- Primary metric: Mean MAE in INR",

        "- Reserved test dataset: Not evaluated",

        "",

        "### Current best research candidate",

        "",

        f"- Model: {best['Model']}",

        f"- Features: {best['Feature_Configuration']}",

        f"- Target: {best['Target_Mode']}",

        f"- Mean MAE: INR {best['Mean_MAE_INR']:,.2f}",

        f"- Mean RMSE: INR {best['Mean_RMSE_INR']:,.2f}",

        f"- Mean R2: {best['Mean_R2']:.4f}",

        "",

        "### Research findings",

        ""

    ]

    for _, row in findings.iterrows():

        lines.extend([

            f"#### {row['Finding_ID']}: "
            f"{row['Contribution']}",

            "",

            row["Evidence"],

            "",

            row["Interpretation"],

            ""

        ])

    lines.extend([

        "### Premium vehicle error concentration",

        "",

        f"Premium record share: "
        f"{premium['Record_Share_Percentage']:.2f}%.",

        "",

        f"Premium absolute error share: "
        f"{premium['Absolute_Error_Share_Percentage']:.2f}%.",

        "",

        "### Research limitations",

        ""

    ])

    for _, row in limitations.iterrows():

        lines.append(

            f"- **{row['Limitation']}**: "
            f"{row['Planned_Investigation']}"

        )

    lines.extend([

        "",

        "### Next research stage",

        "",

        "Evaluate advanced ensemble algorithms using "
        "the same fixed validation folds and compare "
        "their performance against the established "
        "Ridge F6 log-target benchmark.",

        "",

        "No final production model has been selected."

    ])

    path = OUTPUT_DIR / "BASELINE_RESEARCH_REPORT.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ==========================================================
# 16. MAIN EXECUTION
# ==========================================================

def main():

    start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)

    print("INTELLIGENT USED CAR PRICE PREDICTION")

    print("PHASE 5.5: BASELINE RESEARCH CONSOLIDATION")

    print("=" * 75)

    dataset = load_training_data()

    original = dataset.copy(deep=True)

    reports = load_reports()

    combined = consolidate_experiments(reports)

    ranking = create_unique_ranking(combined)

    evolution = create_performance_evolution(reports)

    shortlist = create_model_shortlist(
        ranking,
        reports
    )

    concentration = analyze_error_concentration(
        reports
    )

    findings = create_research_findings(
        reports,
        concentration
    )

    limitations = create_limitations()

    targets = create_benchmark_targets(
        ranking,
        reports,
        concentration
    )

    ensemble_plan = create_ensemble_plan()

    manifest = create_source_manifest()

    validation = validate_results(

        dataset,
        reports,
        combined,
        ranking,
        shortlist,
        concentration,
        ensemble_plan

    )

    pd.testing.assert_frame_equal(
        dataset,
        original
    )

    # Save consolidated research outputs.

    output_reports = {

        "combined_experiment_results.csv":
            combined,

        "unique_model_ranking.csv":
            ranking,

        "research_performance_evolution.csv":
            evolution,

        "shortlisted_models.csv":
            shortlist,

        "price_segment_error_concentration.csv":
            concentration,

        "research_contribution_evidence.csv":
            findings,

        "research_limitations.csv":
            limitations,

        "advanced_model_benchmark_targets.csv":
            targets,

        "proposed_ensemble_experiment_plan.csv":
            ensemble_plan,

        "research_source_manifest.csv":
            manifest

    }

    for filename, report in output_reports.items():

        report.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

    create_figures(
        evolution,
        shortlist,
        concentration
    )

    create_research_report(
        ranking,
        findings,
        limitations,
        concentration
    )

    best = ranking.iloc[0]

    # Save benchmark settings for later experiments.

    benchmark_settings = {

        "model_id": str(best["Model_ID"]),

        "model": str(best["Model"]),

        "feature_configuration":
            str(best["Feature_Configuration"]),

        "target_mode": str(best["Target_Mode"]),

        "mean_cv_mae_inr":
            float(best["Mean_MAE_INR"]),

        "mean_cv_rmse_inr":
            float(best["Mean_RMSE_INR"]),

        "mean_cv_r2":
            float(best["Mean_R2"]),

        "primary_metric": "MAE_INR",

        "selection_status": "Research benchmark",

        "final_model_selected": False,

        "reserved_test_accessed": False

    }

    with (
        OUTPUT_DIR / "baseline_benchmark_settings.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            benchmark_settings,
            file,
            indent=4
        )

    summary_values = {

        "Training Records": len(dataset),

        "Experiments Consolidated": 3,

        "Combined Experiment Results": len(combined),

        "Unique Model Configurations": len(ranking),

        "Shortlisted Models": len(shortlist),

        "Research Findings": len(findings),

        "Research Limitations": len(limitations),

        "Benchmark Targets": len(targets),

        "Proposed Ensemble Combinations":
            len(ensemble_plan),

        "Proposed Ensemble Model Fits":
            int(ensemble_plan["CV_Folds"].sum()),

        "Source Files Fingerprinted": len(manifest),

        "Validation Tests Passed":
            int(validation["Passed"].sum()),

        "Best Model": best["Model_ID"],

        "Best Mean MAE INR":
            best["Mean_MAE_INR"],

        "Best Mean RMSE INR":
            best["Mean_RMSE_INR"],

        "Best Mean R2":
            best["Mean_R2"],

        "MAE Improvement vs Dummy Percentage":
            best["MAE_Improvement_vs_Dummy_Percentage"],

        "Research Figures Generated":
            len(list(FIGURE_DIR.glob("*.png"))),

        "Additional Models Trained": 0,

        "Dataset Modified": False,

        "Reserved Test Dataset Accessed": False,

        "Final Model Selected": False,

        "Production Model Saved": False,

        "Total Runtime Seconds":
            time.perf_counter() - start

    }

    summary = pd.DataFrame(

        list(summary_values.items()),

        columns=["Metric", "Value"]

    )

    summary.to_csv(

        OUTPUT_DIR / "baseline_research_summary.csv",

        index=False

    )

    print("\nBASELINE RESEARCH SUMMARY")

    print(summary.to_string(index=False))

    print("\nSHORTLISTED MODELS")

    print(

        shortlist[[
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_R2"
        ]].round(4).to_string(index=False)

    )

    print("\nReports saved to:", OUTPUT_DIR)

    print("\n" + "=" * 75)

    print("PHASE 5.5 COMPLETED SUCCESSFULLY")

    print("PHASE 5: BASELINE MODEL DEVELOPMENT COMPLETED")

    print("=" * 75)

    print("\nNEXT PHASE:")

    print("ADVANCED ENSEMBLE MACHINE LEARNING MODELS")


if __name__ == "__main__":

    main()
