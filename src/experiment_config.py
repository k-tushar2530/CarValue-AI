
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 4.6: EXPERIMENT DESIGN
# Level: MSc Data Science
# ==========================================================

import json
import platform
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, GroupKFold

from preprocessing_pipeline import (
    FEATURE_CONFIGURATIONS,
    build_model_pipeline,
    load_training_data,
    prepare_xy
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPERIMENT_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "experiments"
)

MODEL_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
CV_FOLDS = 5
N_JOBS = 1

DEFAULT_FEATURE_CONFIGURATION = "F5"

RARE_CATEGORY_MIN_FREQUENCY = 5

PRIMARY_METRIC = "MAE_INR"

TARGET_MODES = ["raw", "log"]

SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}


# ==========================================================
# 2. CROSS-VALIDATION CONFIGURATION
# ==========================================================

def build_cv():

    return KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


def build_grouped_cv():

    return GroupKFold(
        n_splits=CV_FOLDS
    )


# ==========================================================
# 3. BASELINE MODEL REGISTRY
# ==========================================================

def get_baseline_models():

    return {

        "Dummy_Median": {

            "estimator": DummyRegressor(
                strategy="median"
            ),

            "scale": False,

            "category": "Benchmark"

        },

        "Linear_Regression": {

            "estimator": LinearRegression(),

            "scale": True,

            "category": "Traditional"

        },

        "Ridge": {

            "estimator": Ridge(
                alpha=10.0,
                solver="lsqr"
            ),

            "scale": True,

            "category": "Regularized"

        },

        "Lasso": {

            "estimator": Lasso(
                alpha=1000.0,
                max_iter=20000,
                random_state=RANDOM_STATE
            ),

            "scale": True,

            "category": "Regularized"

        },

        "Elastic_Net": {

            "estimator": ElasticNet(
                alpha=1000.0,
                l1_ratio=0.999,
                max_iter=20000,
                random_state=RANDOM_STATE
            ),

            "scale": True,

            "category": "Regularized"

        },

        "Decision_Tree": {

            "estimator": DecisionTreeRegressor(
                max_depth=12,
                min_samples_leaf=5,
                random_state=RANDOM_STATE
            ),

            "scale": False,

            "category": "Nonlinear"

        }

    }


# ==========================================================
# 4. ENSEMBLE MODEL REGISTRY
# ==========================================================

def get_ensemble_models():

    return {

        "Random_Forest": {

            "estimator": RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS
            ),

            "scale": False,

            "category": "Bagging"

        },

        "Gradient_Boosting": {

            "estimator": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE
            ),

            "scale": False,

            "category": "Boosting"

        }

    }


# ==========================================================
# 5. TARGET TRANSFORMATION
# ==========================================================

def configure_target(estimator, target_mode="raw"):

    estimator = clone(estimator)

    if target_mode == "raw":

        return estimator

    if target_mode == "log":

        return TransformedTargetRegressor(
            regressor=estimator,
            func=np.log,
            inverse_func=np.exp,
            check_inverse=True
        )

    raise ValueError(
        f"Unsupported target mode: {target_mode}"
    )


# ==========================================================
# 6. COMPLETE EXPERIMENT PIPELINE
# ==========================================================

def build_experiment_pipeline(

    model_definition,

    feature_configuration="F5",

    target_mode="raw",

    min_frequency=RARE_CATEGORY_MIN_FREQUENCY

):

    estimator = configure_target(

        model_definition["estimator"],

        target_mode

    )

    return build_model_pipeline(

        estimator=estimator,

        configuration=feature_configuration,

        scale=model_definition["scale"],

        min_frequency=min_frequency

    )


# ==========================================================
# 7. RESEARCH EXPERIMENT PLAN
# ==========================================================

def get_experiment_plan():

    records = [

        {
            "Experiment": "E01",
            "Name": "Baseline model comparison",
            "Models": "Dummy, Linear, Ridge, Lasso, Elastic Net, Tree",
            "Features": "F1",
            "Target": "raw",
            "Validation": "5-fold random CV",
            "Research_Question": "RQ1"
        },

        {
            "Experiment": "E02",
            "Name": "Feature configuration ablation",
            "Models": "Ridge, Decision Tree",
            "Features": "F1-F6",
            "Target": "raw",
            "Validation": "5-fold random CV",
            "Research_Question": "RQ2, RQ3, RQ4"
        },

        {
            "Experiment": "E03",
            "Name": "Target transformation comparison",
            "Models": "Ridge, Decision Tree",
            "Features": "F1, F5",
            "Target": "raw, log",
            "Validation": "5-fold random CV",
            "Research_Question": "RQ5"
        },

        {
            "Experiment": "E04",
            "Name": "Advanced ensemble comparison",
            "Models": "Random Forest, GBR, XGBoost, LightGBM, CatBoost",
            "Features": "Selected configurations",
            "Target": "raw, log",
            "Validation": "5-fold random CV",
            "Research_Question": "RQ6"
        },

        {
            "Experiment": "E05",
            "Name": "Hyperparameter optimization",
            "Models": "Shortlisted models",
            "Features": "Selected configurations",
            "Target": "Selected target mode",
            "Validation": "Training-only CV",
            "Research_Question": "RQ1, RQ6"
        },

        {
            "Experiment": "E06",
            "Name": "Unseen vehicle model robustness",
            "Models": "Shortlisted models",
            "Features": "Selected configurations",
            "Target": "Selected target mode",
            "Validation": "5-fold grouped CV by brand_model",
            "Research_Question": "RQ7"
        },

        {
            "Experiment": "E07",
            "Name": "Physics correction ablation",
            "Models": "Selected torque-aware models",
            "Features": "Identical corrected and uncorrected features",
            "Target": "Identical target mode",
            "Validation": "Identical 5-fold splits",
            "Research_Question": "RQ9"
        },

        {
            "Experiment": "E08",
            "Name": "Final model evaluation",
            "Models": "Frozen final model configurations",
            "Features": "Selected configurations",
            "Target": "Selected target mode",
            "Validation": "Reserved test set",
            "Research_Question": "RQ1, RQ6"
        },

        {
            "Experiment": "E09",
            "Name": "Explainable AI",
            "Models": "Final model",
            "Features": "Selected configurations",
            "Target": "Selected target mode",
            "Validation": "Post-selection explanation",
            "Research_Question": "RQ8"
        }

    ]

    return pd.DataFrame(records)


# ==========================================================
# 8. SOFTWARE ENVIRONMENT AUDIT
# ==========================================================

def get_environment_report():

    packages = [

        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "joblib",
        "xgboost",
        "lightgbm",
        "catboost",
        "shap",
        "streamlit"

    ]

    records = [

        {
            "Component": "Python",
            "Version": sys.version.split()[0],
            "Status": "Available"
        },

        {
            "Component": "Operating System",
            "Version": platform.platform(),
            "Status": "Available"
        }

    ]

    for package in packages:

        try:

            package_version = version(package)

            status = "Installed"

        except PackageNotFoundError:

            package_version = "Not installed"

            status = "Pending"

        records.append({

            "Component": package,

            "Version": package_version,

            "Status": status

        })

    return pd.DataFrame(records)


# ==========================================================
# 9. MODEL REGISTRY REPORT
# ==========================================================

def get_model_registry_report():

    models = {

        **get_baseline_models(),

        **get_ensemble_models()

    }

    records = []

    for name, definition in models.items():

        records.append({

            "Model": name,

            "Category": definition["category"],

            "Scaling": definition["scale"],

            "Status": "Configured",

            "Parameters": json.dumps(

                definition["estimator"].get_params(),

                default=str

            )

        })

    for name in [

        "XGBoost",

        "LightGBM",

        "CatBoost"

    ]:

        records.append({

            "Model": name,

            "Category": "Advanced Boosting",

            "Scaling": False,

            "Status": "Planned",

            "Parameters": "To be configured"

        })

    return pd.DataFrame(records)


# ==========================================================
# 10. REPRODUCIBLE CROSS-VALIDATION ASSIGNMENTS
# ==========================================================

def generate_fold_assignments(dataset):

    X, y = prepare_xy(dataset, "F5")

    fold_assignments = np.zeros(
        len(dataset),
        dtype=int
    )

    cv = build_cv()

    for fold, (train_idx, val_idx) in enumerate(

        cv.split(X, y),

        start=1

    ):

        assert not np.intersect1d(
            train_idx,
            val_idx
        ).size

        assert (fold_assignments[val_idx] == 0).all()

        fold_assignments[val_idx] = fold

    assert (fold_assignments > 0).all()

    report = pd.DataFrame({

        "Training_Row_Index": np.arange(len(dataset)),

        "Validation_Fold": fold_assignments

    })

    return report


# ==========================================================
# 11. GROUPED CROSS-VALIDATION AUDIT
# ==========================================================

def validate_grouped_cv(dataset):

    X, y = prepare_xy(dataset, "F5")

    groups = (
        dataset["brand_model"]
        .fillna("__UNKNOWN__")
        .astype(str)
    )

    assert groups.nunique() >= CV_FOLDS

    cv = build_grouped_cv()

    records = []

    for fold, (train_idx, val_idx) in enumerate(

        cv.split(X, y, groups=groups),

        start=1

    ):

        train_groups = set(
            groups.iloc[train_idx]
        )

        validation_groups = set(
            groups.iloc[val_idx]
        )

        overlap = (
            train_groups & validation_groups
        )

        assert len(overlap) == 0

        records.append({

            "Fold": fold,

            "Training_Records": len(train_idx),

            "Validation_Records": len(val_idx),

            "Training_Groups": len(train_groups),

            "Validation_Groups": len(validation_groups),

            "Overlapping_Groups": len(overlap),

            "Group_Isolation_Passed": True

        })

    return pd.DataFrame(records)


# ==========================================================
# 12. EXPERIMENT PIPELINE CONSTRUCTION TESTS
# ==========================================================

def validate_experiment_pipelines():

    models = {

        **get_baseline_models(),

        **get_ensemble_models()

    }

    records = []

    for model_name, definition in models.items():

        for target_mode in TARGET_MODES:

            pipeline = build_experiment_pipeline(

                model_definition=definition,

                feature_configuration="F5",

                target_mode=target_mode

            )

            cloned_pipeline = clone(pipeline)

            assert cloned_pipeline is not pipeline

            assert "preprocessor" in pipeline.named_steps

            assert "model" in pipeline.named_steps

            records.append({

                "Model": model_name,

                "Target_Mode": target_mode,

                "Pipeline_Construction": True,

                "Clone_Compatibility": True

            })

    return pd.DataFrame(records)


# ==========================================================
# 13. SAVE EXPERIMENT SETTINGS
# ==========================================================

def save_experiment_settings():

    settings = {

        "project": "Intelligent Used Car Price Prediction",

        "random_state": RANDOM_STATE,

        "cv_folds": CV_FOLDS,

        "n_jobs": N_JOBS,

        "primary_metric": PRIMARY_METRIC,

        "secondary_metrics": [
            "RMSE_INR",
            "R2"
        ],

        "default_feature_configuration":
            DEFAULT_FEATURE_CONFIGURATION,

        "rare_category_min_frequency":
            RARE_CATEGORY_MIN_FREQUENCY,

        "target_modes": TARGET_MODES,

        "feature_configurations":
            list(FEATURE_CONFIGURATIONS.keys()),

        "test_set_policy":
            "Reserved for final frozen model evaluation",

        "negative_prediction_policy":
            "Report raw negative predictions without clipping",

        "model_selection_policy":
            "Lowest mean cross-validation MAE",

        "grouped_validation":
            "GroupKFold by brand_model"

    }

    path = (
        EXPERIMENT_REPORT_DIR
        / "experiment_settings.json"
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            settings,
            file,
            indent=4
        )


# ==========================================================
# 14. MAIN EXECUTION
# ==========================================================

def main():

    EXPERIMENT_REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)

    print("PHASE 4.6: EXPERIMENT DESIGN")

    print("=" * 75)

    dataset = load_training_data()

    print("\nTraining dataset:", dataset.shape)

    print("Reserved test dataset not loaded.")

    assert (dataset["selling_price"] > 0).all()

    # A. Experiment plan

    experiment_plan = get_experiment_plan()

    experiment_plan.to_csv(

        EXPERIMENT_REPORT_DIR
        / "research_experiment_plan.csv",

        index=False

    )

    print("\nRESEARCH EXPERIMENT PLAN")

    print(

        experiment_plan[
            ["Experiment", "Name", "Research_Question"]
        ].to_string(index=False)

    )

    # B. Software environment

    environment_report = get_environment_report()

    environment_report.to_csv(

        EXPERIMENT_REPORT_DIR
        / "software_environment.csv",

        index=False

    )

    print("\nSOFTWARE ENVIRONMENT")

    print(environment_report.to_string(index=False))

    # C. Model registry

    model_registry = get_model_registry_report()

    model_registry.to_csv(

        EXPERIMENT_REPORT_DIR
        / "model_registry.csv",

        index=False

    )

    print("\nMODEL REGISTRY")

    print(

        model_registry[
            ["Model", "Category", "Status"]
        ].to_string(index=False)

    )

    # D. Fixed random CV assignments

    fold_report = generate_fold_assignments(dataset)

    fold_report.to_csv(

        EXPERIMENT_REPORT_DIR
        / "cv_fold_assignments.csv",

        index=False

    )

    fold_distribution = (

        fold_report["Validation_Fold"]

        .value_counts()

        .sort_index()

        .rename_axis("Fold")

        .reset_index(name="Validation_Records")

    )

    fold_distribution.to_csv(

        EXPERIMENT_REPORT_DIR
        / "cv_fold_distribution.csv",

        index=False

    )

    print("\nRANDOM CROSS-VALIDATION FOLDS")

    print(fold_distribution.to_string(index=False))

    # E. Grouped CV

    grouped_report = validate_grouped_cv(dataset)

    grouped_report.to_csv(

        EXPERIMENT_REPORT_DIR
        / "grouped_cv_validation.csv",

        index=False

    )

    print("\nGROUPED CROSS-VALIDATION AUDIT")

    print(grouped_report.to_string(index=False))

    # F. Pipeline construction tests

    pipeline_report = validate_experiment_pipelines()

    pipeline_report.to_csv(

        EXPERIMENT_REPORT_DIR
        / "experiment_pipeline_tests.csv",

        index=False

    )

    print("\nEXPERIMENT PIPELINE TESTS")

    print(pipeline_report.to_string(index=False))

    # G. Save settings

    save_experiment_settings()

    # H. Final summary

    summary = pd.DataFrame({

        "Metric": [

            "Training Records",

            "Research Experiments Planned",

            "Feature Configurations",

            "Models Configured",

            "Advanced Models Planned",

            "Target Modes",

            "Random CV Folds",

            "Grouped CV Folds Validated",

            "Pipeline Construction Tests Passed",

            "Primary Evaluation Metric",

            "Reserved Test Dataset Accessed",

            "Predictive Models Trained"

        ],

        "Value": [

            len(dataset),

            len(experiment_plan),

            len(FEATURE_CONFIGURATIONS),

            len(get_baseline_models())
            + len(get_ensemble_models()),

            3,

            len(TARGET_MODES),

            CV_FOLDS,

            len(grouped_report),

            int(
                pipeline_report[
                    "Pipeline_Construction"
                ].sum()
            ),

            PRIMARY_METRIC,

            False,

            0

        ]

    })

    summary.to_csv(

        EXPERIMENT_REPORT_DIR
        / "experiment_design_summary.csv",

        index=False

    )

    print("\nEXPERIMENT DESIGN SUMMARY")

    print(summary.to_string(index=False))

    print("\nAll experiment configuration checks passed.")

    print("Reserved test dataset not accessed.")

    print("No predictive models trained in this phase.")

    print("\n" + "=" * 75)

    print("PHASE 4.6 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print("\nNEXT PHASE:")

    print("BASELINE MACHINE LEARNING MODEL TRAINING")


if __name__ == "__main__":

    main()
