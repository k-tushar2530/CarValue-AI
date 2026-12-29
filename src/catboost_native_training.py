"""
INTELLIGENT USED CAR PRICE PREDICTION

Phase 6.5B: Native Categorical CatBoost
Experiment: E04 Native Categorical Extension

MSc Data Science Research Project
"""

import json
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import catboost
from catboost import CatBoostRegressor

import catboost_training as standard

from preprocessing_pipeline import (
    FEATURE_CONFIGURATIONS as FEATURE_DEFINITIONS,
    MILEAGE_FEATURES,
    UnitAwareMileageTransformer,
    build_numerical_pipeline,
    load_training_data,
    prepare_xy,
)

from experiment_config import (
    PROJECT_ROOT,
    CV_FOLDS,
)

from baseline_training import (
    calculate_metrics,
    get_verified_cv_splits,
)


# ============================================================
# 1. EXPERIMENT SETTINGS
# ============================================================

EXPERIMENT_ID = "E04_Native"
MODEL_NAME = "CatBoost_Native"

FEATURE_CONFIGURATIONS = ["F2", "F5", "F6"]
TARGET_MODES = ["raw", "log"]

MODEL_PARAMETERS = standard.MODEL_PARAMETERS.copy()

ITERATIONS = MODEL_PARAMETERS["iterations"]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "catboost_native"
)

FIGURE_DIR = REPORT_DIR / "figures"

STANDARD_DIR = (
    PROJECT_ROOT / "reports" / "catboost"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MISSING_CATEGORY = "__MISSING__"

DPI = 300


def save_csv(dataframe, filename):

    dataframe.to_csv(
        REPORT_DIR / filename,
        index=False,
    )


# ============================================================
# 2. NATIVE PREPROCESSING PIPELINE
# ============================================================

class NativeCatBoostPreprocessor:

    """
    Preserve categorical variables as strings.

    Numerical preprocessing remains consistent
    with the standardized CatBoost experiment.
    """

    def __init__(self, configuration="F6"):

        self.configuration = configuration

        definition = FEATURE_DEFINITIONS[
            configuration
        ]

        self.numerical_columns = list(
            definition["numerical"]
        )

        self.categorical_columns = (
            list(definition["categorical"])
            + list(definition["high_cardinality"])
        )

        self.indicator_columns = list(
            definition["indicators"]
        )

        self.mileage_columns = list(
            MILEAGE_FEATURES
        )

        self.feature_columns = (
            self.numerical_columns
            + self.categorical_columns
            + self.mileage_columns
            + self.indicator_columns
        )

        assert len(self.feature_columns) == len(
            set(self.feature_columns)
        )

        assert "selling_price" not in (
            self.feature_columns
        )

    def fit(self, X):

        self.numerical_pipeline = (
            build_numerical_pipeline(
                scale=False
            )
        )

        self.mileage_transformer = (
            UnitAwareMileageTransformer(
                scale=False
            )
        )

        self.numerical_pipeline.fit(
            X[self.numerical_columns]
        )

        self.mileage_transformer.fit(
            X[self.mileage_columns]
        )

        return self

    def transform(self, X):

        numerical = pd.DataFrame(
            self.numerical_pipeline.transform(
                X[self.numerical_columns]
            ),
            columns=self.numerical_columns,
            index=X.index,
        )

        categorical = pd.DataFrame(
            index=X.index
        )

        for column in self.categorical_columns:

            values = X[column].astype("string")

            values = values.fillna(
                MISSING_CATEGORY
            )

            categorical[column] = (
                values.astype(str)
            )

        mileage = pd.DataFrame(
            self.mileage_transformer.transform(
                X[self.mileage_columns]
            ),
            columns=self.mileage_columns,
            index=X.index,
        )

        indicators = X[
            self.indicator_columns
        ].astype(float)

        result = pd.concat(
            [
                numerical,
                categorical,
                mileage,
                indicators,
            ],
            axis=1,
        )

        result = result[
            self.feature_columns
        ]

        assert not result.isna().any().any()

        numeric_columns = (
            self.numerical_columns
            + self.mileage_columns
            + self.indicator_columns
        )

        assert np.isfinite(
            result[numeric_columns].to_numpy(
                dtype=float
            )
        ).all()

        for column in self.categorical_columns:

            assert result[column].map(
                lambda value: isinstance(
                    value, str
                )
            ).all()

        return result

    def fit_transform(self, X):

        return self.fit(X).transform(X)

    def get_feature_names_out(self):

        return np.asarray(
            self.feature_columns,
            dtype=object,
        )


# ============================================================
# 3. PREPROCESSING VALIDATION
# ============================================================

def validate_native_preprocessing(dataset):

    records = []

    def check(configuration, name, passed):

        records.append({
            "Feature_Configuration": configuration,
            "Test": name,
            "Passed": bool(passed),
        })

    for configuration in FEATURE_CONFIGURATIONS:

        X, y = prepare_xy(
            dataset,
            configuration=configuration,
        )

        train_idx, val_idx = (
            get_verified_cv_splits(X, y)[0]
        )

        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()

        processor = NativeCatBoostPreprocessor(
            configuration
        )

        train_encoded = processor.fit_transform(
            X_train
        )

        val_encoded = processor.transform(
            X_val
        )

        check(
            configuration,
            "Training row count preserved",
            len(train_encoded) == len(X_train),
        )

        check(
            configuration,
            "Validation row count preserved",
            len(val_encoded) == len(X_val),
        )

        check(
            configuration,
            "Training and validation schema match",
            train_encoded.columns.equals(
                val_encoded.columns
            ),
        )

        check(
            configuration,
            "No target leakage in feature schema",
            "selling_price" not in train_encoded,
        )

        check(
            configuration,
            "No missing transformed values",
            not train_encoded.isna().any().any()
            and not val_encoded.isna().any().any(),
        )

        check(
            configuration,
            "Categorical values preserved",
            all(
                train_encoded[column].equals(
                    X_train[column]
                    .astype("string")
                    .fillna(MISSING_CATEGORY)
                    .astype(str)
                )
                for column
                in processor.categorical_columns
            ),
        )

        # Verify numerical preprocessing against
        # the existing standardized pipeline.

        reference = standard.build_preprocessor(
            configuration=configuration,
            scale=False,
        )

        reference.fit(X_train)

        reference_numerical = (
            reference.named_transformers_[
                "numerical"
            ].transform(
                X_val[
                    processor.numerical_columns
                ]
            )
        )

        native_numerical = val_encoded[
            processor.numerical_columns
        ].to_numpy(dtype=float)

        check(
            configuration,
            "Numerical preprocessing equivalence",
            np.allclose(
                reference_numerical,
                native_numerical,
            ),
        )

        reference_mileage = (
            reference.named_transformers_[
                "mileage"
            ].transform(
                X_val[
                    processor.mileage_columns
                ]
            )
        )

        native_mileage = val_encoded[
            processor.mileage_columns
        ].to_numpy(dtype=float)

        check(
            configuration,
            "Mileage preprocessing equivalence",
            np.allclose(
                reference_mileage,
                native_mileage,
            ),
        )

        # Test unseen categorical values.

        unseen = X_val.iloc[:3].copy()

        for column in (
            processor.categorical_columns
        ):

            unseen[column] = (
                unseen[column].astype(object)
            )

            unseen.loc[
                unseen.index[0],
                column
            ] = "__UNSEEN_CATEGORY__"

            unseen.loc[
                unseen.index[1],
                column
            ] = np.nan

        unseen_encoded = processor.transform(
            unseen
        )

        check(
            configuration,
            "Unseen categories preserved",
            all(
                unseen_encoded[column].iloc[0]
                == "__UNSEEN_CATEGORY__"
                for column
                in processor.categorical_columns
            ),
        )

        check(
            configuration,
            "Missing category token applied",
            all(
                unseen_encoded[column].iloc[1]
                == MISSING_CATEGORY
                for column
                in processor.categorical_columns
            ),
        )

        # Verify validation transformation does not
        # change fitted numerical imputation values.

        medians_before = (
            processor.numerical_pipeline
            .named_steps["imputer"]
            .statistics_.copy()
        )

        processor.transform(unseen)

        medians_after = (
            processor.numerical_pipeline
            .named_steps["imputer"]
            .statistics_
        )

        check(
            configuration,
            "Fitted imputation statistics unchanged",
            np.array_equal(
                medians_before,
                medians_after,
            ),
        )

        # Verify the actual CatBoost estimator can
        # predict previously unseen categories.

        smoke_parameters = (
            MODEL_PARAMETERS.copy()
        )

        smoke_parameters["iterations"] = 5

        smoke_model = CatBoostRegressor(
            **smoke_parameters
        )

        smoke_model.fit(
            train_encoded,
            y.iloc[train_idx].to_numpy(
                dtype=float
            ),
            cat_features=(
                processor.categorical_columns
            ),
            use_best_model=False,
        )

        smoke_predictions = smoke_model.predict(
            unseen_encoded
        )

        check(
            configuration,
            "Unseen category prediction successful",
            len(smoke_predictions) == 3
            and np.isfinite(
                smoke_predictions
            ).all(),
        )

    result = pd.DataFrame(records)

    save_csv(
        result,
        "native_preprocessing_validation.csv",
    )

    assert result["Passed"].all(), (
        "Native preprocessing validation failed."
    )

    return result


# ============================================================
# 4. SOURCE INTEGRITY
# ============================================================

def fingerprint_current_sources():

    paths = [
        PROJECT_ROOT / "src"
        / "catboost_training.py",

        PROJECT_ROOT / "src"
        / "catboost_native_training.py",

        PROJECT_ROOT / "src"
        / "preprocessing_pipeline.py",

        PROJECT_ROOT / "src"
        / "experiment_config.py",

        PROJECT_ROOT / "src"
        / "baseline_training.py",

        STANDARD_DIR
        / "catboost_model_comparison.csv",

        STANDARD_DIR
        / "catboost_oof_predictions.csv",

        STANDARD_DIR
        / "combined_model_ranking.csv",

        STANDARD_DIR
        / "catboost_settings.json",

        PROJECT_ROOT / "reports"
        / "target_transformation"
        / "target_oof_predictions.csv",

        PROJECT_ROOT / "reports"
        / "random_forest"
        / "random_forest_oof_predictions.csv",

        PROJECT_ROOT / "reports"
        / "gradient_boosting"
        / "gradient_boosting_oof_predictions.csv",

        PROJECT_ROOT / "reports"
        / "xgboost"
        / "xgboost_oof_predictions.csv",

        PROJECT_ROOT / "reports"
        / "lightgbm"
        / "lightgbm_oof_predictions.csv",
    ]

    records = []

    for path in paths:

        assert path.exists(), (
            f"Required source missing: {path}"
        )

        records.append({
            "Relative_Path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "File_Size_Bytes":
                path.stat().st_size,
            "SHA256":
                standard.sha256_file(path),
        })

    result = pd.DataFrame(records)

    save_csv(
        result,
        "native_source_manifest.csv",
    )

    return result


def verify_current_sources(manifest):

    return all(
        standard.sha256_file(
            PROJECT_ROOT / row.Relative_Path
        ) == row.SHA256

        for row in manifest.itertuples(
            index=False
        )
    )


# ============================================================
# 5. NATIVE CATBOOST CROSS-VALIDATION
# ============================================================

def evaluate_configuration(
    dataset,
    configuration,
    target_mode,
):

    model_id = (
        f"{MODEL_NAME}_"
        f"{configuration}_{target_mode}"
    )

    X, y = prepare_xy(
        dataset,
        configuration=configuration,
    )

    y_array = y.to_numpy(dtype=float)

    splits = get_verified_cv_splits(X, y)

    oof_predictions = np.full(
        len(dataset),
        np.nan,
    )

    oof_folds = np.zeros(
        len(dataset),
        dtype=int,
    )

    fold_records = []
    importance_records = []
    learning_records = []
    warning_records = []
    category_records = []

    print("\n" + "=" * 70)
    print("MODEL:", model_id)
    print("=" * 70)

    for fold, (train_idx, val_idx) in enumerate(
        splits,
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y_array[train_idx]
        y_val = y_array[val_idx]

        processor = NativeCatBoostPreprocessor(
            configuration
        )

        X_train_native = (
            processor.fit_transform(X_train)
        )

        X_val_native = processor.transform(
            X_val
        )

        feature_names = (
            processor.get_feature_names_out()
        )

        categorical_columns = (
            processor.categorical_columns
        )

        # Audit category coverage independently
        # inside each training/validation fold.

        for column in categorical_columns:

            train_categories = set(
                X_train_native[column]
            )

            val_categories = set(
                X_val_native[column]
            )

            unseen_categories = (
                val_categories - train_categories
            )

            unseen_rows = (
                ~X_val_native[column].isin(
                    train_categories
                )
            ).sum()

            category_records.append({
                "Model_ID": model_id,
                "Fold": fold,
                "Feature": column,
                "Training_Categories":
                    len(train_categories),
                "Validation_Categories":
                    len(val_categories),
                "Unseen_Validation_Categories":
                    len(unseen_categories),
                "Unseen_Validation_Rows":
                    int(unseen_rows),
                "Unseen_Row_Percentage":
                    unseen_rows / len(X_val) * 100,
            })

        transformed_target = (
            standard.transform_target(
                y_train,
                target_mode,
            )
        )

        model = CatBoostRegressor(
            **MODEL_PARAMETERS
        )

        start = time.perf_counter()

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            model.fit(
                X_train_native,
                transformed_target,
                cat_features=categorical_columns,
                use_best_model=False,
            )

        fit_time = time.perf_counter() - start

        assert model.tree_count_ == ITERATIONS

        assert len(
            model.get_cat_feature_indices()
        ) == len(categorical_columns)

        for warning in captured:

            warning_records.append({
                "Model_ID": model_id,
                "Fold": fold,
                "Warning_Category":
                    warning.category.__name__,
                "Warning_Message":
                    str(warning.message),
            })

        start = time.perf_counter()

        val_predictions = (
            standard.inverse_target(
                model.predict(X_val_native),
                target_mode,
            )
        )

        prediction_time = (
            time.perf_counter() - start
        )

        train_predictions = (
            standard.inverse_target(
                model.predict(X_train_native),
                target_mode,
            )
        )

        if target_mode == "log":

            assert np.all(
                val_predictions > 0
            )

        validation_metrics = calculate_metrics(
            y_val,
            val_predictions,
        )

        training_metrics = calculate_metrics(
            y_train,
            train_predictions,
        )

        assert np.isnan(
            oof_predictions[val_idx]
        ).all()

        oof_predictions[val_idx] = (
            val_predictions
        )

        oof_folds[val_idx] = fold

        fold_records.append({
            "Experiment": EXPERIMENT_ID,
            "Model_ID": model_id,
            "Model": MODEL_NAME,
            "Feature_Configuration":
                configuration,
            "Target_Mode": target_mode,
            "Fold": fold,
            "Training_Records": len(train_idx),
            "Validation_Records": len(val_idx),
            "Encoded_Features":
                len(feature_names),
            "Native_Categorical_Features":
                len(categorical_columns),
            "Trees": model.tree_count_,
            **validation_metrics,
            "Training_MAE_INR":
                training_metrics["MAE_INR"],
            "Training_R2":
                training_metrics["R2"],
            "MAE_Generalization_Gap_INR":
                validation_metrics["MAE_INR"]
                - training_metrics["MAE_INR"],
            "Fit_Time_Seconds": fit_time,
            "Prediction_Time_Seconds":
                prediction_time,
            "Training_Warnings": len(captured),
        })

        # Native feature importance.

        importance = np.asarray(
            model.get_feature_importance(
                type="PredictionValuesChange"
            ),
            dtype=float,
        )

        assert len(importance) == len(
            feature_names
        )

        assert np.isfinite(importance).all()
        assert importance.sum() > 0

        importance = importance / importance.sum()

        for name, value in zip(
            feature_names,
            importance,
        ):

            importance_records.append({
                "Model_ID": model_id,
                "Fold": fold,
                "Encoded_Feature": name,
                "Importance": value,
            })

        # Diagnostic boosting curves.

        for stage, predictions in enumerate(
            model.staged_predict(
                X_val_native,
                eval_period=1,
            ),
            start=1,
        ):

            predictions = (
                standard.inverse_target(
                    predictions,
                    target_mode,
                )
            )

            learning_records.append({
                "Model_ID": model_id,
                "Feature_Configuration":
                    configuration,
                "Target_Mode": target_mode,
                "Fold": fold,
                "Stage": stage,
                "MAE_INR": np.mean(
                    np.abs(
                        y_val - predictions
                    )
                ),
            })

        print(
            f"Fold {fold}/{CV_FOLDS} | "
            f"Features: {len(feature_names)} | "
            f"Categories: "
            f"{len(categorical_columns)} | "
            f"MAE: INR "
            f"{validation_metrics['MAE_INR']:,.2f} | "
            f"R2: "
            f"{validation_metrics['R2']:.4f} | "
            f"Time: {fit_time:.2f}s"
        )

    assert np.isfinite(oof_predictions).all()
    assert np.all(oof_folds > 0)

    residuals = y_array - oof_predictions

    oof = pd.DataFrame({
        "Training_Row_Index":
            np.arange(len(dataset)),
        "Model_ID": model_id,
        "Model": MODEL_NAME,
        "Feature_Configuration": configuration,
        "Target_Mode": target_mode,
        "Fold": oof_folds,
        "Actual_Price_INR": y_array,
        "Predicted_Price_INR": oof_predictions,
        "Residual_INR": residuals,
        "Absolute_Error_INR":
            np.abs(residuals),
        "Percentage_Error":
            np.abs(residuals) / y_array * 100,
    })

    return (
        pd.DataFrame(fold_records),
        oof,
        pd.DataFrame(importance_records),
        pd.DataFrame(learning_records),
        pd.DataFrame(category_records),
        warning_records,
    )


# ============================================================
# 6. STANDARDIZED VS NATIVE COMPARISON
# ============================================================

def compare_encoding_strategies(
    summary,
    oof,
):

    standard_summary = pd.read_csv(
        STANDARD_DIR
        / "catboost_model_comparison.csv"
    )

    standard_oof = pd.read_csv(
        STANDARD_DIR
        / "catboost_oof_predictions.csv"
    )

    records = []
    paired_frames = []
    paired_fold_frames = []

    for row in summary.itertuples(
        index=False
    ):

        reference_id = (
            f"CatBoost_"
            f"{row.Feature_Configuration}_"
            f"{row.Target_Mode}"
        )

        reference_summary = standard_summary[
            standard_summary["Model_ID"]
            == reference_id
        ].iloc[0]

        reference_predictions = standard_oof[
            standard_oof["Model_ID"]
            == reference_id
        ]

        native_predictions = oof[
            oof["Model_ID"] == row.Model_ID
        ]

        assert len(reference_predictions) == (
            len(native_predictions)
        )

        assert np.isclose(
            reference_predictions[
                "Absolute_Error_INR"
            ].mean(),
            reference_summary["Mean_MAE_INR"],
        )

        paired, paired_folds = (
            standard.compare_with_reference(
                native_predictions,
                reference_predictions,
                reference_id,
            )
        )

        paired_frames.append(paired)
        paired_fold_frames.append(paired_folds)

        reference_mae = (
            reference_summary["Mean_MAE_INR"]
        )

        improvement = (
            (reference_mae - row.Mean_MAE_INR)
            / reference_mae
            * 100
        )

        records.append({
            "Feature_Configuration":
                row.Feature_Configuration,
            "Target_Mode": row.Target_Mode,
            "Standard_Model": reference_id,
            "Native_Model": row.Model_ID,
            "Standard_MAE_INR":
                reference_mae,
            "Native_MAE_INR":
                row.Mean_MAE_INR,
            "MAE_Reduction_INR":
                reference_mae - row.Mean_MAE_INR,
            "MAE_Improvement_Percentage":
                improvement,
            "Standard_RMSE_INR":
                reference_summary[
                    "Mean_RMSE_INR"
                ],
            "Native_RMSE_INR":
                row.Mean_RMSE_INR,
            "Standard_R2":
                reference_summary["Mean_R2"],
            "Native_R2":
                row.Mean_R2,
            "Standard_MAPE":
                reference_summary[
                    "OOF_MAPE_Percentage"
                ],
            "Native_MAPE":
                row.OOF_MAPE_Percentage,
            "Standard_Premium_MAE_INR":
                reference_summary[
                    "Premium_MAE_INR"
                ],
            "Native_Premium_MAE_INR":
                row.Premium_MAE_INR,
            "Standard_Fit_Time_Seconds":
                reference_summary[
                    "Mean_Fit_Time_Seconds"
                ],
            "Native_Fit_Time_Seconds":
                row.Mean_Fit_Time_Seconds,
            "Folds_Improved":
                paired.iloc[0]["Folds_Improved"],
            "Vehicles_Improved_Percentage":
                paired.iloc[0][
                    "Vehicles_Improved_Percentage"
                ],
            "Preferred_Encoding":
                "Native"
                if improvement > 0
                else (
                    "Standardized"
                    if improvement < 0
                    else "Equal"
                ),
        })

    return (
        pd.DataFrame(records),
        pd.concat(
            paired_frames,
            ignore_index=True,
        ),
        pd.concat(
            paired_fold_frames,
            ignore_index=True,
        ),
    )


# ============================================================
# 7. CATEGORICAL FEATURE IMPORTANCE
# ============================================================

def analyze_categorical_importance(
    importance,
    summary,
):

    records = []

    for row in summary.itertuples(
        index=False
    ):

        definition = FEATURE_DEFINITIONS[
            row.Feature_Configuration
        ]

        categories = (
            list(definition["categorical"])
            + list(
                definition["high_cardinality"]
            )
        )

        selected = importance[
            importance["Model_ID"]
            == row.Model_ID
        ]

        categorical = selected[
            selected["Encoded_Feature"].isin(
                categories
            )
        ]

        high_cardinality = selected[
            selected["Encoded_Feature"].isin(
                definition["high_cardinality"]
            )
        ]

        records.append({
            "Model_ID": row.Model_ID,
            "Native_Categorical_Features":
                len(categories),
            "Categorical_Importance_Percentage":
                categorical[
                    "Mean_Importance"
                ].sum() * 100,
            "High_Cardinality_Importance_Percentage":
                high_cardinality[
                    "Mean_Importance"
                ].sum() * 100,
            "Brand_Importance_Percentage":
                selected.loc[
                    selected["Encoded_Feature"]
                    == "brand",
                    "Mean_Importance",
                ].sum() * 100,
            "Brand_Model_Importance_Percentage":
                selected.loc[
                    selected["Encoded_Feature"]
                    == "brand_model",
                    "Mean_Importance",
                ].sum() * 100,
            "Full_Name_Importance_Percentage":
                selected.loc[
                    selected["Encoded_Feature"]
                    == "name",
                    "Mean_Importance",
                ].sum() * 100,
        })

    return pd.DataFrame(records)


# ============================================================
# 8. ADDITIONAL RESEARCH FIGURES
# ============================================================

def create_native_figures(
    encoding,
    categorical_importance,
    category_audit,
    best_id,
):

    generated = []

    def save(fig, filename):

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / filename,
            dpi=DPI,
            bbox_inches="tight",
        )

        plt.close(fig)

        generated.append(filename)

    plot_data = encoding.copy()

    plot_data["Configuration"] = (
        plot_data["Feature_Configuration"]
        + " "
        + plot_data["Target_Mode"]
    )

    plot_data = plot_data.set_index(
        "Configuration"
    )

    # Figure 16: encoding strategy comparison.

    fig, ax = plt.subplots(figsize=(10, 6))

    plot_data[[
        "Standard_MAE_INR",
        "Native_MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_ylabel("Mean CV MAE (INR)")
    ax.set_title(
        "Standardized vs Native CatBoost"
    )

    ax.tick_params(axis="x", rotation=0)

    save(
        fig,
        "16_encoding_strategy_comparison.png",
    )

    # Figure 17: MAE improvement.

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        plot_data.index,
        plot_data[
            "MAE_Improvement_Percentage"
        ],
    )

    ax.axhline(0, linestyle="--")

    ax.set_ylabel("MAE Improvement (%)")
    ax.set_title(
        "Native Categorical Processing Contribution"
    )

    save(
        fig,
        "17_native_mae_improvement.png",
    )

    # Figure 18: premium vehicle comparison.

    fig, ax = plt.subplots(figsize=(10, 6))

    plot_data[[
        "Standard_Premium_MAE_INR",
        "Native_Premium_MAE_INR",
    ]].plot.bar(ax=ax)

    ax.set_ylabel("Premium MAE (INR)")
    ax.set_title(
        "Encoding Strategy: Premium Vehicle Errors"
    )

    ax.tick_params(axis="x", rotation=0)

    save(
        fig,
        "18_premium_encoding_comparison.png",
    )

    # Figure 19: categorical importance.

    fig, ax = plt.subplots(figsize=(11, 6))

    categorical_importance.set_index(
        "Model_ID"
    )[[
        "Categorical_Importance_Percentage",
        "High_Cardinality_Importance_Percentage",
    ]].plot.barh(ax=ax)

    ax.set_xlabel("Normalized Importance (%)")
    ax.set_title(
        "Native Categorical Feature Importance"
    )

    save(
        fig,
        "19_categorical_importance.png",
    )

    # Figure 20: unseen category coverage.

    selected = category_audit[
        category_audit["Model_ID"] == best_id
    ]

    unseen = selected.groupby(
        "Feature"
    )["Unseen_Row_Percentage"].mean()

    fig, ax = plt.subplots(figsize=(10, 6))

    unseen.sort_values().plot.barh(ax=ax)

    ax.set_xlabel(
        "Mean Validation Rows with Unseen Category (%)"
    )

    ax.set_title(
        f"Unseen Category Coverage: {best_id}"
    )

    save(
        fig,
        "20_unseen_category_coverage.png",
    )

    return generated


# ============================================================
# 9. ADDITIONAL NATIVE VALIDATION
# ============================================================

def validate_native_results(
    summary,
    folds,
    encoding,
    encoding_pairs,
    encoding_fold_pairs,
    category_audit,
    preprocessing_tests,
    manifest,
):

    records = []

    def check(name, passed):

        records.append({
            "Test": name,
            "Passed": bool(passed),
        })

    check(
        "Native preprocessing tests passed",
        preprocessing_tests["Passed"].all(),
    )

    check(
        "Matched encoding comparisons",
        len(encoding) == 6,
    )

    check(
        "Matched encoding paired comparisons",
        len(encoding_pairs) == 6,
    )

    check(
        "Matched encoding fold comparisons",
        len(encoding_fold_pairs) == 30,
    )

    check(
        "Encoding MAE reduction consistency",
        np.allclose(
            encoding["MAE_Reduction_INR"],
            encoding["Standard_MAE_INR"]
            - encoding["Native_MAE_INR"],
        ),
    )

    merged = encoding.merge(
        encoding_pairs,
        left_on="Native_Model",
        right_on="Model_ID",
        validate="one_to_one",
    )

    check(
        "Paired encoding MAE reproduction",
        np.allclose(
            merged["MAE_Reduction_INR"],
            merged["Mean_AE_Reduction_INR"],
        ),
    )

    check(
        "Native categorical features used",
        (
            folds[
                "Native_Categorical_Features"
            ] > 0
        ).all(),
    )

    expected_categories = {
        "F2": 5,
        "F5": 6,
        "F6": 7,
    }

    check(
        "Expected categorical feature counts",
        all(
            row.Native_Categorical_Features
            == expected_categories[
                row.Feature_Configuration
            ]
            for row in folds.itertuples(
                index=False
            )
        ),
    )

    expected_audit_records = (
        2 * CV_FOLDS
        * sum(expected_categories.values())
    )

    check(
        "Category audit record count",
        len(category_audit)
        == expected_audit_records,
    )

    check(
        "Unique category audit records",
        not category_audit.duplicated([
            "Model_ID",
            "Fold",
            "Feature",
        ]).any(),
    )

    check(
        "Valid unseen category percentages",
        category_audit[
            "Unseen_Row_Percentage"
        ].between(0, 100).all(),
    )

    check(
        "Current source fingerprints unchanged",
        verify_current_sources(manifest),
    )

    result = pd.DataFrame(records)

    save_csv(
        result,
        "native_additional_validation.csv",
    )

    assert result["Passed"].all(), (
        "Native experiment validation failed."
    )

    return result


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 75)
    print("INTELLIGENT USED CAR PRICE PREDICTION")
    print("PHASE 6.5B: NATIVE CATEGORICAL CATBOOST")
    print("=" * 75)

    print("CatBoost version:", catboost.__version__)

    # Reuse the existing reporting functions.
    # Redirect their outputs to the native directory.
    # Restore original settings after completion.

    original_settings = {
        "REPORT_DIR": standard.REPORT_DIR,
        "FIGURE_DIR": standard.FIGURE_DIR,
        "MODEL_NAME": standard.MODEL_NAME,
    }

    standard.REPORT_DIR = REPORT_DIR
    standard.FIGURE_DIR = FIGURE_DIR
    standard.MODEL_NAME = MODEL_NAME

    try:

        run_experiment(start_time)

    finally:

        for key, value in (
            original_settings.items()
        ):

            setattr(
                standard,
                key,
                value,
            )


def run_experiment(start_time):

    integrity = (
        standard.verify_source_manifest()
    )

    manifest = fingerprint_current_sources()

    dataset = load_training_data()

    original = dataset.copy(deep=True)

    preprocessing_tests = (
        validate_native_preprocessing(
            dataset
        )
    )

    print(
        "Native preprocessing tests passed:",
        len(preprocessing_tests),
    )

    benchmarks, _ = (
        standard.load_benchmarks()
    )

    previous_ranking = pd.read_csv(
        STANDARD_DIR
        / "combined_model_ranking.csv"
    )

    standard_summary = pd.read_csv(
        STANDARD_DIR
        / "catboost_model_comparison.csv"
    )

    best_standard = (
        standard_summary.sort_values(
            "Mean_MAE_INR"
        ).iloc[0]
    )

    # Include standardized CatBoost as another
    # performance benchmark.

    benchmarks["Standard_CatBoost"] = {
        "Model_ID":
            best_standard["Model_ID"],
        "MAE":
            best_standard["Mean_MAE_INR"],
    }

    fold_frames = []
    oof_frames = []
    importance_frames = []
    learning_frames = []
    category_frames = []
    warning_records = []

    for configuration in FEATURE_CONFIGURATIONS:

        for target_mode in TARGET_MODES:

            (
                folds,
                oof,
                importance,
                learning,
                categories,
                model_warnings,
            ) = evaluate_configuration(
                dataset,
                configuration,
                target_mode,
            )

            fold_frames.append(folds)
            oof_frames.append(oof)
            importance_frames.append(importance)
            learning_frames.append(learning)
            category_frames.append(categories)

            warning_records.extend(
                model_warnings
            )

    folds = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    oof = pd.concat(
        oof_frames,
        ignore_index=True,
    )

    importances = pd.concat(
        importance_frames,
        ignore_index=True,
    )

    learning = pd.concat(
        learning_frames,
        ignore_index=True,
    )

    category_audit = pd.concat(
        category_frames,
        ignore_index=True,
    )

    summary = standard.summarize_models(
        folds,
        oof,
        benchmarks,
    )

    target_comparison = (
        standard.compare_target_modes(
            summary,
            folds,
        )
    )

    segments = (
        standard.analyze_price_segments(oof)
    )

    importance_summary = (
        standard.summarize_importance(
            importances
        )
    )

    aggregated, diagnostics = (
        standard.analyze_learning_curves(
            learning
        )
    )

    categorical_importance = (
        analyze_categorical_importance(
            importance_summary,
            summary,
        )
    )

    (
        encoding,
        encoding_pairs,
        encoding_fold_pairs,
    ) = compare_encoding_strategies(
        summary,
        oof,
    )

    paired = {}
    paired_folds = {}

    for key in [
        "Ridge",
        "RF",
        "GB",
        "XGB",
        "LGB",
    ]:

        benchmark = benchmarks[key]

        reference = (
            standard.load_reference_predictions(
                key,
                benchmark,
            )
        )

        (
            paired[key],
            paired_folds[key],
        ) = standard.compare_with_reference(
            oof,
            reference,
            benchmark["Model_ID"],
        )

        save_csv(
            paired[key],
            f"native_{key.lower()}_comparison.csv",
        )

        save_csv(
            paired_folds[key],
            f"native_{key.lower()}_fold_comparison.csv",
        )

    combined = (
        standard.create_combined_ranking(
            previous_ranking,
            summary,
        )
    )

    # Reuse all 33 standardized experiment
    # validation checks.

    general_validation = (
        standard.validate_results(
            dataset,
            original,
            folds,
            oof,
            summary,
            segments,
            importances,
            learning,
            aggregated,
            diagnostics,
            paired,
            paired_folds,
            combined,
            integrity,
            previous_ranking,
        )
    )

    # Rename the reused validation output.

    save_csv(
        general_validation,
        "native_general_validation.csv",
    )

    reused_path = (
        REPORT_DIR
        / "catboost_validation.csv"
    )

    if reused_path.exists():

        reused_path.unlink()

    additional_validation = (
        validate_native_results(
            summary,
            folds,
            encoding,
            encoding_pairs,
            encoding_fold_pairs,
            category_audit,
            preprocessing_tests,
            manifest,
        )
    )

    best = summary.iloc[0]

    # Reuse the 15 existing CatBoost figures.

    figures = standard.create_figures(
        summary,
        folds,
        oof,
        segments,
        importance_summary,
        aggregated,
        combined,
    )

    figures.extend(
        create_native_figures(
            encoding,
            categorical_importance,
            category_audit,
            best["Model_ID"],
        )
    )

    reports = {
        "native_model_comparison.csv":
            summary,

        "native_fold_results.csv":
            folds,

        "native_oof_predictions.csv":
            oof,

        "native_target_comparison.csv":
            target_comparison,

        "native_price_segment_analysis.csv":
            segments,

        "native_fold_feature_importance.csv":
            importances,

        "native_feature_importance.csv":
            importance_summary,

        "native_learning_curves.csv":
            learning,

        "native_aggregated_learning_curves.csv":
            aggregated,

        "native_stage_diagnostics.csv":
            diagnostics,

        "native_category_audit.csv":
            category_audit,

        "native_categorical_importance.csv":
            categorical_importance,

        "encoding_strategy_comparison.csv":
            encoding,

        "encoding_paired_comparison.csv":
            encoding_pairs,

        "encoding_paired_fold_comparison.csv":
            encoding_fold_pairs,

        "combined_model_ranking.csv":
            combined,

        "native_training_warnings.csv":
            pd.DataFrame(
                warning_records,
                columns=[
                    "Model_ID",
                    "Fold",
                    "Warning_Category",
                    "Warning_Message",
                ],
            ),
    }

    for filename, dataframe in reports.items():

        save_csv(dataframe, filename)

    best_stage = diagnostics[
        diagnostics["Model_ID"]
        == best["Model_ID"]
    ].iloc[0]

    best_encoding = encoding[
        encoding["Native_Model"]
        == best["Model_ID"]
    ].iloc[0]

    settings = {
        "experiment": EXPERIMENT_ID,
        "algorithm": MODEL_NAME,
        "catboost_version": catboost.__version__,
        "feature_configurations":
            FEATURE_CONFIGURATIONS,
        "target_modes": TARGET_MODES,
        "cv_folds": CV_FOLDS,
        "model_parameters": MODEL_PARAMETERS,
        "native_categorical_processing": True,
        "external_one_hot_encoding": False,
        "external_rare_category_grouping": False,
        "missing_category_token":
            MISSING_CATEGORY,
        "early_stopping": False,
        "primary_metric": "MAE_INR",
        "final_model_selected": False,
        "reserved_test_dataset_accessed": False,
    }

    with open(
        REPORT_DIR / "native_settings.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            settings,
            file,
            indent=4,
        )

    summary_records = [
        ("Experiment", EXPERIMENT_ID),
        ("Algorithm", MODEL_NAME),
        ("CatBoost Version", catboost.__version__),
        ("Training Records", len(dataset)),
        ("Feature Configurations", 3),
        ("Target Modes", 2),
        ("Model Configurations", len(summary)),
        ("Cross Validation Folds", CV_FOLDS),
        ("Total Model Fits", len(folds)),
        ("Preprocessing Smoke Test Fits", 3),
        ("Total Trees Trained",
         folds["Trees"].sum()),
        ("Smoke Test Trees Trained", 15),
        ("Total OOF Predictions", len(oof)),
        ("Learning Curve Records", len(learning)),
        ("Aggregated Learning Records",
         len(aggregated)),
        ("Category Audit Records",
         len(category_audit)),
        ("Original Source Fingerprints",
         len(integrity)),
        ("Current Sources Fingerprinted",
         len(manifest)),
        ("Preprocessing Tests Passed",
         len(preprocessing_tests)),
        ("General Validation Tests Passed",
         len(general_validation)),
        ("Additional Validation Tests Passed",
         len(additional_validation)),
        ("Total Validation Tests Passed",
         len(preprocessing_tests)
         + len(general_validation)
         + len(additional_validation)),
        ("Best Native CatBoost Model",
         best["Model_ID"]),
        ("Best Feature Configuration",
         best["Feature_Configuration"]),
        ("Best Target Mode",
         best["Target_Mode"]),
        ("Best Mean MAE INR",
         best["Mean_MAE_INR"]),
        ("Best Mean RMSE INR",
         best["Mean_RMSE_INR"]),
        ("Best Mean R2",
         best["Mean_R2"]),
        ("Best OOF MAPE Percentage",
         best["OOF_MAPE_Percentage"]),
        ("Best Premium MAE INR",
         best["Premium_MAE_INR"]),
        ("Best Mean Error INR",
         best["Mean_Error_INR"]),
        ("Best Within 20 Percent",
         best["Within_20_Percent"]),
        ("Best Severe Error Percentage",
         best["Severe_Error_Percentage"]),
        ("Best Negative Predictions",
         best["Negative_Predictions"]),
        ("Matched Encoding MAE Improvement Percentage",
         best_encoding[
             "MAE_Improvement_Percentage"
         ]),
        ("Encoding Configurations Improved",
         int(
             (
                 encoding[
                     "MAE_Improvement_Percentage"
                 ] > 0
             ).sum()
         )),
        ("Encoding Folds Improved",
         int(
             encoding["Folds_Improved"].sum()
         )),
    ]

    for key in benchmarks:

        summary_records.append((
            f"MAE Improvement vs {key} Percentage",
            best[
                f"MAE_Improvement_vs_{key}_Percentage"
            ],
        ))

        summary_records.append((
            f"Beats {key} Benchmark",
            best[f"Beats_{key}_Benchmark"],
        ))

    summary_records.extend([
        ("Diagnostic Best Boosting Stage",
         best_stage["Diagnostic_Best_Stage"]),
        ("Diagnostic Minimum MAE INR",
         best_stage["Diagnostic_Minimum_MAE_INR"]),
        ("Final Comparable Boosting Stage",
         ITERATIONS),
        ("Complete Models Compared",
         len(combined)),
        ("Current Overall MAE Leader",
         combined.iloc[0]["Model_ID"]),
        ("Training Warnings",
         len(warning_records)),
        ("Research Figures Generated",
         len(figures)),
        ("Native Categorical Processing", True),
        ("External One Hot Encoding", False),
        ("External Rare Category Grouping", False),
        ("Early Stopping Applied", False),
        ("Dataset Modified", False),
        ("Reserved Test Dataset Accessed", False),
        ("Final Model Selected", False),
        ("Production Model Saved", False),
        ("Total Runtime Seconds",
         time.perf_counter() - start_time),
    ])

    experiment_summary = pd.DataFrame(
        summary_records,
        columns=["Metric", "Value"],
    )

    save_csv(
        experiment_summary,
        "native_experiment_summary.csv",
    )

    print("\n" + "=" * 75)
    print("NATIVE CATBOOST MODEL COMPARISON")
    print("=" * 75)

    print(
        summary[[
            "Rank",
            "Model_ID",
            "Mean_MAE_INR",
            "Mean_RMSE_INR",
            "Mean_R2",
        ]].to_string(index=False)
    )

    print("\nENCODING STRATEGY COMPARISON")

    print(
        encoding[[
            "Feature_Configuration",
            "Target_Mode",
            "Standard_MAE_INR",
            "Native_MAE_INR",
            "MAE_Improvement_Percentage",
            "Folds_Improved",
        ]].to_string(index=False)
    )

    print("\nEXPERIMENT SUMMARY")

    print(
        experiment_summary.to_string(
            index=False
        )
    )

    print("\nReports saved to:", REPORT_DIR)
    print("Figures saved to:", FIGURE_DIR)

    print(
        "\nPHASE 6.5B COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()