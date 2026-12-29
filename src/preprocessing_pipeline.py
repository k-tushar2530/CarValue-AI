
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 4.4: REUSABLE PREPROCESSING PIPELINES
# Level: MSc Data Science
# ==========================================================

import pandas as pd
import numpy as np

from pathlib import Path
from scipy import sparse

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import train_test_split


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "feature_engineering"
)

TARGET_COLUMN = "selling_price"

RANDOM_STATE = 42

RARE_CATEGORY_MIN_FREQUENCY = 5


# ==========================================================
# 2. BASIC FEATURE CONFIGURATION
# ==========================================================

BASIC_NUMERICAL_FEATURES = [

    "year",
    "km_driven",
    "seats",
    "engine_cc",
    "max_power_bhp"

]

BASIC_CATEGORICAL_FEATURES = [

    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner"

]

TORQUE_FEATURES = [

    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"

]

MILEAGE_FEATURES = [

    "mileage_kmpl",
    "mileage_kmkg",
    "mileage_kmpl_applicable",
    "mileage_kmkg_applicable"

]


# ==========================================================
# 3. ADVANCED NUMERICAL CONFIGURATION
# ==========================================================

ADVANCED_NUMERICAL_FEATURES = [

    "vehicle_age",
    "log_km_driven",
    "annual_km_estimate",
    "seats",
    "engine_litres",
    "max_power_bhp",
    "power_density"

]

ADVANCED_TORQUE_FEATURES = [

    "torque_nm",
    "torque_density",
    "rpm_range",
    "rpm_midpoint"

]

INDICATOR_FEATURES = [

    "engine_missing",
    "power_missing",
    "torque_missing",
    "rpm_missing",
    "seats_missing",
    "mileage_missing",
    "mileage_unit_unknown"

]

# Exclude redundant representations:
# year and vehicle_age
# engine_cc and engine_litres
# original RPM endpoints and derived range/midpoint
# transmission and is_automatic
# owner and owner_order


# ==========================================================
# 4. FEATURE EXPERIMENT DEFINITIONS
# ==========================================================

FEATURE_CONFIGURATIONS = {

    "F1": {

        "description": "Basic vehicle features",

        "numerical": BASIC_NUMERICAL_FEATURES,

        "categorical": BASIC_CATEGORICAL_FEATURES,

        "high_cardinality": [],

        "indicators": []

    },

    "F2": {

        "description": "Basic features with torque",

        "numerical": (
            BASIC_NUMERICAL_FEATURES
            + TORQUE_FEATURES
        ),

        "categorical": BASIC_CATEGORICAL_FEATURES,

        "high_cardinality": [],

        "indicators": []

    },

    "F3": {

        "description": "Basic features with vehicle model",

        "numerical": BASIC_NUMERICAL_FEATURES,

        "categorical": BASIC_CATEGORICAL_FEATURES,

        "high_cardinality": ["brand_model"],

        "indicators": []

    },

    "F4": {

        "description": "Advanced numerical features",

        "numerical": ADVANCED_NUMERICAL_FEATURES,

        "categorical": BASIC_CATEGORICAL_FEATURES,

        "high_cardinality": [],

        "indicators": []

    },

    "F5": {

        "description": "Combined advanced feature set",

        "numerical": (
            ADVANCED_NUMERICAL_FEATURES
            + ADVANCED_TORQUE_FEATURES
        ),

        "categorical": BASIC_CATEGORICAL_FEATURES,

        "high_cardinality": ["brand_model"],

        "indicators": INDICATOR_FEATURES

    },

    "F6": {

        "description": "Advanced features with full vehicle name",

        "numerical": (
            ADVANCED_NUMERICAL_FEATURES
            + ADVANCED_TORQUE_FEATURES
        ),

        "categorical": BASIC_CATEGORICAL_FEATURES,

        "high_cardinality": [
            "brand_model",
            "name"
        ],

        "indicators": INDICATOR_FEATURES

    }

}


# ==========================================================
# 5. UNIT-AWARE MILEAGE TRANSFORMER
# ==========================================================

class UnitAwareMileageTransformer(
    BaseEstimator,
    TransformerMixin
):

    """
    Learn separate mileage medians for km/l and km/kg.

    Applicable missing values:
        Use training-fitted unit median.

    Non-applicable values:
        Use zero as a structural placeholder.

    Unknown units:
        Use zero for both mileage values.

    Applicability indicators are preserved.
    """

    def __init__(self, scale=True):

        self.scale = scale

    def _prepare_input(self, X):

        values = np.asarray(
            X,
            dtype=float
        )

        if (
            values.ndim != 2
            or values.shape[1] != 4
        ):

            raise ValueError(
                "Expected four mileage input columns."
            )

        indicators = values[:, 2:4]

        if not np.isin(
            indicators,
            [0, 1]
        ).all():

            raise ValueError(
                "Mileage applicability must be binary."
            )

        if (indicators.sum(axis=1) > 1).any():

            raise ValueError(
                "Mileage units cannot both be applicable."
            )

        return values

    def fit(self, X, y=None):

        values = self._prepare_input(X)

        self.n_features_in_ = 4

        self.medians_ = []

        self.scales_ = []

        for index in range(2):

            mileage = values[:, index]

            applicable = (
                values[:, index + 2] == 1
            )

            valid = (
                applicable
                & np.isfinite(mileage)
                & (mileage > 0)
            )

            if valid.any():

                median = float(
                    np.median(mileage[valid])
                )

                scale = float(
                    np.std(mileage[valid])
                )

            else:

                # No valid observations in this fold.
                median = 0.0
                scale = 1.0

            if not np.isfinite(scale) or scale == 0:

                scale = 1.0

            self.medians_.append(median)

            self.scales_.append(scale)

        self.medians_ = np.asarray(
            self.medians_
        )

        self.scales_ = np.asarray(
            self.scales_
        )

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            ["medians_", "scales_"]
        )

        values = self._prepare_input(X)

        output = np.zeros(
            (len(values), 4),
            dtype=float
        )

        for index in range(2):

            mileage = values[:, index]

            applicable = (
                values[:, index + 2] == 1
            )

            valid = (
                np.isfinite(mileage)
                & (mileage > 0)
            )

            filled = np.where(

                valid,

                mileage,

                self.medians_[index]

            )

            if self.scale:

                filled = (

                    filled - self.medians_[index]

                ) / self.scales_[index]

            output[:, index] = np.where(

                applicable,

                filled,

                0.0

            )

        output[:, 2:4] = values[:, 2:4]

        return output

    def get_feature_names_out(
        self,
        input_features=None
    ):

        return np.asarray(

            MILEAGE_FEATURES,

            dtype=object

        )


# ==========================================================
# 6. GET SELECTED FEATURE COLUMNS
# ==========================================================

def get_feature_columns(
    configuration="F5"
):

    if configuration not in FEATURE_CONFIGURATIONS:

        raise ValueError(

            f"Unknown configuration: {configuration}"

        )

    config = FEATURE_CONFIGURATIONS[
        configuration
    ]

    columns = (

        config["numerical"]

        + config["categorical"]

        + config["high_cardinality"]

        + config["indicators"]

        + MILEAGE_FEATURES

    )

    if len(columns) != len(set(columns)):

        raise ValueError(
            "Duplicate feature columns detected."
        )

    if TARGET_COLUMN in columns:

        raise ValueError(
            "Target leakage detected."
        )

    return columns


# ==========================================================
# 7. BUILD NUMERICAL PIPELINE
# ==========================================================

def build_numerical_pipeline(
    scale=True
):

    steps = [

        (

            "imputer",

            SimpleImputer(

                strategy="median",

                keep_empty_features=True

            )

        )

    ]

    if scale:

        steps.append(

            ("scaler", StandardScaler())

        )

    return Pipeline(steps)


# ==========================================================
# 8. BUILD CATEGORICAL PIPELINE
# ==========================================================

def build_categorical_pipeline():

    return Pipeline([

        (

            "imputer",

            SimpleImputer(

                strategy="constant",

                fill_value="__MISSING__"

            )

        ),

        (

            "encoder",

            OneHotEncoder(

                handle_unknown="ignore",

                sparse_output=True,

                dtype=np.float64

            )

        )

    ])


# ==========================================================
# 9. BUILD HIGH-CARDINALITY PIPELINE
# ==========================================================

def build_high_cardinality_pipeline(

    min_frequency=RARE_CATEGORY_MIN_FREQUENCY

):

    return Pipeline([

        (

            "imputer",

            SimpleImputer(

                strategy="constant",

                fill_value="__MISSING__"

            )

        ),

        (

            "encoder",

            OneHotEncoder(

                handle_unknown="infrequent_if_exist",

                min_frequency=min_frequency,

                sparse_output=True,

                dtype=np.float64

            )

        )

    ])


# ==========================================================
# 10. BUILD COMPLETE PREPROCESSOR
# ==========================================================

def build_preprocessor(

    configuration="F5",

    scale=True,

    min_frequency=RARE_CATEGORY_MIN_FREQUENCY

):

    get_feature_columns(configuration)

    config = FEATURE_CONFIGURATIONS[
        configuration
    ]

    transformers = [

        (

            "numerical",

            build_numerical_pipeline(scale),

            config["numerical"]

        ),

        (

            "categorical",

            build_categorical_pipeline(),

            config["categorical"]

        ),

        (

            "mileage",

            UnitAwareMileageTransformer(
                scale=scale
            ),

            MILEAGE_FEATURES

        )

    ]

    if config["high_cardinality"]:

        transformers.append((

            "high_cardinality",

            build_high_cardinality_pipeline(
                min_frequency
            ),

            config["high_cardinality"]

        ))

    if config["indicators"]:

        transformers.append((

            "indicators",

            "passthrough",

            config["indicators"]

        ))

    return ColumnTransformer(

        transformers=transformers,

        remainder="drop",

        sparse_threshold=1.0,

        verbose_feature_names_out=True

    )


# ==========================================================
# 11. BUILD MODEL PIPELINE
# ==========================================================

def build_model_pipeline(

    estimator,

    configuration="F5",

    scale=True,

    min_frequency=RARE_CATEGORY_MIN_FREQUENCY

):

    return Pipeline([

        (

            "preprocessor",

            build_preprocessor(

                configuration=configuration,

                scale=scale,

                min_frequency=min_frequency

            )

        ),

        (

            "model",

            clone(estimator)

        )

    ])


# ==========================================================
# 12. LOAD TRAINING DATA
# ==========================================================

def load_training_data():

    path = (

        PROCESSED_DIR

        / "train_physics_validated_features.csv"

    )

    dataset = pd.read_csv(path)

    assert dataset[TARGET_COLUMN].notna().all()

    assert (dataset[TARGET_COLUMN] > 0).all()

    return dataset


# ==========================================================
# 13. SEPARATE FEATURES AND TARGET
# ==========================================================

def prepare_xy(

    dataset,

    configuration="F5"

):

    feature_columns = get_feature_columns(
        configuration
    )

    missing_columns = [

        column

        for column in feature_columns

        if column not in dataset.columns

    ]

    if missing_columns:

        raise ValueError(

            f"Missing feature columns: {missing_columns}"

        )

    X = dataset[feature_columns].copy()

    y = dataset[TARGET_COLUMN].copy()

    assert TARGET_COLUMN not in X.columns

    return X, y


# ==========================================================
# 14. MATRIX VALIDATION UTILITIES
# ==========================================================

def validate_matrix(matrix):

    if sparse.issparse(matrix):

        values = matrix.data

    else:

        values = np.asarray(matrix)

    assert np.isfinite(values).all(), (

        "Non-finite values in transformed matrix."

    )

    return True


def calculate_matrix_density(matrix):

    total_cells = (

        matrix.shape[0]

        * matrix.shape[1]

    )

    if total_cells == 0:

        return 0.0

    if sparse.issparse(matrix):

        nonzero = matrix.count_nonzero()

    else:

        nonzero = np.count_nonzero(matrix)

    return nonzero / total_cells


# ==========================================================
# 15. MILEAGE TRANSFORMER UNIT TESTS
# ==========================================================

def test_mileage_transformer():

    training_values = np.array([

        [20.0, np.nan, 1, 0],

        [24.0, np.nan, 1, 0],

        [np.nan, 30.0, 0, 1],

        [np.nan, 34.0, 0, 1]

    ])

    validation_values = np.array([

        [np.nan, np.nan, 1, 0],

        [np.nan, np.nan, 0, 1],

        [np.nan, np.nan, 0, 0],

        [18.0, np.nan, 1, 0]

    ])

    transformer = UnitAwareMileageTransformer(
        scale=False
    )

    transformer.fit(training_values)

    transformed = transformer.transform(
        validation_values
    )

    expected = np.array([

        [22.0, 0.0, 1, 0],

        [0.0, 32.0, 0, 1],

        [0.0, 0.0, 0, 0],

        [18.0, 0.0, 1, 0]

    ])

    tests = [

        (

            "Liquid mileage training median",

            np.isclose(
                transformer.medians_[0],
                22.0
            )

        ),

        (

            "Gas mileage training median",

            np.isclose(
                transformer.medians_[1],
                32.0
            )

        ),

        (

            "Unit-aware imputation",

            np.allclose(
                transformed,
                expected
            )

        ),

        (

            "Unknown unit handling",

            np.allclose(
                transformed[2],
                [0, 0, 0, 0]
            )

        ),

        (

            "Structural placeholders preserved",

            transformed[0, 1] == 0

            and transformed[1, 0] == 0

        ),

        (

            "Transformer clone compatibility",

            isinstance(

                clone(transformer),

                UnitAwareMileageTransformer

            )

        )

    ]

    scaled_transformer = (
        UnitAwareMileageTransformer(scale=True)
    )

    scaled_transformer.fit(training_values)

    scaled_output = scaled_transformer.transform(
        validation_values
    )

    tests.append((

        "Scaled mileage remains finite",

        np.isfinite(scaled_output).all()

    ))

    report = pd.DataFrame(

        tests,

        columns=["Test_Name", "Passed"]

    )

    assert report["Passed"].all()

    return report


# ==========================================================
# 16. MAIN PREPROCESSING VALIDATION
# ==========================================================

def main():

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    print("=" * 75)

    print("PHASE 4.4: REUSABLE PREPROCESSING PIPELINES")

    print("=" * 75)

    # ------------------------------------------------------
    # A. LOAD TRAINING DATA ONLY
    # ------------------------------------------------------

    dataset = load_training_data()

    print("\nTraining dataset:", dataset.shape)

    print("Reserved test dataset not loaded.")

    # ------------------------------------------------------
    # B. AUTOMATED MILEAGE TESTS
    # ------------------------------------------------------

    print("\nMILEAGE TRANSFORMER UNIT TESTS")

    test_report = test_mileage_transformer()

    print(

        test_report.to_string(index=False)

    )

    test_report.to_csv(

        REPORT_DIR

        / "mileage_transformer_tests.csv",

        index=False

    )

    # ------------------------------------------------------
    # C. INTERNAL DEVELOPMENT SPLIT
    # ------------------------------------------------------

    development_train, development_validation = (

        train_test_split(

            dataset,

            test_size=0.20,

            random_state=RANDOM_STATE

        )

    )

    assert not (

        set(development_train.index)

        & set(development_validation.index)

    )

    print(

        "\nDevelopment training:",

        development_train.shape

    )

    print(

        "Development validation:",

        development_validation.shape

    )

    # ------------------------------------------------------
    # D. VALIDATE ALL FEATURE CONFIGURATIONS
    # ------------------------------------------------------

    summary_records = []

    feature_name_records = []

    configuration_records = []

    mileage_median_records = []

    for configuration, config in (

        FEATURE_CONFIGURATIONS.items()

    ):

        print("\n" + "-" * 75)

        print(

            configuration,

            config["description"]

        )

        X_train, y_train = prepare_xy(

            development_train,

            configuration

        )

        X_validation, y_validation = prepare_xy(

            development_validation,

            configuration

        )

        preprocessor = build_preprocessor(

            configuration=configuration,

            scale=True

        )

        # Learn preprocessing from development
        # training data only.

        transformed_train = (

            preprocessor.fit_transform(
                X_train
            )

        )

        transformed_validation = (

            preprocessor.transform(
                X_validation
            )

        )

        validate_matrix(
            transformed_train
        )

        validate_matrix(
            transformed_validation
        )

        assert transformed_train.shape[0] == len(
            X_train
        )

        assert transformed_validation.shape[0] == len(
            X_validation
        )

        assert (

            transformed_train.shape[1]

            == transformed_validation.shape[1]

        )

        feature_names = (

            preprocessor.get_feature_names_out()

        )

        assert len(feature_names) == (

            transformed_train.shape[1]

        )

        assert len(set(feature_names)) == len(
            feature_names
        )

        assert not any(

            TARGET_COLUMN in str(name)

            for name in feature_names

        )

        # --------------------------------------------------
        # E. UNSEEN CATEGORY TEST
        # --------------------------------------------------

        unseen_sample = X_validation.head(1).copy()

        unseen_sample["brand"] = (

            "__UNSEEN_BRAND__"

        )

        if "brand_model" in unseen_sample.columns:

            unseen_sample["brand_model"] = (

                "__UNSEEN_MODEL__"

            )

        if "name" in unseen_sample.columns:

            unseen_sample["name"] = (

                "__UNSEEN_VEHICLE__"

            )

        unseen_matrix = preprocessor.transform(
            unseen_sample
        )

        validate_matrix(unseen_matrix)

        assert unseen_matrix.shape[1] == (

            transformed_train.shape[1]

        )

        # --------------------------------------------------
        # F. VERIFY TRANSFORM DOES NOT REFIT
        # --------------------------------------------------

        mileage_transformer = (

            preprocessor.named_transformers_[
                "mileage"
            ]

        )

        original_medians = (

            mileage_transformer.medians_.copy()

        )

        preprocessor.transform(X_validation)

        assert np.array_equal(

            original_medians,

            mileage_transformer.medians_

        )

        # --------------------------------------------------
        # G. RECORD VALIDATION RESULTS
        # --------------------------------------------------

        density = calculate_matrix_density(

            transformed_train

        )

        summary_records.append({

            "Configuration": configuration,

            "Description": config["description"],

            "Input_Features": X_train.shape[1],

            "Output_Features":
                transformed_train.shape[1],

            "Training_Records":
                transformed_train.shape[0],

            "Validation_Records":
                transformed_validation.shape[0],

            "Sparse_Matrix":
                sparse.issparse(transformed_train),

            "Matrix_Density": density,

            "Finite_Values": True,

            "Unseen_Category_Test": True,

            "Schema_Validation": True

        })

        mileage_median_records.append({

            "Configuration": configuration,

            "Mileage_KMPL_Median":
                original_medians[0],

            "Mileage_KMKG_Median":
                original_medians[1]

        })

        for feature in feature_names:

            feature_name_records.append({

                "Configuration": configuration,

                "Transformed_Feature": feature

            })

        for feature in X_train.columns:

            configuration_records.append({

                "Configuration": configuration,

                "Input_Feature": feature

            })

        print(

            "Input features:",

            X_train.shape[1]

        )

        print(

            "Transformed training shape:",

            transformed_train.shape

        )

        print(

            "Transformed validation shape:",

            transformed_validation.shape

        )

        print(

            "Matrix density:",

            round(density, 4)

        )

        print("Unseen category test: PASSED")

        print("Finite value validation: PASSED")

        print("Feature schema validation: PASSED")

    # ------------------------------------------------------
    # H. SAVE REPORTS
    # ------------------------------------------------------

    summary_report = pd.DataFrame(

        summary_records

    )

    summary_report.to_csv(

        REPORT_DIR

        / "preprocessing_configuration_summary.csv",

        index=False

    )

    pd.DataFrame(

        feature_name_records

    ).to_csv(

        REPORT_DIR

        / "transformed_feature_names.csv",

        index=False

    )

    pd.DataFrame(

        configuration_records

    ).to_csv(

        REPORT_DIR

        / "feature_configuration_dictionary.csv",

        index=False

    )

    pd.DataFrame(

        mileage_median_records

    ).to_csv(

        REPORT_DIR

        / "training_fitted_mileage_medians.csv",

        index=False

    )

    print("\n" + "=" * 75)

    print("PREPROCESSING CONFIGURATION SUMMARY")

    print("=" * 75)

    print(

        summary_report.round(4)

        .to_string(index=False)

    )

    # ------------------------------------------------------
    # I. FINAL VALIDATION
    # ------------------------------------------------------

    assert len(summary_report) == 6

    assert summary_report["Finite_Values"].all()

    assert summary_report[
        "Unseen_Category_Test"
    ].all()

    assert summary_report[
        "Schema_Validation"
    ].all()

    print("\nAll six configurations validated.")

    print("All mileage transformer tests passed.")

    print("Reserved test dataset not accessed.")

    print("No predictive model trained.")

    print("No target-derived predictors used.")

    print("No globally imputed dataset saved.")

    print("\nReports saved to:")

    print(REPORT_DIR)

    print("\n" + "=" * 75)

    print("PHASE 4.4 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print("\nNEXT PHASE:")

    print("FEATURE VALIDATION AND LEAKAGE PREVENTION")


# ==========================================================
# 17. SCRIPT ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
