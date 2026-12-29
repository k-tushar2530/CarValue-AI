
# ==========================================================
# INTELLIGENT USED CAR PRICE PREDICTION
# PHASE 4 - ADVANCED FEATURE ENGINEERING
# PART 1: VEHICLE NAME EXTRACTION
# Level: MSc Data Science
# ==========================================================

import pandas as pd
import numpy as np
import re

from pathlib import Path


# ==========================================================
# 1. DISPLAY CONFIGURATION
# ==========================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)


# ==========================================================
# 2. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = PROJECT_ROOT / "reports"

FEATURE_REPORT_DIR = REPORT_DIR / "feature_engineering"

TRAIN_PATH = PROCESSED_DIR / "train_car_data.csv"

TEST_PATH = PROCESSED_DIR / "test_car_data.csv"

FEATURE_REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 3. PROJECT BANNER
# ==========================================================

print("=" * 75)

print("INTELLIGENT USED CAR PRICE PREDICTION")

print("PHASE 4 - ADVANCED FEATURE ENGINEERING")

print("PART 1: VEHICLE NAME EXTRACTION")

print("=" * 75)


# ==========================================================
# 4. LOAD TRAINING AND TESTING DATA
# ==========================================================

train_df = pd.read_csv(TRAIN_PATH)

test_df = pd.read_csv(TEST_PATH)

original_train_rows = len(train_df)

original_test_rows = len(test_df)

original_columns = train_df.shape[1]

print("\n1. DATASET LOADING")

print("Training dataset:", train_df.shape)

print("Testing dataset:", test_df.shape)

print("Original columns:", original_columns)


# ==========================================================
# 5. VALIDATE INPUT DATASETS
# ==========================================================

required_columns = [

    "name",
    "year",
    "selling_price",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "seats",
    "mileage_value",
    "mileage_unit",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"

]

for dataset_name, dataset in [

    ("Training", train_df),

    ("Testing", test_df)

]:

    missing_columns = [

        column

        for column in required_columns

        if column not in dataset.columns

    ]

    if missing_columns:

        raise ValueError(

            f"{dataset_name} dataset missing columns: "

            f"{missing_columns}"

        )

    assert dataset["selling_price"].notna().all()

    assert (dataset["selling_price"] > 0).all()

    assert dataset["name"].notna().all()

print("\nInput dataset validation passed.")


# ==========================================================
# 6. MANUFACTURER DICTIONARY
# ==========================================================

BRAND_ALIASES = {

    "Maruti Suzuki": "Maruti",

    "Maruti": "Maruti",

    "Suzuki": "Suzuki",

    "Hyundai": "Hyundai",

    "Honda": "Honda",

    "Toyota": "Toyota",

    "Mahindra": "Mahindra",

    "Tata": "Tata",

    "Ford": "Ford",

    "Renault": "Renault",

    "Volkswagen": "Volkswagen",

    "Skoda": "Skoda",

    "Chevrolet": "Chevrolet",

    "Nissan": "Nissan",

    "Datsun": "Datsun",

    "Fiat": "Fiat",

    "BMW": "BMW",

    "Audi": "Audi",

    "Mercedes-Benz": "Mercedes-Benz",

    "Mercedes Benz": "Mercedes-Benz",

    "Mercedes": "Mercedes-Benz",

    "Land Rover": "Land Rover",

    "Jaguar": "Jaguar",

    "Volvo": "Volvo",

    "Lexus": "Lexus",

    "Jeep": "Jeep",

    "Mitsubishi": "Mitsubishi",

    "Isuzu": "Isuzu",

    "Force Motors": "Force",

    "Force": "Force",

    "Kia": "Kia",

    "MG": "MG",

    "Mini": "Mini",

    "Ambassador": "Ambassador",

    "Daewoo": "Daewoo",

    "Opel": "Opel",

    "Peugeot": "Peugeot",

    "Porsche": "Porsche",

    "Bentley": "Bentley",

    "Rolls-Royce": "Rolls-Royce",

    "Aston Martin": "Aston Martin"

}

# Longer brand names must be checked first.

SORTED_BRANDS = sorted(

    BRAND_ALIASES,

    key=len,

    reverse=True

)


# ==========================================================
# 7. MULTIWORD MODEL DICTIONARY
# ==========================================================

MULTIWORD_MODELS = {

    "Maruti": [

        "Swift Dzire",

        "Alto K10",

        "Wagon R",

        "Vitara Brezza",

        "Zen Estilo",

        "Grand Vitara",

        "Eeco Cargo"

    ],

    "Hyundai": [

        "Grand i10 Nios",

        "Grand i10",

        "Elite i20",

        "i20 Active",

        "Santro Xing",

        "Fluidic Verna",

        "Santa Fe"

    ],

    "Toyota": [

        "Innova Crysta",

        "Etios Liva",

        "Etios Cross",

        "Urban Cruiser",

        "Land Cruiser Prado",

        "Land Cruiser"

    ],

    "Honda": [

        "City ZX",

        "WR-V",

        "BR-V",

        "CR-V"

    ],

    "Mahindra": [

        "Bolero Power Plus",

        "Scorpio Getaway",

        "TUV 300",

        "KUV 100",

        "XUV 500",

        "XUV 300",

        "Xylo"

    ],

    "Tata": [

        "Indica Vista",

        "Indica V2",

        "Indigo eCS",

        "Indigo CS",

        "Indigo Marina",

        "Sumo Gold",

        "Sumo Grande",

        "Safari Storme",

        "Tiago NRG",

        "Nexon EV",

        "New Safari"

    ],

    "Ford": [

        "Figo Aspire",

        "Freestyle"

    ],

    "Volkswagen": [

        "Polo GT",

        "Cross Polo"

    ],

    "BMW": [

        "1 Series",

        "2 Series",

        "3 Series",

        "5 Series",

        "6 Series",

        "7 Series",

        "8 Series"

    ],

    "Mercedes-Benz": [

        "A-Class",

        "B-Class",

        "C-Class",

        "E-Class",

        "S-Class",

        "M-Class",

        "GL-Class",

        "GLA Class",

        "GLC Class",

        "GLE Class",

        "GLS Class"

    ],

    "Land Rover": [

        "Range Rover Evoque",

        "Range Rover Sport",

        "Range Rover Velar",

        "Range Rover",

        "Discovery Sport",

        "Freelander 2"

    ],

    "Mitsubishi": [

        "Pajero Sport",

        "Lancer Cedia"

    ],

    "Renault": [

        "Lodgy Stepway"

    ],

    "Fiat": [

        "Grande Punto",

        "Punto Evo",

        "Avventura Urban Cross"

    ],

    "Chevrolet": [

        "Sail Hatchback",

        "Enjoy"

    ],

    "Datsun": [

        "GO Plus",

        "GO+",

        "redi-GO"

    ],

    "Nissan": [

        "Terrano",

        "Micra Active"

    ],

    "Mini": [

        "Cooper Countryman",

        "Cooper Convertible",

        "Cooper S"

    ]

}


# ==========================================================
# 8. TEXT NORMALIZATION FUNCTION
# ==========================================================

def normalize_vehicle_name(value):

    if pd.isna(value):

        return ""

    text = str(value).strip()

    text = text.replace("–", "-")

    text = text.replace("—", "-")

    text = re.sub(r"\s+", " ", text)

    return text


# ==========================================================
# 9. PREFIX MATCHING FUNCTION
# ==========================================================

def matches_prefix(text, prefix):

    text_lower = text.casefold()

    prefix_lower = prefix.casefold()

    return (

        text_lower == prefix_lower

        or text_lower.startswith(
            prefix_lower + " "
        )

    )


# ==========================================================
# 10. VEHICLE NAME EXTRACTION FUNCTION
# ==========================================================

def extract_vehicle_information(value):

    text = normalize_vehicle_name(value)

    if not text:

        return {

            "brand": "Unknown",

            "model": "Unknown",

            "variant": "Unknown",

            "brand_model": "Unknown",

            "name_parse_status": "Missing name"

        }

    brand = "Unknown"

    remaining_text = text

    # Identify manufacturer using longest-prefix matching.

    for brand_alias in SORTED_BRANDS:

        if matches_prefix(text, brand_alias):

            brand = BRAND_ALIASES[brand_alias]

            remaining_text = text[
                len(brand_alias):
            ].strip()

            break

    # Preserve unresolved names for manual investigation.

    if brand == "Unknown":

        return {

            "brand": "Unknown",

            "model": "Unknown",

            "variant": text,

            "brand_model": "Unknown",

            "name_parse_status": "Unknown brand"

        }

    # Remove model-year range labels such as 2017-2020.
    # The actual manufacturing year remains in year.

    remaining_text = re.sub(

        r"\b(?:19|20)\d{2}\s*-\s*(?:19|20)\d{2}\b",

        " ",

        remaining_text

    )

    remaining_text = re.sub(

        r"\s+",

        " ",

        remaining_text

    ).strip()

    if not remaining_text:

        return {

            "brand": brand,

            "model": "Unknown",

            "variant": "Unknown",

            "brand_model": f"{brand} Unknown",

            "name_parse_status": "Missing model"

        }

    model = None

    variant = ""

    # Search known multiword models first.

    known_models = sorted(

        MULTIWORD_MODELS.get(brand, []),

        key=len,

        reverse=True

    )

    for known_model in known_models:

        if matches_prefix(

            remaining_text,

            known_model

        ):

            model = known_model

            variant = remaining_text[
                len(known_model):
            ].strip()

            break

    # Fallback to the first remaining token.

    if model is None:

        tokens = remaining_text.split(maxsplit=1)

        model = tokens[0]

        variant = (

            tokens[1]

            if len(tokens) > 1

            else ""

        )

        parse_status = "Single-token fallback"

    else:

        parse_status = "Dictionary match"

    if not variant:

        variant = "Unknown"

    return {

        "brand": brand,

        "model": model,

        "variant": variant,

        "brand_model": f"{brand} {model}",

        "name_parse_status": parse_status

    }


# ==========================================================
# 11. UNIT TESTS FOR VEHICLE NAME PARSER
# ==========================================================

print("\n2. VEHICLE NAME PARSER TESTS")

test_cases = [

    (

        "Maruti Swift Dzire VDI",

        "Maruti",

        "Swift Dzire",

        "VDI"

    ),

    (

        "Hyundai Grand i10 Sportz",

        "Hyundai",

        "Grand i10",

        "Sportz"

    ),

    (

        "Honda City 2017-2020 EXi",

        "Honda",

        "City",

        "EXi"

    ),

    (

        "Toyota Innova Crysta 2.4 VX",

        "Toyota",

        "Innova Crysta",

        "2.4 VX"

    ),

    (

        "Land Rover Discovery Sport SE",

        "Land Rover",

        "Discovery Sport",

        "SE"

    ),

    (

        "Mercedes-Benz E-Class E200",

        "Mercedes-Benz",

        "E-Class",

        "E200"

    ),

    (

        "BMW 3 Series 320d",

        "BMW",

        "3 Series",

        "320d"

    ),

    (

        "  Maruti   Alto K10 VXI  ",

        "Maruti",

        "Alto K10",

        "VXI"

    ),

    (

        "UnknownManufacturer Test",

        "Unknown",

        "Unknown",

        "UnknownManufacturer Test"

    ),

    (

        None,

        "Unknown",

        "Unknown",

        "Unknown"

    )

]

parser_test_records = []

for (

    input_name,

    expected_brand,

    expected_model,

    expected_variant

) in test_cases:

    result = extract_vehicle_information(
        input_name
    )

    actual = (

        result["brand"],

        result["model"],

        result["variant"]

    )

    expected = (

        expected_brand,

        expected_model,

        expected_variant

    )

    passed = actual == expected

    parser_test_records.append({

        "Input_Name": input_name,

        "Expected_Brand": expected_brand,

        "Actual_Brand": result["brand"],

        "Expected_Model": expected_model,

        "Actual_Model": result["model"],

        "Expected_Variant": expected_variant,

        "Actual_Variant": result["variant"],

        "Passed": passed

    })

    print(

        f"{'PASSED' if passed else 'FAILED'}: "

        f"{input_name} -> {actual}"

    )

parser_test_report = pd.DataFrame(
    parser_test_records
)

parser_test_report.to_csv(

    FEATURE_REPORT_DIR
    / "vehicle_name_parser_tests.csv",

    index=False

)

assert parser_test_report["Passed"].all(), (

    "Vehicle name parser tests failed."

)

print("\nAll vehicle name parser tests passed.")


# ==========================================================
# 12. REUSABLE FEATURE EXTRACTION FUNCTION
# ==========================================================

def add_vehicle_name_features(dataset):

    result_df = dataset.copy()

    extracted = pd.DataFrame(

        [

            extract_vehicle_information(value)

            for value in result_df["name"]

        ],

        index=result_df.index

    )

    for column in extracted.columns:

        result_df[column] = extracted[column]

    return result_df


# ==========================================================
# 13. APPLY FEATURE EXTRACTION
# ==========================================================

print("\n3. VEHICLE NAME FEATURE EXTRACTION")

train_features = add_vehicle_name_features(

    train_df

)

test_features = add_vehicle_name_features(

    test_df

)

print(

    "Training feature dataset:",

    train_features.shape

)

print(

    "Testing feature dataset:",

    test_features.shape

)

print("\nExtracted vehicle information:")

display_columns = [

    "name",

    "brand",

    "model",

    "variant",

    "brand_model",

    "name_parse_status"

]

print(

    train_features[display_columns]

    .head(20)

    .to_string(index=False)

)


# ==========================================================
# 14. TRAINING BRAND DISTRIBUTION
# ==========================================================

print("\n4. TRAINING BRAND DISTRIBUTION")

brand_report = (

    train_features["brand"]

    .value_counts(dropna=False)

    .rename_axis("Brand")

    .reset_index(name="Count")

)

brand_report["Percentage"] = (

    brand_report["Count"]

    / len(train_features)

    * 100

).round(2)

print(

    brand_report.to_string(index=False)

)

brand_report.to_csv(

    FEATURE_REPORT_DIR

    / "training_brand_distribution.csv",

    index=False

)


# ==========================================================
# 15. TRAINING MODEL DISTRIBUTION
# ==========================================================

print("\n5. TRAINING MODEL DISTRIBUTION")

model_report = (

    train_features["brand_model"]

    .value_counts(dropna=False)

    .rename_axis("Brand_Model")

    .reset_index(name="Count")

)

model_report["Percentage"] = (

    model_report["Count"]

    / len(train_features)

    * 100

).round(2)

print(

    model_report.head(25)

    .to_string(index=False)

)

model_report.to_csv(

    FEATURE_REPORT_DIR

    / "training_model_distribution.csv",

    index=False

)


# ==========================================================
# 16. TRAINING VARIANT DISTRIBUTION
# ==========================================================

variant_report = (

    train_features.groupby(

        ["brand_model", "variant"],

        dropna=False

    )

    .size()

    .reset_index(name="Count")

    .sort_values(

        "Count",

        ascending=False

    )

)

variant_report.to_csv(

    FEATURE_REPORT_DIR

    / "training_variant_distribution.csv",

    index=False

)

print("\n6. TOP TRAINING VEHICLE VARIANTS")

print(

    variant_report.head(20)

    .to_string(index=False)

)


# ==========================================================
# 17. EXTRACTION STATUS ANALYSIS
# ==========================================================

print("\n7. EXTRACTION STATUS ANALYSIS")

status_report = (

    train_features["name_parse_status"]

    .value_counts(dropna=False)

    .rename_axis("Extraction_Status")

    .reset_index(name="Count")

)

status_report["Percentage"] = (

    status_report["Count"]

    / len(train_features)

    * 100

).round(2)

print(

    status_report.to_string(index=False)

)

status_report.to_csv(

    FEATURE_REPORT_DIR

    / "vehicle_name_extraction_status.csv",

    index=False

)


# ==========================================================
# 18. UNKNOWN BRAND AND MODEL AUDIT
# ==========================================================

unknown_mask = (

    train_features["brand"].eq("Unknown")

    | train_features["model"].eq("Unknown")

)

unknown_records = train_features.loc[

    unknown_mask,

    display_columns

].copy()

unknown_records.to_csv(

    FEATURE_REPORT_DIR

    / "unknown_vehicle_names.csv",

    index=False

)

print("\n8. UNKNOWN VEHICLE NAMES")

print(

    "Unknown brand/model records:",

    len(unknown_records)

)

if not unknown_records.empty:

    print(

        unknown_records.head(30)

        .to_string(index=False)

    )


# ==========================================================
# 19. FALLBACK MODEL EXTRACTION AUDIT
# ==========================================================

fallback_records = train_features.loc[

    train_features["name_parse_status"]

    .eq("Single-token fallback"),

    display_columns

].copy()

fallback_audit = (

    fallback_records.groupby(

        display_columns,

        dropna=False

    )

    .size()

    .reset_index(name="Count")

    .sort_values(

        "Count",

        ascending=False

    )

)

fallback_audit.to_csv(

    FEATURE_REPORT_DIR

    / "fallback_model_extraction_audit.csv",

    index=False

)

print("\n9. FALLBACK MODEL EXTRACTION")

print(

    "Fallback records:",

    len(fallback_records)

)

print(

    fallback_audit.head(25)

    .to_string(index=False)

)


# ==========================================================
# 20. TRAINING CATEGORY CARDINALITY
# ==========================================================

print("\n10. CATEGORICAL CARDINALITY")

name_features = [

    "name",

    "brand",

    "model",

    "variant",

    "brand_model"

]

cardinality_records = []

for feature in name_features:

    counts = train_features[feature].value_counts()

    cardinality_records.append({

        "Feature": feature,

        "Unique_Categories":

            train_features[feature].nunique(),

        "Categories_With_One_Record":

            int((counts == 1).sum()),

        "Categories_Below_Five_Records":

            int((counts < 5).sum()),

        "Records_Below_Five_Category_Count":

            int(counts[counts < 5].sum())

    })

cardinality_report = pd.DataFrame(

    cardinality_records

)

print(

    cardinality_report.to_string(index=False)

)

cardinality_report.to_csv(

    FEATURE_REPORT_DIR

    / "categorical_cardinality_report.csv",

    index=False

)


# ==========================================================
# 21. BRAND EXTRACTION IMPROVEMENT AUDIT
# ==========================================================

print("\n11. BRAND EXTRACTION COMPARISON")

basic_brand = (

    train_features["name"]

    .str.split()

    .str[0]

)

brand_comparison = pd.DataFrame({

    "Original_Name":

        train_features["name"],

    "Basic_Brand":

        basic_brand,

    "Improved_Brand":

        train_features["brand"]

})

changed_brand_mask = (

    brand_comparison["Basic_Brand"]

    != brand_comparison["Improved_Brand"]

)

changed_brand_records = brand_comparison.loc[

    changed_brand_mask

].copy()

changed_brand_records.to_csv(

    FEATURE_REPORT_DIR

    / "brand_extraction_improvements.csv",

    index=False

)

print(

    "Brand labels changed:",

    len(changed_brand_records)

)

if not changed_brand_records.empty:

    print(

        changed_brand_records.head(30)

        .to_string(index=False)

    )


# ==========================================================
# 22. FEATURE EXTRACTION VALIDATION
# ==========================================================

print("\n12. FEATURE VALIDATION")

assert len(train_features) == original_train_rows

assert len(test_features) == original_test_rows

assert list(train_features.columns) == list(

    test_features.columns

)

# Confirm all original values remain unchanged.

pd.testing.assert_frame_equal(

    train_features[train_df.columns],

    train_df

)

pd.testing.assert_frame_equal(

    test_features[test_df.columns],

    test_df

)

new_columns = [

    column

    for column in train_features.columns

    if column not in train_df.columns

]

assert len(new_columns) == 5

assert train_features[new_columns].notna().all().all()

assert test_features[new_columns].notna().all().all()

print("Training record count preserved.")

print("Testing record count preserved.")

print("Original data values preserved.")

print("Training and testing schemas match.")

print("All extracted features are non-missing.")

print("Feature validation passed.")


# ==========================================================
# 23. SAVE INTERMEDIATE FEATURE DATASETS
# ==========================================================

TRAIN_FEATURE_PATH = (

    PROCESSED_DIR

    / "train_name_features.csv"

)

TEST_FEATURE_PATH = (

    PROCESSED_DIR

    / "test_name_features.csv"

)

train_features.to_csv(

    TRAIN_FEATURE_PATH,

    index=False

)

test_features.to_csv(

    TEST_FEATURE_PATH,

    index=False

)

print("\n13. INTERMEDIATE DATASETS SAVED")

print(TRAIN_FEATURE_PATH)

print(TEST_FEATURE_PATH)


# ==========================================================
# 24. FEATURE ENGINEERING SUMMARY
# ==========================================================

feature_summary = pd.DataFrame({

    "Metric": [

        "Training Records",

        "Testing Records",

        "Original Columns",

        "New Columns",

        "Total Columns",

        "Unique Training Brands",

        "Unique Training Models",

        "Unique Training Variants",

        "Unique Training Brand Models",

        "Unknown Brand Records",

        "Unknown Model Records",

        "Dictionary Matched Records",

        "Fallback Extraction Records",

        "Changed Brand Labels",

        "Parser Tests",

        "Passed Parser Tests",

        "Records Removed"

    ],

    "Value": [

        len(train_features),

        len(test_features),

        original_columns,

        len(new_columns),

        train_features.shape[1],

        train_features["brand"].nunique(),

        train_features["model"].nunique(),

        train_features["variant"].nunique(),

        train_features["brand_model"].nunique(),

        train_features["brand"].eq("Unknown").sum(),

        train_features["model"].eq("Unknown").sum(),

        train_features["name_parse_status"]

        .eq("Dictionary match").sum(),

        len(fallback_records),

        len(changed_brand_records),

        len(parser_test_report),

        parser_test_report["Passed"].sum(),

        0

    ]

})

feature_summary.to_csv(

    FEATURE_REPORT_DIR

    / "name_feature_engineering_summary.csv",

    index=False

)

print("\n14. FEATURE ENGINEERING SUMMARY")

print(

    feature_summary.to_string(index=False)

)


# ==========================================================
# 25. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 75)

print("PHASE 4 - PART 1 COMPLETED SUCCESSFULLY")

print("=" * 75)

print("\nNew extracted columns:")

for column in new_columns:

    print("-", column)

print("\nTraining dataset:", train_features.shape)

print("Testing dataset:", test_features.shape)

print("\nNo vehicle records removed.")

print("No original features removed.")

print("No target-based encoding performed.")

print("No permanent imputation performed.")

print("No model trained.")

print("\nReports saved to:")

print(FEATURE_REPORT_DIR)

print("\nNEXT PART:")

print("ADVANCED NUMERICAL FEATURE ENGINEERING")

print("=" * 75)

# ==========================================================
# PHASE 4 - PART 2: ADVANCED NUMERICAL FEATURE ENGINEERING
# Project: Intelligent Used Car Price Prediction
# Level: MSc Data Science
# ==========================================================

print("\n" + "=" * 75)
print("PHASE 4 - PART 2: ADVANCED NUMERICAL FEATURE ENGINEERING")
print("=" * 75)


# ==========================================================
# 26. NUMERICAL FEATURE CONFIGURATION
# ==========================================================

REFERENCE_YEAR = 2020

OWNER_ORDER_MAPPING = {
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4
}

TRANSMISSION_MAPPING = {
    "Manual": 0,
    "Automatic": 1
}

NUMERICAL_ENGINEERED_FEATURES = [
    "vehicle_age",
    "log_km_driven",
    "annual_km_estimate",
    "engine_litres",
    "power_density",
    "torque_density",
    "rpm_range",
    "rpm_midpoint",
    "mileage_kmpl",
    "mileage_kmkg",
    "owner_order",
    "is_automatic"
]

print("\n15. FEATURE ENGINEERING CONFIGURATION")

print("Reference year:", REFERENCE_YEAR)

print(
    "Proposed numerical features:",
    len(NUMERICAL_ENGINEERED_FEATURES)
)

print(
    "Vehicle age is a reference-year proxy, "
    "not verified age at sale."
)


# ==========================================================
# 27. SAFE DIVISION FUNCTION
# ==========================================================

def safe_divide(numerator, denominator):

    numerator = pd.to_numeric(
        numerator,
        errors="coerce"
    )

    denominator = pd.to_numeric(
        denominator,
        errors="coerce"
    )

    denominator = denominator.where(
        denominator > 0
    )

    result = numerator / denominator

    return result.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ==========================================================
# 28. REUSABLE NUMERICAL FEATURE ENGINEERING FUNCTION
# ==========================================================

def add_numerical_features(
    dataset,
    reference_year=REFERENCE_YEAR
):

    result = dataset.copy()

    # ------------------------------------------------------
    # A. VEHICLE AGE
    # ------------------------------------------------------

    year = pd.to_numeric(
        result["year"],
        errors="coerce"
    )

    result["vehicle_age"] = (
        reference_year - year
    )

    # Future manufacturing years are invalid
    # under the selected reference-year assumption.

    result["vehicle_age"] = (
        result["vehicle_age"].where(
            result["vehicle_age"] >= 0
        )
    )

    # ------------------------------------------------------
    # B. LOG-TRANSFORMED KILOMETRES
    # ------------------------------------------------------

    kilometres = pd.to_numeric(
        result["km_driven"],
        errors="coerce"
    )

    kilometres = kilometres.where(
        kilometres >= 0
    )

    result["log_km_driven"] = np.log1p(
        kilometres
    )

    # ------------------------------------------------------
    # C. ESTIMATED ANNUAL KILOMETRES
    # ------------------------------------------------------

    # A minimum denominator of one prevents
    # division by zero for reference-year vehicles.

    effective_age = result[
        "vehicle_age"
    ].clip(lower=1)

    result["annual_km_estimate"] = safe_divide(
        kilometres,
        effective_age
    )

    # ------------------------------------------------------
    # D. ENGINE CAPACITY IN LITRES
    # ------------------------------------------------------

    engine = pd.to_numeric(
        result["engine_cc"],
        errors="coerce"
    )

    engine = engine.where(engine > 0)

    result["engine_litres"] = (
        engine / 1000
    )

    # ------------------------------------------------------
    # E. POWER DENSITY
    # ------------------------------------------------------

    power = pd.to_numeric(
        result["max_power_bhp"],
        errors="coerce"
    )

    power = power.where(power > 0)

    result["power_density"] = safe_divide(
        power,
        result["engine_litres"]
    )

    # ------------------------------------------------------
    # F. TORQUE DENSITY
    # ------------------------------------------------------

    torque = pd.to_numeric(
        result["torque_nm"],
        errors="coerce"
    )

    torque = torque.where(torque > 0)

    result["torque_density"] = safe_divide(
        torque,
        result["engine_litres"]
    )

    # ------------------------------------------------------
    # G. TORQUE RPM RANGE AND MIDPOINT
    # ------------------------------------------------------

    rpm_min = pd.to_numeric(
        result["torque_rpm_min"],
        errors="coerce"
    )

    rpm_max = pd.to_numeric(
        result["torque_rpm_max"],
        errors="coerce"
    )

    valid_rpm = (
        rpm_min.notna()
        & rpm_max.notna()
        & (rpm_min > 0)
        & (rpm_max >= rpm_min)
    )

    result["rpm_range"] = (
        rpm_max - rpm_min
    ).where(valid_rpm)

    result["rpm_midpoint"] = (
        (rpm_min + rpm_max) / 2
    ).where(valid_rpm)

    # ------------------------------------------------------
    # H. UNIT-AWARE MILEAGE
    # ------------------------------------------------------

    mileage = pd.to_numeric(
        result["mileage_value"],
        errors="coerce"
    )

    mileage = mileage.where(
        mileage > 0
    )

    mileage_unit = (
        result["mileage_unit"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    result["mileage_kmpl"] = mileage.where(
        mileage_unit.eq("km/l")
    )

    result["mileage_kmkg"] = mileage.where(
        mileage_unit.eq("km/kg")
    )

    # ------------------------------------------------------
    # I. OWNERSHIP ORDER
    # ------------------------------------------------------

    # Test Drive Car and unknown categories remain missing.
    # The original owner category is preserved.

    result["owner_order"] = (
        result["owner"]
        .map(OWNER_ORDER_MAPPING)
        .astype(float)
    )

    # ------------------------------------------------------
    # J. TRANSMISSION INDICATOR
    # ------------------------------------------------------

    result["is_automatic"] = (
        result["transmission"]
        .map(TRANSMISSION_MAPPING)
        .astype(float)
    )

    # ------------------------------------------------------
    # K. REPLACE NON-FINITE ENGINEERED VALUES
    # ------------------------------------------------------

    result[NUMERICAL_ENGINEERED_FEATURES] = (
        result[NUMERICAL_ENGINEERED_FEATURES]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    return result


# ==========================================================
# 29. AUTOMATED NUMERICAL FEATURE TESTS
# ==========================================================

print("\n16. NUMERICAL FEATURE ENGINEERING TESTS")

synthetic_test_data = pd.DataFrame({

    "year": [2014, 2020, 2021, 2010],

    "km_driven": [
        145500,
        1000,
        5000,
        10000
    ],

    "engine_cc": [
        1248,
        1500,
        0,
        np.nan
    ],

    "max_power_bhp": [
        74,
        100,
        80,
        np.nan
    ],

    "torque_nm": [
        190,
        200,
        100,
        np.nan
    ],

    "torque_rpm_min": [
        1500,
        2000,
        3000,
        np.nan
    ],

    "torque_rpm_max": [
        2500,
        2000,
        1000,
        np.nan
    ],

    "mileage_value": [
        23.4,
        30.0,
        0,
        np.nan
    ],

    "mileage_unit": [
        "km/l",
        "km/kg",
        "km/l",
        np.nan
    ],

    "owner": [
        "First Owner",
        "Second Owner",
        "Test Drive Car",
        "Unknown"
    ],

    "transmission": [
        "Manual",
        "Automatic",
        "Unknown",
        "Manual"
    ]

})

synthetic_result = add_numerical_features(
    synthetic_test_data
)

numerical_tests = [

    (
        "Vehicle age calculation",
        np.isclose(
            synthetic_result.loc[0, "vehicle_age"],
            6
        )
    ),

    (
        "Annual kilometre calculation",
        np.isclose(
            synthetic_result.loc[0, "annual_km_estimate"],
            24250
        )
    ),

    (
        "Zero age division protection",
        np.isclose(
            synthetic_result.loc[1, "annual_km_estimate"],
            1000
        )
    ),

    (
        "Future year handling",
        pd.isna(
            synthetic_result.loc[2, "vehicle_age"]
        )
    ),

    (
        "Engine litre conversion",
        np.isclose(
            synthetic_result.loc[0, "engine_litres"],
            1.248
        )
    ),

    (
        "Power density calculation",
        np.isclose(
            synthetic_result.loc[0, "power_density"],
            74 / 1.248
        )
    ),

    (
        "Torque density calculation",
        np.isclose(
            synthetic_result.loc[0, "torque_density"],
            190 / 1.248
        )
    ),

    (
        "Zero engine capacity protection",
        pd.isna(
            synthetic_result.loc[2, "power_density"]
        )
    ),

    (
        "RPM range calculation",
        np.isclose(
            synthetic_result.loc[0, "rpm_range"],
            1000
        )
    ),

    (
        "RPM midpoint calculation",
        np.isclose(
            synthetic_result.loc[0, "rpm_midpoint"],
            2000
        )
    ),

    (
        "Single RPM point handling",
        np.isclose(
            synthetic_result.loc[1, "rpm_range"],
            0
        )
    ),

    (
        "Invalid RPM range handling",
        pd.isna(
            synthetic_result.loc[2, "rpm_range"]
        )
    ),

    (
        "Liquid fuel mileage separation",
        np.isclose(
            synthetic_result.loc[0, "mileage_kmpl"],
            23.4
        )
        and pd.isna(
            synthetic_result.loc[0, "mileage_kmkg"]
        )
    ),

    (
        "Gas fuel mileage separation",
        np.isclose(
            synthetic_result.loc[1, "mileage_kmkg"],
            30.0
        )
        and pd.isna(
            synthetic_result.loc[1, "mileage_kmpl"]
        )
    ),

    (
        "Zero mileage handling",
        pd.isna(
            synthetic_result.loc[2, "mileage_kmpl"]
        )
    ),

    (
        "Special ownership category handling",
        pd.isna(
            synthetic_result.loc[2, "owner_order"]
        )
    ),

    (
        "Automatic transmission encoding",
        np.isclose(
            synthetic_result.loc[1, "is_automatic"],
            1
        )
    ),

    (
        "Unknown transmission handling",
        pd.isna(
            synthetic_result.loc[2, "is_automatic"]
        )
    ),

    (
        "Missing engine specification handling",
        pd.isna(
            synthetic_result.loc[3, "engine_litres"]
        )
    ),

    (
        "Log kilometre transformation",
        np.isclose(
            synthetic_result.loc[0, "log_km_driven"],
            np.log1p(145500)
        )
    )

]

numerical_test_report = pd.DataFrame(
    numerical_tests,
    columns=["Test_Name", "Passed"]
)

for test_name, passed in numerical_tests:

    print(
        f"{'PASSED' if passed else 'FAILED'}: "
        f"{test_name}"
    )

numerical_test_report.to_csv(
    FEATURE_REPORT_DIR
    / "numerical_feature_tests.csv",
    index=False
)

assert numerical_test_report["Passed"].all(), (
    "Numerical feature engineering tests failed."
)

print("\nAll numerical feature tests passed.")


# ==========================================================
# 30. APPLY NUMERICAL FEATURE ENGINEERING
# ==========================================================

print("\n17. APPLY NUMERICAL FEATURE ENGINEERING")

train_numerical = add_numerical_features(
    train_features
)

test_numerical = add_numerical_features(
    test_features
)

print(
    "Training dataset:",
    train_numerical.shape
)

print(
    "Testing dataset:",
    test_numerical.shape
)

print("\nEngineered feature examples:")

print(
    train_numerical[
        ["name"] + NUMERICAL_ENGINEERED_FEATURES
    ]
    .head(10)
    .round(4)
    .to_string(index=False)
)


# ==========================================================
# 31. ENGINEERED FEATURE DESCRIPTIVE STATISTICS
# ==========================================================

print("\n18. ENGINEERED FEATURE STATISTICS")

numerical_statistics = (
    train_numerical[
        NUMERICAL_ENGINEERED_FEATURES
    ]
    .describe()
    .T
)

numerical_statistics["Skewness"] = (
    train_numerical[
        NUMERICAL_ENGINEERED_FEATURES
    ].skew()
)

numerical_statistics["Kurtosis"] = (
    train_numerical[
        NUMERICAL_ENGINEERED_FEATURES
    ].kurt()
)

numerical_statistics.to_csv(
    FEATURE_REPORT_DIR
    / "engineered_numerical_statistics.csv",
    index_label="Feature"
)

print(
    numerical_statistics.round(4)
    .to_string()
)


# ==========================================================
# 32. ENGINEERED FEATURE MISSING VALUE ANALYSIS
# ==========================================================

print("\n19. ENGINEERED FEATURE MISSING VALUES")

numerical_missing_report = pd.DataFrame({

    "Feature": NUMERICAL_ENGINEERED_FEATURES,

    "Missing_Count": [

        train_numerical[feature].isna().sum()

        for feature in NUMERICAL_ENGINEERED_FEATURES

    ],

    "Missing_Percentage": [

        train_numerical[feature].isna().mean() * 100

        for feature in NUMERICAL_ENGINEERED_FEATURES

    ]

})

numerical_missing_report["Missingness_Type"] = (
    "Missing source or unmapped value"
)

numerical_missing_report.loc[

    numerical_missing_report["Feature"].isin(
        ["mileage_kmpl", "mileage_kmkg"]
    ),

    "Missingness_Type"

] = "Includes structural missingness"

numerical_missing_report.to_csv(
    FEATURE_REPORT_DIR
    / "engineered_feature_missing_values.csv",
    index=False
)

print(
    numerical_missing_report.round(2)
    .to_string(index=False)
)


# ==========================================================
# 33. UNIT-AWARE MILEAGE COVERAGE
# ==========================================================

print("\n20. MILEAGE UNIT COVERAGE")

mileage_coverage_records = []

for unit, feature in [

    ("km/l", "mileage_kmpl"),

    ("km/kg", "mileage_kmkg")

]:

    applicable_mask = (
        train_numerical["mileage_unit"]
        .eq(unit)
        .fillna(False)
    )

    applicable_records = int(
        applicable_mask.sum()
    )

    valid_records = int(
        train_numerical.loc[
            applicable_mask,
            feature
        ].notna().sum()
    )

    structural_records = int(

        (
            train_numerical["mileage_unit"].notna()
            & ~applicable_mask
        ).sum()

    )

    unknown_unit_records = int(
        train_numerical["mileage_unit"]
        .isna()
        .sum()
    )

    coverage = (

        valid_records / applicable_records * 100

        if applicable_records > 0

        else np.nan

    )

    mileage_coverage_records.append({

        "Feature": feature,

        "Mileage_Unit": unit,

        "Applicable_Records": applicable_records,

        "Valid_Records": valid_records,

        "Missing_Applicable_Records":
            applicable_records - valid_records,

        "Other_Unit_Records": structural_records,

        "Unknown_Unit_Records": unknown_unit_records,

        "Applicable_Coverage_Percentage": coverage

    })

mileage_coverage_report = pd.DataFrame(
    mileage_coverage_records
)

mileage_coverage_report.to_csv(
    FEATURE_REPORT_DIR
    / "mileage_feature_coverage.csv",
    index=False
)

print(
    mileage_coverage_report.round(4)
    .to_string(index=False)
)


# ==========================================================
# 34. ORIGINAL VS LOG KILOMETRE DISTRIBUTION
# ==========================================================

print("\n21. KILOMETRE TRANSFORMATION ANALYSIS")

km_transformation_report = pd.DataFrame({

    "Feature": [
        "km_driven",
        "log_km_driven"
    ],

    "Skewness": [

        train_numerical["km_driven"].skew(),

        train_numerical["log_km_driven"].skew()

    ],

    "Kurtosis": [

        train_numerical["km_driven"].kurt(),

        train_numerical["log_km_driven"].kurt()

    ]

})

km_transformation_report.to_csv(
    FEATURE_REPORT_DIR
    / "km_transformation_analysis.csv",
    index=False
)

print(
    km_transformation_report.round(4)
    .to_string(index=False)
)


# ==========================================================
# 35. ENGINEERED FEATURE CORRELATION ANALYSIS
# ==========================================================

print("\n22. ENGINEERED FEATURE CORRELATIONS")

engineered_correlation_records = []

for feature in NUMERICAL_ENGINEERED_FEATURES:

    pair_data = train_numerical[
        [feature, "selling_price"]
    ].dropna()

    if (

        len(pair_data) >= 3

        and pair_data[feature].nunique() > 1

        and pair_data["selling_price"].nunique() > 1

    ):

        pearson = pair_data[feature].corr(
            pair_data["selling_price"],
            method="pearson"
        )

        spearman = pair_data[feature].corr(
            pair_data["selling_price"],
            method="spearman"
        )

        log_price_pearson = pair_data[feature].corr(
            np.log1p(pair_data["selling_price"]),
            method="pearson"
        )

    else:

        pearson = np.nan

        spearman = np.nan

        log_price_pearson = np.nan

    engineered_correlation_records.append({

        "Feature": feature,

        "Valid_Records": len(pair_data),

        "Pearson_Correlation": pearson,

        "Spearman_Correlation": spearman,

        "Log_Price_Pearson": log_price_pearson,

        "Absolute_Pearson": abs(pearson)

    })

engineered_correlation_report = pd.DataFrame(
    engineered_correlation_records
).sort_values(
    "Absolute_Pearson",
    ascending=False
)

engineered_correlation_report.to_csv(
    FEATURE_REPORT_DIR
    / "engineered_feature_correlations.csv",
    index=False
)

print(
    engineered_correlation_report.round(4)
    .to_string(index=False)
)


# ==========================================================
# 36. EXTREME ENGINEERED FEATURE AUDIT
# ==========================================================

print("\n23. EXTREME ENGINEERED FEATURE AUDIT")

audit_features = [

    "annual_km_estimate",

    "power_density",

    "torque_density",

    "rpm_range"

]

extreme_feature_records = []

for feature in audit_features:

    extreme_records = (
        train_numerical
        .dropna(subset=[feature])
        .nlargest(10, feature)
    )

    for _, record in extreme_records.iterrows():

        extreme_feature_records.append({

            "Feature": feature,

            "Name": record["name"],

            "Year": record["year"],

            "Kilometres": record["km_driven"],

            "Engine_CC": record["engine_cc"],

            "Maximum_Power_BHP":
                record["max_power_bhp"],

            "Torque_NM": record["torque_nm"],

            "RPM_Min": record["torque_rpm_min"],

            "RPM_Max": record["torque_rpm_max"],

            "Engineered_Value": record[feature]

        })

extreme_feature_report = pd.DataFrame(
    extreme_feature_records
)

extreme_feature_report.to_csv(
    FEATURE_REPORT_DIR
    / "extreme_engineered_feature_records.csv",
    index=False
)

print(
    extreme_feature_report[
        ["Feature", "Name", "Engineered_Value"]
    ].round(4).to_string(index=False)
)

print(
    "\nExtreme observations are reported "
    "for investigation only."
)


# ==========================================================
# 37. FEATURE REDUNDANCY ANALYSIS
# ==========================================================

print("\n24. FEATURE REDUNDANCY ANALYSIS")

comparison_pairs = [

    ("year", "vehicle_age"),

    ("km_driven", "log_km_driven"),

    ("engine_cc", "engine_litres"),

    ("torque_rpm_min", "rpm_midpoint"),

    ("torque_rpm_max", "rpm_midpoint"),

    ("max_power_bhp", "power_density"),

    ("torque_nm", "torque_density")

]

redundancy_records = []

for original, engineered in comparison_pairs:

    pair_data = train_numerical[
        [original, engineered]
    ].dropna()

    pearson = pair_data[original].corr(
        pair_data[engineered]
    )

    spearman = pair_data[original].corr(
        pair_data[engineered],
        method="spearman"
    )

    redundancy_records.append({

        "Original_Feature": original,

        "Engineered_Feature": engineered,

        "Pearson_Correlation": pearson,

        "Spearman_Correlation": spearman,

        "Valid_Records": len(pair_data),

        "Exact_Linear_Redundancy":

            bool(
                np.isclose(
                    abs(pearson),
                    1.0,
                    atol=1e-10,
                    rtol=0
                )
            )

    })

redundancy_report = pd.DataFrame(
    redundancy_records
)

redundancy_report.to_csv(
    FEATURE_REPORT_DIR
    / "engineered_feature_redundancy.csv",
    index=False
)

print(
    redundancy_report.round(4)
    .to_string(index=False)
)

print(
    "\nRedundant representations will be "
    "controlled during model feature selection."
)


# ==========================================================
# 38. FEATURE VALIDATION FUNCTION
# ==========================================================

def validate_numerical_features(
    original,
    transformed,
    dataset_name
):

    assert len(original) == len(transformed)

    pd.testing.assert_frame_equal(

        original,

        transformed[original.columns]

    )

    assert transformed.columns.is_unique

    assert set(
        NUMERICAL_ENGINEERED_FEATURES
    ).issubset(
        transformed.columns
    )

    numerical_values = transformed[
        NUMERICAL_ENGINEERED_FEATURES
    ].to_numpy(dtype=float)

    assert not np.isinf(
        numerical_values
    ).any()

    nonnegative_features = [

        "vehicle_age",

        "log_km_driven",

        "annual_km_estimate",

        "engine_litres",

        "power_density",

        "torque_density",

        "rpm_range",

        "rpm_midpoint",

        "mileage_kmpl",

        "mileage_kmkg"

    ]

    for feature in nonnegative_features:

        assert (

            transformed[feature].dropna() >= 0

        ).all(), f"Negative values in {feature}"

    # A vehicle cannot simultaneously have both
    # mileage units in the source dataset.

    assert not (

        transformed["mileage_kmpl"].notna()

        & transformed["mileage_kmkg"].notna()

    ).any()

    assert set(

        transformed["is_automatic"]
        .dropna()
        .unique()

    ).issubset({0, 1})

    assert set(

        transformed["owner_order"]
        .dropna()
        .unique()

    ).issubset({1, 2, 3, 4})

    print(
        f"{dataset_name} numerical validation passed."
    )


# ==========================================================
# 39. VALIDATE TRAINING AND TESTING FEATURES
# ==========================================================

print("\n25. NUMERICAL FEATURE VALIDATION")

validate_numerical_features(

    train_features,

    train_numerical,

    "Training"

)

validate_numerical_features(

    test_features,

    test_numerical,

    "Testing"

)

assert list(train_numerical.columns) == list(
    test_numerical.columns
)

assert train_numerical.shape[1] == (

    train_features.shape[1]

    + len(NUMERICAL_ENGINEERED_FEATURES)

)

print("Original data preserved.")

print("Training and testing schemas match.")

print("No infinite engineered values detected.")

print("Mileage units remain separated.")

print("All numerical validation checks passed.")


# ==========================================================
# 40. SAVE NUMERICAL FEATURE DATASETS
# ==========================================================

TRAIN_NUMERICAL_PATH = (

    PROCESSED_DIR

    / "train_numerical_features.csv"

)

TEST_NUMERICAL_PATH = (

    PROCESSED_DIR

    / "test_numerical_features.csv"

)

train_numerical.to_csv(

    TRAIN_NUMERICAL_PATH,

    index=False

)

test_numerical.to_csv(

    TEST_NUMERICAL_PATH,

    index=False

)

print("\n26. NUMERICAL FEATURE DATASETS SAVED")

print(TRAIN_NUMERICAL_PATH)

print(TEST_NUMERICAL_PATH)


# ==========================================================
# 41. NUMERICAL FEATURE DICTIONARY
# ==========================================================

numerical_feature_dictionary = pd.DataFrame(

    [

        (
            "vehicle_age",
            "Reference year minus manufacturing year",
            "Years",
            "Reference-year proxy"
        ),

        (
            "log_km_driven",
            "Natural logarithm of 1 + kilometres",
            "Log scale",
            "Nonlinear usage transformation"
        ),

        (
            "annual_km_estimate",
            "Kilometres divided by max(reference age, 1)",
            "km/year",
            "Estimated usage intensity"
        ),

        (
            "engine_litres",
            "Engine CC divided by 1000",
            "Litres",
            "Alternative engine capacity representation"
        ),

        (
            "power_density",
            "Maximum power divided by engine litres",
            "bhp/litre",
            "Specific engine power"
        ),

        (
            "torque_density",
            "Torque divided by engine litres",
            "Nm/litre",
            "Specific engine torque"
        ),

        (
            "rpm_range",
            "Maximum RPM minus minimum RPM",
            "RPM",
            "Torque operating range"
        ),

        (
            "rpm_midpoint",
            "Average of minimum and maximum RPM",
            "RPM",
            "Torque operating midpoint"
        ),

        (
            "mileage_kmpl",
            "Mileage where unit is km/l",
            "km/l",
            "Liquid fuel mileage"
        ),

        (
            "mileage_kmkg",
            "Mileage where unit is km/kg",
            "km/kg",
            "Gas fuel mileage"
        ),

        (
            "owner_order",
            "Ownership category mapped from 1 to 4",
            "Ordinal",
            "Ownership history"
        ),

        (
            "is_automatic",
            "Automatic = 1; Manual = 0",
            "Binary",
            "Transmission representation"
        )

    ],

    columns=[

        "Feature",

        "Calculation",

        "Unit",

        "Description"

    ]

)

numerical_feature_dictionary.to_csv(

    FEATURE_REPORT_DIR

    / "numerical_feature_dictionary.csv",

    index=False

)


# ==========================================================
# 42. NUMERICAL FEATURE ENGINEERING SUMMARY
# ==========================================================

numerical_feature_summary = pd.DataFrame({

    "Metric": [

        "Reference Year",

        "Training Records",

        "Testing Records",

        "Columns Before Numerical Engineering",

        "New Numerical Features",

        "Total Columns",

        "Numerical Feature Tests",

        "Passed Numerical Feature Tests",

        "Infinite Engineered Values",

        "Exact Linear Redundancy Pairs",

        "Records Removed"

    ],

    "Value": [

        REFERENCE_YEAR,

        len(train_numerical),

        len(test_numerical),

        train_features.shape[1],

        len(NUMERICAL_ENGINEERED_FEATURES),

        train_numerical.shape[1],

        len(numerical_test_report),

        numerical_test_report["Passed"].sum(),

        np.isinf(

            train_numerical[
                NUMERICAL_ENGINEERED_FEATURES
            ].to_numpy(dtype=float)

        ).sum(),

        redundancy_report[
            "Exact_Linear_Redundancy"
        ].sum(),

        0

    ]

})

numerical_feature_summary.to_csv(

    FEATURE_REPORT_DIR

    / "numerical_feature_engineering_summary.csv",

    index=False

)

print("\n27. NUMERICAL FEATURE ENGINEERING SUMMARY")

print(

    numerical_feature_summary.to_string(
        index=False
    )

)


# ==========================================================
# 43. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 75)

print(
    "PHASE 4 - PART 2 COMPLETED SUCCESSFULLY"
)

print("=" * 75)

print("\nNew numerical features:")

for feature in NUMERICAL_ENGINEERED_FEATURES:

    print("-", feature)

print(
    "\nTraining dataset:",
    train_numerical.shape
)

print(
    "Testing dataset:",
    test_numerical.shape
)

print("\nNo vehicle records removed.")

print("No original columns removed.")

print("No permanent imputation performed.")

print("No target-derived predictors created.")

print("No predictive model trained.")

print("Structural mileage missingness preserved.")

print("\nReports saved to:")

print(FEATURE_REPORT_DIR)

print("\nNEXT PART:")

print(
    "MISSING VALUE INDICATORS "
    "AND CATEGORICAL HANDLING"
)

print("=" * 75)

# ==========================================================
# PHASE 4 - PART 3
# MISSING VALUE INDICATORS AND CATEGORICAL HANDLING
# Intelligent Used Car Price Prediction
# Level: MSc Data Science
# ==========================================================

print("\n" + "=" * 75)
print("PHASE 4 - PART 3: MISSING VALUES AND CATEGORICAL HANDLING")
print("=" * 75)


# ==========================================================
# 44. ADDITIONAL SPECIFICATION QUALITY AUDIT
# ==========================================================

print("\n28. ADDITIONAL SPECIFICATION QUALITY AUDIT")

quality_audit = train_numerical.copy()

# These thresholds are investigation flags,
# not manufacturer-verified specification limits.

quality_audit["High_Torque_Density"] = (
    quality_audit["torque_density"] > 400
)

quality_audit["High_Power_Density"] = (
    quality_audit["power_density"] > 200
)

quality_audit["High_Annual_Usage"] = (
    quality_audit["annual_km_estimate"] > 100000
)

quality_flags = [
    "High_Torque_Density",
    "High_Power_Density",
    "High_Annual_Usage"
]

suspicious_mask = quality_audit[
    quality_flags
].any(axis=1)

audit_columns = [
    "name",
    "year",
    "fuel",
    "km_driven",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "power_density",
    "torque_density",
    "annual_km_estimate"
] + quality_flags

suspicious_engineered_records = (
    quality_audit.loc[
        suspicious_mask,
        audit_columns
    ].copy()
)

suspicious_engineered_records.to_csv(
    FEATURE_REPORT_DIR
    / "suspicious_engineered_specifications.csv",
    index=False
)

print(
    suspicious_engineered_records
    .round(4)
    .to_string(index=False)
)

print(
    "\nSuspicious training records:",
    len(suspicious_engineered_records)
)

print(
    "No measurements automatically changed."
)


# ==========================================================
# 45. INSPECT ORIGINAL TORQUE VALUES
# ==========================================================

print("\n29. ORIGINAL TORQUE SPECIFICATION AUDIT")

raw_extracted_path = (
    PROCESSED_DIR / "extracted_car_data.csv"
)

if raw_extracted_path.exists():

    raw_extracted = pd.read_csv(
        raw_extracted_path
    )

    suspicious_torque_names = (
        quality_audit.loc[
            quality_audit["High_Torque_Density"],
            "name"
        ].unique()
    )

    raw_audit_columns = [
        "name",
        "year",
        "km_driven",
        "engine",
        "max_power",
        "torque",
        "engine_cc",
        "torque_nm"
    ]

    raw_torque_audit = raw_extracted.loc[
        raw_extracted["name"].isin(
            suspicious_torque_names
        ),
        raw_audit_columns
    ].copy()

    raw_torque_audit.to_csv(
        FEATURE_REPORT_DIR
        / "original_suspicious_torque_records.csv",
        index=False
    )

    print(
        raw_torque_audit.to_string(index=False)
    )

else:

    print(
        "Original extracted dataset unavailable."
    )


# ==========================================================
# 46. MISSING INDICATOR CONFIGURATION
# ==========================================================

MISSING_INDICATOR_FEATURES = [
    "engine_missing",
    "power_missing",
    "torque_missing",
    "rpm_missing",
    "seats_missing",
    "mileage_missing",
    "mileage_unit_unknown",
    "mileage_kmpl_applicable",
    "mileage_kmkg_applicable",
    "owner_order_missing",
    "is_test_drive_car",
    "missing_specification_count"
]


# ==========================================================
# 47. REUSABLE MISSING INDICATOR FUNCTION
# ==========================================================

def add_missing_indicators(dataset):

    result = dataset.copy()

    result["engine_missing"] = (
        result["engine_cc"]
        .isna()
        .astype("int8")
    )

    result["power_missing"] = (
        result["max_power_bhp"]
        .isna()
        .astype("int8")
    )

    result["torque_missing"] = (
        result["torque_nm"]
        .isna()
        .astype("int8")
    )

    result["rpm_missing"] = (
        result["torque_rpm_min"].isna()
        | result["torque_rpm_max"].isna()
    ).astype("int8")

    result["seats_missing"] = (
        result["seats"]
        .isna()
        .astype("int8")
    )

    result["mileage_missing"] = (
        result["mileage_value"]
        .isna()
        .astype("int8")
    )

    mileage_unit = (
        result["mileage_unit"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    result["mileage_unit_unknown"] = (
        ~mileage_unit.isin(
            ["km/l", "km/kg"]
        )
    ).astype("int8")

    result["mileage_kmpl_applicable"] = (
        mileage_unit.eq("km/l")
        .fillna(False)
        .astype("int8")
    )

    result["mileage_kmkg_applicable"] = (
        mileage_unit.eq("km/kg")
        .fillna(False)
        .astype("int8")
    )

    result["owner_order_missing"] = (
        result["owner_order"]
        .isna()
        .astype("int8")
    )

    result["is_test_drive_car"] = (
        result["owner"]
        .eq("Test Drive Car")
        .fillna(False)
        .astype("int8")
    )

    specification_indicators = [
        "engine_missing",
        "power_missing",
        "torque_missing",
        "rpm_missing",
        "seats_missing",
        "mileage_missing"
    ]

    result["missing_specification_count"] = (
        result[specification_indicators]
        .sum(axis=1)
        .astype("int8")
    )

    return result


# ==========================================================
# 48. APPLY MISSING INDICATORS
# ==========================================================

print("\n30. APPLY MISSING INDICATORS")

train_indicators = add_missing_indicators(
    train_numerical
)

test_indicators = add_missing_indicators(
    test_numerical
)

print(
    "Training dataset:",
    train_indicators.shape
)

print(
    "Testing dataset:",
    test_indicators.shape
)

print(
    train_indicators[
        ["name"] + MISSING_INDICATOR_FEATURES
    ].head(10).to_string(index=False)
)


# ==========================================================
# 49. MISSING INDICATOR DISTRIBUTION
# ==========================================================

print("\n31. MISSING INDICATOR DISTRIBUTION")

indicator_records = []

for feature in MISSING_INDICATOR_FEATURES:

    positive_count = int(
        (train_indicators[feature] > 0).sum()
    )

    indicator_records.append({

        "Feature": feature,

        "Positive_Records": positive_count,

        "Zero_Records": int(
            (train_indicators[feature] == 0).sum()
        ),

        "Positive_Percentage":
            positive_count
            / len(train_indicators)
            * 100,

        "Unique_Values":
            train_indicators[feature].nunique(),

        "Minimum":
            train_indicators[feature].min(),

        "Maximum":
            train_indicators[feature].max()

    })

indicator_report = pd.DataFrame(
    indicator_records
)

indicator_report.to_csv(
    FEATURE_REPORT_DIR
    / "missing_indicator_distribution.csv",
    index=False
)

print(
    indicator_report.round(4)
    .to_string(index=False)
)


# ==========================================================
# 50. MISSING SPECIFICATION COUNT ANALYSIS
# ==========================================================

print("\n32. MISSING SPECIFICATION COUNT ANALYSIS")

specification_count_report = (
    train_indicators[
        "missing_specification_count"
    ]
    .value_counts()
    .sort_index()
    .rename_axis("Missing_Specification_Count")
    .reset_index(name="Records")
)

specification_count_report["Percentage"] = (
    specification_count_report["Records"]
    / len(train_indicators)
    * 100
).round(4)

specification_count_report.to_csv(
    FEATURE_REPORT_DIR
    / "missing_specification_count_analysis.csv",
    index=False
)

print(
    specification_count_report
    .to_string(index=False)
)


# ==========================================================
# 51. CATEGORICAL FEATURE CONFIGURATION
# ==========================================================

CATEGORICAL_FEATURES = [
    "name",
    "brand",
    "model",
    "variant",
    "brand_model",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage_unit"
]

# Candidate thresholds for later experiments.
# No category grouping is performed here.

RARE_CATEGORY_THRESHOLDS = [
    2,
    5,
    10,
    20
]


# ==========================================================
# 52. CATEGORICAL NORMALIZATION FUNCTION
# ==========================================================

def normalize_categorical_features(dataset):

    result = dataset.copy()

    for feature in CATEGORICAL_FEATURES:

        values = (
            result[feature]
            .astype("string")
            .str.strip()
            .str.replace(
                r"\s+",
                " ",
                regex=True
            )
        )

        values = values.replace(
            "",
            pd.NA
        )

        # Preserve missing values for later pipelines.
        result[feature] = values

    return result


# ==========================================================
# 53. APPLY CATEGORICAL NORMALIZATION
# ==========================================================

print("\n33. CATEGORICAL NORMALIZATION")

train_categorical = normalize_categorical_features(
    train_indicators
)

test_categorical = normalize_categorical_features(
    test_indicators
)

print(
    "Categorical normalization completed."
)


# ==========================================================
# 54. CATEGORICAL CARDINALITY ANALYSIS
# ==========================================================

print("\n34. ADVANCED CATEGORICAL CARDINALITY")

advanced_cardinality_records = []

for feature in CATEGORICAL_FEATURES:

    counts = (
        train_categorical[feature]
        .value_counts(dropna=True)
    )

    advanced_cardinality_records.append({

        "Feature": feature,

        "Unique_Categories": len(counts),

        "Missing_Records": int(
            train_categorical[feature]
            .isna()
            .sum()
        ),

        "Singleton_Categories": int(
            (counts == 1).sum()
        ),

        "Categories_Below_Five": int(
            (counts < 5).sum()
        ),

        "Records_In_Rare_Categories": int(
            counts[counts < 5].sum()
        ),

        "Most_Frequent_Category":
            counts.index[0]
            if len(counts) else None,

        "Most_Frequent_Count":
            int(counts.iloc[0])
            if len(counts) else 0

    })

advanced_cardinality_report = pd.DataFrame(
    advanced_cardinality_records
)

advanced_cardinality_report.to_csv(
    FEATURE_REPORT_DIR
    / "advanced_categorical_cardinality.csv",
    index=False
)

print(
    advanced_cardinality_report
    .to_string(index=False)
)


# ==========================================================
# 55. RARE CATEGORY THRESHOLD EXPERIMENT
# ==========================================================

print("\n35. RARE CATEGORY THRESHOLD ANALYSIS")

rare_category_records = []

for feature in CATEGORICAL_FEATURES:

    counts = (
        train_categorical[feature]
        .value_counts(dropna=True)
    )

    for threshold in RARE_CATEGORY_THRESHOLDS:

        rare_counts = counts[
            counts < threshold
        ]

        frequent_counts = counts[
            counts >= threshold
        ]

        rare_records = int(
            rare_counts.sum()
        )

        rare_category_records.append({

            "Feature": feature,

            "Minimum_Frequency": threshold,

            "Original_Categories": len(counts),

            "Rare_Categories": len(rare_counts),

            "Frequent_Categories":
                len(frequent_counts),

            "Affected_Records": rare_records,

            "Affected_Percentage":
                rare_records
                / len(train_categorical)
                * 100,

            "Estimated_Grouped_Categories":
                len(frequent_counts)
                + int(len(rare_counts) > 0)

        })

rare_threshold_report = pd.DataFrame(
    rare_category_records
)

rare_threshold_report.to_csv(
    FEATURE_REPORT_DIR
    / "rare_category_threshold_analysis.csv",
    index=False
)

print(
    rare_threshold_report.round(4)
    .to_string(index=False)
)

print(
    "\nNo rare categories permanently grouped."
)

print(
    "Grouping thresholds will be evaluated "
    "within cross-validation."
)


# ==========================================================
# 56. CATEGORICAL FREQUENCY REPORT
# ==========================================================

print("\n36. CATEGORICAL FREQUENCY REPORT")

category_frequency_records = []

for feature in CATEGORICAL_FEATURES:

    counts = (
        train_categorical[feature]
        .value_counts(dropna=False)
    )

    for category, count in counts.items():

        category_frequency_records.append({

            "Feature": feature,

            "Category":
                "<MISSING>"
                if pd.isna(category)
                else str(category),

            "Count": int(count),

            "Percentage":
                count
                / len(train_categorical)
                * 100

        })

category_frequency_report = pd.DataFrame(
    category_frequency_records
)

category_frequency_report.to_csv(
    FEATURE_REPORT_DIR
    / "categorical_frequency_report.csv",
    index=False
)


# ==========================================================
# 57. STRUCTURAL MILEAGE MISSINGNESS ANALYSIS
# ==========================================================

print("\n37. STRUCTURAL MILEAGE MISSINGNESS")

mileage_missingness_records = []

for feature, applicability_feature in [

    (
        "mileage_kmpl",
        "mileage_kmpl_applicable"
    ),

    (
        "mileage_kmkg",
        "mileage_kmkg_applicable"
    )

]:

    applicable = (
        train_categorical[
            applicability_feature
        ].eq(1)
    )

    unknown_unit = (
        train_categorical[
            "mileage_unit_unknown"
        ].eq(1)
    )

    not_applicable = (
        ~applicable
        & ~unknown_unit
    )

    missing_applicable = (
        applicable
        & train_categorical[feature].isna()
    )

    valid_applicable = (
        applicable
        & train_categorical[feature].notna()
    )

    mileage_missingness_records.append({

        "Feature": feature,

        "Valid_Applicable":
            int(valid_applicable.sum()),

        "Missing_Applicable":
            int(missing_applicable.sum()),

        "Structurally_Not_Applicable":
            int(not_applicable.sum()),

        "Unknown_Unit":
            int(unknown_unit.sum()),

        "Total_Records":
            len(train_categorical)

    })

mileage_missingness_report = pd.DataFrame(
    mileage_missingness_records
)

mileage_missingness_report.to_csv(
    FEATURE_REPORT_DIR
    / "structural_mileage_missingness.csv",
    index=False
)

print(
    mileage_missingness_report
    .to_string(index=False)
)


# ==========================================================
# 58. AUTOMATED FEATURE VALIDATION
# ==========================================================

print("\n38. FEATURE VALIDATION")

def validate_indicator_features(
    original,
    transformed,
    dataset_name
):

    assert len(original) == len(transformed)

    assert transformed.columns.is_unique

    assert transformed[
        MISSING_INDICATOR_FEATURES
    ].notna().all().all()

    binary_features = [
        feature
        for feature in MISSING_INDICATOR_FEATURES
        if feature != "missing_specification_count"
    ]

    for feature in binary_features:

        assert set(
            transformed[feature].unique()
        ).issubset({0, 1})

    assert transformed[
        "missing_specification_count"
    ].between(0, 6).all()

    # Confirm original numeric data and target
    # have not been modified.

    unchanged_columns = [
        column
        for column in original.columns
        if column not in CATEGORICAL_FEATURES
    ]

    pd.testing.assert_frame_equal(
        original[unchanged_columns],
        transformed[unchanged_columns]
    )

    # Exactly one mileage applicability state.

    mileage_states = (

        transformed[
            "mileage_kmpl_applicable"
        ]

        + transformed[
            "mileage_kmkg_applicable"
        ]

        + transformed[
            "mileage_unit_unknown"
        ]

    )

    assert mileage_states.eq(1).all()

    assert transformed[
        "engine_missing"
    ].eq(
        original["engine_cc"].isna().astype(int)
    ).all()

    assert transformed[
        "torque_missing"
    ].eq(
        original["torque_nm"].isna().astype(int)
    ).all()

    assert transformed[
        "power_missing"
    ].eq(
        original["max_power_bhp"].isna().astype(int)
    ).all()

    assert transformed[
        "mileage_missing"
    ].eq(
        original["mileage_value"].isna().astype(int)
    ).all()

    assert transformed.loc[
        transformed[
            "mileage_kmpl_applicable"
        ].eq(0),
        "mileage_kmpl"
    ].isna().all()

    assert transformed.loc[
        transformed[
            "mileage_kmkg_applicable"
        ].eq(0),
        "mileage_kmkg"
    ].isna().all()

    print(
        f"{dataset_name} validation passed."
    )


validate_indicator_features(
    train_numerical,
    train_categorical,
    "Training"
)

validate_indicator_features(
    test_numerical,
    test_categorical,
    "Testing"
)

assert list(train_categorical.columns) == list(
    test_categorical.columns
)

assert train_categorical.shape[1] == (
    train_numerical.shape[1]
    + len(MISSING_INDICATOR_FEATURES)
)

assert "selling_price" not in (
    MISSING_INDICATOR_FEATURES
    + CATEGORICAL_FEATURES
)

print("Record counts preserved.")

print("Original numerical data preserved.")

print("Target values unchanged.")

print("Mileage applicability validation passed.")

print("Training and testing schemas match.")


# ==========================================================
# 59. SAVE INTERMEDIATE FEATURE DATASETS
# ==========================================================

TRAIN_INDICATOR_PATH = (
    PROCESSED_DIR
    / "train_indicator_features.csv"
)

TEST_INDICATOR_PATH = (
    PROCESSED_DIR
    / "test_indicator_features.csv"
)

train_categorical.to_csv(
    TRAIN_INDICATOR_PATH,
    index=False
)

test_categorical.to_csv(
    TEST_INDICATOR_PATH,
    index=False
)

print("\n39. FEATURE DATASETS SAVED")

print(TRAIN_INDICATOR_PATH)

print(TEST_INDICATOR_PATH)


# ==========================================================
# 60. FEATURE ENGINEERING SUMMARY
# ==========================================================

indicator_summary = pd.DataFrame({

    "Metric": [

        "Training Records",

        "Testing Records",

        "Previous Columns",

        "New Indicator Features",

        "Total Columns",

        "Categorical Features Analyzed",

        "Rare Category Thresholds Evaluated",

        "Suspicious Specification Records",

        "Missing Indicator Cells",

        "Records Removed",

        "Permanent Imputation Performed",

        "Permanent Rare Grouping Performed"

    ],

    "Value": [

        len(train_categorical),

        len(test_categorical),

        train_numerical.shape[1],

        len(MISSING_INDICATOR_FEATURES),

        train_categorical.shape[1],

        len(CATEGORICAL_FEATURES),

        len(RARE_CATEGORY_THRESHOLDS),

        len(suspicious_engineered_records),

        int(
            train_categorical[
                MISSING_INDICATOR_FEATURES
            ].isna().sum().sum()
        ),

        0,

        False,

        False

    ]

})

indicator_summary.to_csv(
    FEATURE_REPORT_DIR
    / "indicator_feature_engineering_summary.csv",
    index=False
)

print("\n40. FEATURE ENGINEERING SUMMARY")

print(
    indicator_summary.to_string(index=False)
)


# ==========================================================
# 61. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 75)

print(
    "PHASE 4 - PART 3 COMPLETED SUCCESSFULLY"
)

print("=" * 75)

print("\nNew indicator features:")

for feature in MISSING_INDICATOR_FEATURES:

    print("-", feature)

print(
    "\nTraining dataset:",
    train_categorical.shape
)

print(
    "Testing dataset:",
    test_categorical.shape
)

print("\nNo records removed.")

print("No target-derived predictors created.")

print("No permanent imputation performed.")

print("No permanent rare category grouping performed.")

print("No predictive model trained.")

print("\nReports saved to:")

print(FEATURE_REPORT_DIR)

print("\nNEXT PART:")

print("REUSABLE SCIKIT-LEARN PREPROCESSING PIPELINES")

print("=" * 75)
