
# ==========================================================
# Project: Intelligent Used Car Price Prediction
# Phase 3: Exploratory Data Analysis
# Part 1: Dataset Splitting and Descriptive Analysis
# Level: MSc Data Science
# ==========================================================


# ==========================================================
# 1. IMPORT REQUIRED LIBRARIES
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split


# ==========================================================
# 2. DISPLAY AND VISUALIZATION CONFIGURATION
# ==========================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120


# ==========================================================
# 3. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validated_car_data.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = PROJECT_ROOT / "reports"

FIGURE_DIR = REPORT_DIR / "figures"

EDA_REPORT_DIR = REPORT_DIR / "eda"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

EDA_REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 4. LOAD VALIDATED DATASET
# ==========================================================

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("INTELLIGENT USED CAR PRICE PREDICTION")
print("PHASE 3: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

print("\n1. VALIDATED DATASET")

print("Dataset shape:", df.shape)

print("\nFirst five records:")

print(df.head())


# ==========================================================
# 5. DATASET INTEGRITY CHECK
# ==========================================================

assert df["selling_price"].notna().all(), (
    "Missing target values detected"
)

assert (df["selling_price"] > 0).all(), (
    "Invalid selling prices detected"
)

assert df.duplicated().sum() == 0, (
    "Duplicate records detected"
)

print("\n2. DATASET INTEGRITY CHECK")

print("Dataset integrity checks passed.")


# ==========================================================
# 6. TRAIN-TEST SPLIT
# ==========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    shuffle=True
)

# Verify that no original row appears in both sets

assert len(
    set(train_df.index)
    & set(test_df.index)
) == 0, (
    "Training and testing datasets overlap"
)

assert len(train_df) + len(test_df) == len(df), (
    "Dataset splitting count mismatch"
)

print("\n3. TRAIN-TEST SPLIT")

print("Original dataset:", df.shape)

print("Training dataset:", train_df.shape)

print("Testing dataset:", test_df.shape)

print("Random state:", RANDOM_STATE)


# ==========================================================
# 7. SAVE TRAINING AND TESTING DATASETS
# ==========================================================

train_df.to_csv(
    PROCESSED_DIR / "train_car_data.csv",
    index=False
)

test_df.to_csv(
    PROCESSED_DIR / "test_car_data.csv",
    index=False
)

print("\nTraining and testing datasets saved.")

# Use only training data for model-development EDA

eda_df = train_df.copy()


# ==========================================================
# 8. DATASET INFORMATION
# ==========================================================

print("\n4. TRAINING DATASET INFORMATION")

eda_df.info()

print("\nColumn names:")

print(eda_df.columns.tolist())

print("\nData types:")

print(eda_df.dtypes)


# ==========================================================
# 9. IDENTIFY FEATURE TYPES
# ==========================================================

numerical_columns = (
    eda_df.select_dtypes(
        include=np.number
    ).columns.tolist()
)

categorical_columns = (
    eda_df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
)

numerical_features = [
    column
    for column in numerical_columns
    if column != "selling_price"
]

print("\n5. FEATURE CLASSIFICATION")

print("\nNumerical predictors:")

print(numerical_features)

print("\nCategorical predictors:")

print(categorical_columns)

print("\nTarget variable: selling_price")

print(
    "\nNumber of numerical predictors:",
    len(numerical_features)
)

print(
    "Number of categorical predictors:",
    len(categorical_columns)
)


# ==========================================================
# 10. NUMERICAL DESCRIPTIVE STATISTICS
# ==========================================================

numerical_summary = (
    eda_df[numerical_columns]
    .describe()
    .T
)

numerical_summary["variance"] = (
    eda_df[numerical_columns].var()
)

numerical_summary["skewness"] = (
    eda_df[numerical_columns].skew()
)

numerical_summary["kurtosis"] = (
    eda_df[numerical_columns].kurt()
)

print("\n6. NUMERICAL DESCRIPTIVE STATISTICS")

print(
    numerical_summary.round(2)
)

numerical_summary.to_csv(
    EDA_REPORT_DIR / "numerical_statistics.csv",
    index_label="Feature"
)


# ==========================================================
# 11. CATEGORICAL DESCRIPTIVE STATISTICS
# ==========================================================

categorical_summary = (
    eda_df[categorical_columns]
    .describe()
    .T
)

print("\n7. CATEGORICAL DESCRIPTIVE STATISTICS")

print(categorical_summary)

categorical_summary.to_csv(
    EDA_REPORT_DIR / "categorical_statistics.csv",
    index_label="Feature"
)


# ==========================================================
# 12. MISSING VALUE ANALYSIS
# ==========================================================

missing_report = pd.DataFrame({

    "Missing_Count":
        eda_df.isna().sum(),

    "Missing_Percentage":
        (eda_df.isna().mean() * 100).round(2)

})

missing_report = missing_report.sort_values(
    by="Missing_Count",
    ascending=False
)

print("\n8. TRAINING DATA MISSING VALUES")

print(missing_report)

missing_report.to_csv(
    EDA_REPORT_DIR / "training_missing_values.csv",
    index_label="Feature"
)


# ==========================================================
# 13. UNIQUE VALUE ANALYSIS
# ==========================================================

unique_report = pd.DataFrame({

    "Unique_Values":
        eda_df.nunique(),

    "Data_Type":
        eda_df.dtypes.astype(str)

})

print("\n9. UNIQUE VALUE ANALYSIS")

print(unique_report)

unique_report.to_csv(
    EDA_REPORT_DIR / "unique_value_analysis.csv",
    index_label="Feature"
)


# ==========================================================
# 14. TARGET VARIABLE ANALYSIS
# ==========================================================

target = eda_df["selling_price"]

target_summary = pd.DataFrame({

    "Metric": [
        "Count",
        "Mean",
        "Median",
        "Mode",
        "Minimum",
        "Maximum",
        "Standard Deviation",
        "Variance",
        "Skewness",
        "Kurtosis",
        "First Quartile",
        "Third Quartile",
        "Interquartile Range"
    ],

    "Value": [
        target.count(),
        target.mean(),
        target.median(),
        target.mode().iloc[0],
        target.min(),
        target.max(),
        target.std(),
        target.var(),
        target.skew(),
        target.kurt(),
        target.quantile(0.25),
        target.quantile(0.75),
        target.quantile(0.75)
        - target.quantile(0.25)
    ]

})

print("\n10. SELLING PRICE STATISTICS")

print(
    target_summary.round(2)
    .to_string(index=False)
)

target_summary.to_csv(
    EDA_REPORT_DIR / "target_statistics.csv",
    index=False
)


# ==========================================================
# 15. CATEGORICAL FEATURE DISTRIBUTIONS
# ==========================================================

category_features = [
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage_unit"
]

for feature in category_features:

    print(f"\nDistribution of {feature}:")

    distribution = pd.DataFrame({

        "Count":
            eda_df[feature].value_counts(
                dropna=False
            ),

        "Percentage":
            (
                eda_df[feature].value_counts(
                    normalize=True,
                    dropna=False
                ) * 100
            ).round(2)

    })

    print(distribution)

    distribution.to_csv(
        EDA_REPORT_DIR
        / f"{feature}_distribution.csv",
        index_label=feature
    )


# ==========================================================
# 16. DATASET SPLIT SUMMARY
# ==========================================================

split_summary = pd.DataFrame({

    "Dataset": [
        "Full Dataset",
        "Training Dataset",
        "Testing Dataset"
    ],

    "Records": [
        len(df),
        len(train_df),
        len(test_df)
    ],

    "Percentage": [
        100,
        round(len(train_df) / len(df) * 100, 2),
        round(len(test_df) / len(df) * 100, 2)
    ]

})

print("\n11. DATASET SPLIT SUMMARY")

print(
    split_summary.to_string(index=False)
)

split_summary.to_csv(
    EDA_REPORT_DIR / "dataset_split_summary.csv",
    index=False
)


# ==========================================================
# 17. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 70)

print("PHASE 3 - PART 1 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\nEDA performed using training data only.")

print("\nTesting dataset reserved for final evaluation.")

print("\nEDA reports saved to:")

print(EDA_REPORT_DIR)

# ==========================================================
# PHASE 3 - PART 2: UNIVARIATE ANALYSIS
# ==========================================================

from matplotlib.ticker import FuncFormatter

print("\n" + "=" * 70)
print("PHASE 3 - PART 2: UNIVARIATE ANALYSIS")
print("=" * 70)


# ==========================================================
# 18. VISUALIZATION CONFIGURATION
# ==========================================================

UNIVARIATE_DIR = FIGURE_DIR / "univariate"

UNIVARIATE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(
    style="whitegrid",
    palette="deep"
)

plt.rcParams["figure.figsize"] = (10, 6)

plt.rcParams["figure.dpi"] = 120

plt.rcParams["axes.titlesize"] = 15

plt.rcParams["axes.labelsize"] = 12

plt.rcParams["font.size"] = 11

generated_figures = []


# ==========================================================
# 19. FUNCTION TO SAVE FIGURES
# ==========================================================

def save_figure(filename):

    path = UNIVARIATE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    generated_figures.append(filename)

    print(f"Figure saved: {filename}")


# ==========================================================
# 20. PRICE FORMATTER
# ==========================================================

def price_formatter(value, position):

    return f"{value / 100000:.1f}L"


# ==========================================================
# 21. SELLING PRICE DISTRIBUTION
# ==========================================================

print("\n12. SELLING PRICE DISTRIBUTION")

plt.figure(figsize=(11, 6))

sns.histplot(
    data=eda_df,
    x="selling_price",
    bins=50,
    kde=True,
    color="steelblue"
)

plt.axvline(
    eda_df["selling_price"].mean(),
    color="red",
    linestyle="--",
    linewidth=2,
    label="Mean"
)

plt.axvline(
    eda_df["selling_price"].median(),
    color="green",
    linestyle="--",
    linewidth=2,
    label="Median"
)

plt.gca().xaxis.set_major_formatter(
    FuncFormatter(price_formatter)
)

plt.title("Distribution of Used Car Selling Prices")

plt.xlabel("Selling Price (INR Lakhs)")

plt.ylabel("Number of Vehicles")

plt.legend()

save_figure("01_selling_price_distribution.png")


# ==========================================================
# 22. SELLING PRICE BOXPLOT
# ==========================================================

plt.figure(figsize=(11, 5))

sns.boxplot(
    data=eda_df,
    x="selling_price",
    color="skyblue"
)

plt.gca().xaxis.set_major_formatter(
    FuncFormatter(price_formatter)
)

plt.title("Selling Price Boxplot")

plt.xlabel("Selling Price (INR Lakhs)")

save_figure("02_selling_price_boxplot.png")


# ==========================================================
# 23. LOG TRANSFORMATION OF SELLING PRICE
# ==========================================================

# Temporary transformation for exploratory analysis.
# Original selling prices are not modified.

log_price = np.log1p(
    eda_df["selling_price"]
)

original_skewness = (
    eda_df["selling_price"].skew()
)

transformed_skewness = log_price.skew()

print("\n13. LOG TRANSFORMATION ANALYSIS")

print(
    "Original price skewness:",
    round(original_skewness, 4)
)

print(
    "Log-transformed price skewness:",
    round(transformed_skewness, 4)
)

plt.figure(figsize=(10, 6))

sns.histplot(
    x=log_price,
    bins=40,
    kde=True,
    color="seagreen"
)

plt.title(
    "Log-Transformed Selling Price Distribution"
)

plt.xlabel("log(1 + Selling Price)")

plt.ylabel("Number of Vehicles")

save_figure("03_log_price_distribution.png")


# ==========================================================
# 24. ORIGINAL VS LOG PRICE COMPARISON
# ==========================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6)
)

sns.histplot(
    data=eda_df,
    x="selling_price",
    bins=40,
    kde=True,
    color="steelblue",
    ax=axes[0]
)

axes[0].set_title(
    f"Original Price\n"
    f"Skewness: {original_skewness:.2f}"
)

axes[0].set_xlabel("Selling Price (INR Lakhs)")

axes[0].xaxis.set_major_formatter(
    FuncFormatter(price_formatter)
)

sns.histplot(
    x=log_price,
    bins=40,
    kde=True,
    color="seagreen",
    ax=axes[1]
)

axes[1].set_title(
    f"Log-Transformed Price\n"
    f"Skewness: {transformed_skewness:.2f}"
)

axes[1].set_xlabel("log(1 + Selling Price)")

fig.suptitle(
    "Original vs Log-Transformed Selling Price",
    fontsize=17
)

save_figure("04_price_transformation_comparison.png")


# Save transformation statistics

transformation_report = pd.DataFrame({

    "Transformation": [
        "Original Selling Price",
        "Log-Transformed Selling Price"
    ],

    "Skewness": [
        original_skewness,
        transformed_skewness
    ],

    "Kurtosis": [
        eda_df["selling_price"].kurt(),
        log_price.kurt()
    ]

})

transformation_report.to_csv(
    EDA_REPORT_DIR
    / "price_transformation_analysis.csv",
    index=False
)


# ==========================================================
# 25. NUMERICAL FEATURE HISTOGRAMS
# ==========================================================

print("\n14. NUMERICAL FEATURE DISTRIBUTIONS")

# Mileage is analyzed separately because
# km/l and km/kg are different measurement units.

plot_features = [
    "year",
    "km_driven",
    "seats",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"
]

feature_labels = {
    "year": "Manufacturing Year",
    "km_driven": "Kilometres Driven",
    "seats": "Number of Seats",
    "engine_cc": "Engine Capacity (cc)",
    "max_power_bhp": "Maximum Power (bhp)",
    "torque_nm": "Torque (Nm)",
    "torque_rpm_min": "Minimum Torque RPM",
    "torque_rpm_max": "Maximum Torque RPM"
}

fig, axes = plt.subplots(
    3,
    3,
    figsize=(18, 15)
)

axes = axes.flatten()

for index, feature in enumerate(plot_features):

    discrete_feature = feature in [
        "year",
        "seats"
    ]

    sns.histplot(
        data=eda_df,
        x=feature,
        bins=30,
        discrete=discrete_feature,
        kde=not discrete_feature,
        color="steelblue",
        ax=axes[index]
    )

    axes[index].set_title(
        feature_labels[feature]
    )

    axes[index].set_xlabel(
        feature_labels[feature]
    )

    axes[index].set_ylabel("Frequency")

# Hide unused subplot

for index in range(
    len(plot_features),
    len(axes)
):

    axes[index].set_visible(False)

fig.suptitle(
    "Numerical Feature Distributions",
    fontsize=20
)

save_figure("05_numerical_distributions.png")


# ==========================================================
# 26. NUMERICAL FEATURE BOXPLOTS
# ==========================================================

fig, axes = plt.subplots(
    3,
    3,
    figsize=(18, 12)
)

axes = axes.flatten()

for index, feature in enumerate(plot_features):

    sns.boxplot(
        data=eda_df,
        x=feature,
        color="lightblue",
        ax=axes[index]
    )

    axes[index].set_title(
        feature_labels[feature]
    )

    axes[index].set_xlabel(
        feature_labels[feature]
    )

for index in range(
    len(plot_features),
    len(axes)
):

    axes[index].set_visible(False)

fig.suptitle(
    "Numerical Feature Boxplots",
    fontsize=20
)

save_figure("06_numerical_boxplots.png")


# ==========================================================
# 27. KILOMETRES DRIVEN ANALYSIS
# ==========================================================

log_km = np.log1p(
    eda_df["km_driven"]
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6)
)

sns.histplot(
    data=eda_df,
    x="km_driven",
    bins=40,
    kde=True,
    color="steelblue",
    ax=axes[0]
)

axes[0].set_title(
    "Original Kilometres Driven"
)

axes[0].set_xlabel("Kilometres Driven")

sns.histplot(
    x=log_km,
    bins=40,
    kde=True,
    color="seagreen",
    ax=axes[1]
)

axes[1].set_title(
    "Log-Transformed Kilometres Driven"
)

axes[1].set_xlabel("log(1 + Kilometres Driven)")

fig.suptitle(
    "Kilometres Driven Transformation Analysis",
    fontsize=17
)

save_figure("07_km_driven_comparison.png")

print(
    "\nOriginal km_driven skewness:",
    round(eda_df["km_driven"].skew(), 4)
)

print(
    "Log-transformed km_driven skewness:",
    round(log_km.skew(), 4)
)


# ==========================================================
# 28. FUNCTION FOR CATEGORICAL COUNT PLOTS
# ==========================================================

def plot_category(feature, title, filename):

    counts = (
        eda_df[feature]
        .fillna("Missing")
        .value_counts()
    )

    plt.figure(figsize=(11, 6))

    ax = sns.barplot(
        x=counts.index,
        y=counts.values,
        color="steelblue"
    )

    ax.bar_label(
        ax.containers[0],
        padding=3
    )

    plt.title(title)

    plt.xlabel(
        feature.replace("_", " ").title()
    )

    plt.ylabel("Number of Vehicles")

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.ylim(
        0,
        counts.max() * 1.15
    )

    save_figure(filename)


# ==========================================================
# 29. FUEL TYPE DISTRIBUTION
# ==========================================================

print("\n15. CATEGORICAL FEATURE ANALYSIS")

plot_category(
    "fuel",
    "Distribution of Fuel Types",
    "08_fuel_distribution.png"
)


# ==========================================================
# 30. TRANSMISSION DISTRIBUTION
# ==========================================================

plot_category(
    "transmission",
    "Distribution of Transmission Types",
    "09_transmission_distribution.png"
)


# ==========================================================
# 31. SELLER TYPE DISTRIBUTION
# ==========================================================

plot_category(
    "seller_type",
    "Distribution of Seller Types",
    "10_seller_type_distribution.png"
)


# ==========================================================
# 32. OWNERSHIP DISTRIBUTION
# ==========================================================

plot_category(
    "owner",
    "Distribution of Vehicle Ownership",
    "11_owner_distribution.png"
)


# ==========================================================
# 33. MANUFACTURING YEAR DISTRIBUTION
# ==========================================================

year_counts = (
    eda_df["year"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(14, 6))

plt.bar(
    year_counts.index,
    year_counts.values,
    color="steelblue"
)

plt.title(
    "Vehicle Manufacturing Year Distribution"
)

plt.xlabel("Manufacturing Year")

plt.ylabel("Number of Vehicles")

plt.xticks(
    year_counts.index,
    rotation=60
)

save_figure("12_manufacturing_year_distribution.png")


# ==========================================================
# 34. CAR BRAND EXTRACTION
# ==========================================================

# Temporary brand extraction for EDA.
# Detailed brand and model extraction will
# be implemented during feature engineering.

eda_df["brand"] = (
    eda_df["name"]
    .str.strip()
    .str.split()
    .str[0]
)

brand_counts = (
    eda_df["brand"]
    .value_counts()
)

print("\n16. CAR BRAND ANALYSIS")

print(
    "\nNumber of extracted brands:",
    eda_df["brand"].nunique()
)

print("\nTop 15 brands:")

print(brand_counts.head(15))

brand_report = pd.DataFrame({

    "Count": brand_counts,

    "Percentage": (
        brand_counts / len(eda_df) * 100
    ).round(2)

})

brand_report.to_csv(
    EDA_REPORT_DIR
    / "brand_distribution.csv",
    index_label="Brand"
)


# ==========================================================
# 35. TOP 15 CAR BRANDS
# ==========================================================

top_brands = brand_counts.head(15)

plt.figure(figsize=(11, 8))

ax = sns.barplot(
    x=top_brands.values,
    y=top_brands.index,
    color="steelblue"
)

ax.bar_label(
    ax.containers[0],
    padding=4
)

plt.title(
    "Top 15 Car Brands by Number of Listings"
)

plt.xlabel("Number of Vehicles")

plt.ylabel("Car Brand")

plt.xlim(
    0,
    top_brands.max() * 1.15
)

save_figure("13_top_15_car_brands.png")


# ==========================================================
# 36. TOP 15 CAR NAMES
# ==========================================================

top_models = (
    eda_df["name"]
    .value_counts()
    .head(15)
)

plt.figure(figsize=(12, 9))

ax = sns.barplot(
    x=top_models.values,
    y=top_models.index,
    color="seagreen"
)

ax.bar_label(
    ax.containers[0],
    padding=4
)

plt.title(
    "Top 15 Most Frequently Listed Car Variants"
)

plt.xlabel("Number of Vehicles")

plt.ylabel("Car Name")

plt.xlim(
    0,
    top_models.max() * 1.15
)

save_figure("14_top_15_car_variants.png")

top_models.to_csv(
    EDA_REPORT_DIR
    / "top_15_car_variants.csv",
    header=["Count"],
    index_label="Car_Name"
)


# ==========================================================
# 37. MILEAGE DISTRIBUTION BY UNIT
# ==========================================================

print("\n17. MILEAGE ANALYSIS")

mileage_units = [
    "km/l",
    "km/kg"
]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6)
)

for index, unit in enumerate(mileage_units):

    mileage_data = eda_df.loc[
        eda_df["mileage_unit"] == unit,
        "mileage_value"
    ].dropna()

    if mileage_data.empty:

        axes[index].set_title(
            f"No available data ({unit})"
        )

        continue

    sns.histplot(
        x=mileage_data,
        bins=25,
        kde=mileage_data.nunique() > 1,
        color="steelblue",
        ax=axes[index]
    )

    axes[index].set_title(
        f"Mileage Distribution ({unit})"
    )

    axes[index].set_xlabel(
        f"Mileage ({unit})"
    )

    axes[index].set_ylabel(
        "Number of Vehicles"
    )

    print(f"\nMileage statistics ({unit}):")

    print(mileage_data.describe())

fig.suptitle(
    "Fuel Efficiency Distribution by Measurement Unit",
    fontsize=17
)

save_figure("15_mileage_distribution_by_unit.png")


# Save separate mileage statistics

mileage_summary = (
    eda_df
    .groupby("mileage_unit")["mileage_value"]
    .describe()
)

mileage_summary.to_csv(
    EDA_REPORT_DIR
    / "mileage_statistics_by_unit.csv"
)


# ==========================================================
# 38. MISSING VALUE VISUALIZATION
# ==========================================================

missing_percentages = (
    eda_df.isna().mean() * 100
)

missing_percentages = (
    missing_percentages[
        missing_percentages > 0
    ]
    .sort_values(ascending=False)
)

if not missing_percentages.empty:

    plt.figure(figsize=(11, 6))

    ax = sns.barplot(
        x=missing_percentages.values,
        y=missing_percentages.index,
        color="coral"
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.2f%%",
        padding=4
    )

    plt.title(
        "Missing Values in Training Dataset"
    )

    plt.xlabel("Missing Values (%)")

    plt.ylabel("Features")

    plt.xlim(
        0,
        missing_percentages.max() * 1.2
    )

    save_figure("16_missing_values.png")


# ==========================================================
# 39. FEATURE SKEWNESS ANALYSIS
# ==========================================================

# Exclude pooled mileage because it combines units.

skew_features = [
    feature
    for feature in numerical_columns
    if feature != "mileage_value"
]

skewness_report = pd.DataFrame({

    "Skewness":
        eda_df[skew_features].skew(),

    "Kurtosis":
        eda_df[skew_features].kurt()

})

def classify_skewness(value):

    if pd.isna(value):

        return "Undefined"

    elif value > 1:

        return "Highly Right Skewed"

    elif value > 0.5:

        return "Moderately Right Skewed"

    elif value < -1:

        return "Highly Left Skewed"

    elif value < -0.5:

        return "Moderately Left Skewed"

    else:

        return "Approximately Symmetric"


skewness_report["Distribution_Type"] = (
    skewness_report["Skewness"]
    .apply(classify_skewness)
)

print("\n18. FEATURE SKEWNESS ANALYSIS")

print(
    skewness_report.round(4)
)

skewness_report.to_csv(
    EDA_REPORT_DIR
    / "feature_skewness_analysis.csv",
    index_label="Feature"
)


# ==========================================================
# 40. SKEWNESS VISUALIZATION
# ==========================================================

skew_values = (
    skewness_report["Skewness"]
    .dropna()
    .sort_values()
)

colors = [
    "coral" if value < 0 else "steelblue"
    for value in skew_values
]

plt.figure(figsize=(11, 7))

plt.barh(
    skew_values.index,
    skew_values.values,
    color=colors
)

plt.axvline(
    0,
    color="black",
    linewidth=1
)

plt.axvline(
    0.5,
    color="gray",
    linestyle="--",
    label="Moderate skewness threshold"
)

plt.axvline(
    -0.5,
    color="gray",
    linestyle="--"
)

plt.title(
    "Skewness of Numerical Features"
)

plt.xlabel("Skewness")

plt.ylabel("Feature")

plt.legend()

save_figure("17_feature_skewness.png")


# ==========================================================
# 41. EXTREME KILOMETRES DRIVEN INVESTIGATION
# ==========================================================

print("\n19. TOP 10 HIGHEST KM DRIVEN RECORDS")

extreme_km_records = eda_df.nlargest(
    10,
    "km_driven"
)[
    [
        "name",
        "year",
        "km_driven",
        "selling_price",
        "fuel"
    ]
]

print(
    extreme_km_records.to_string(
        index=False
    )
)

extreme_km_records.to_csv(
    EDA_REPORT_DIR
    / "extreme_km_driven_records.csv",
    index=False
)

print("\nExtreme records retained for investigation.")


# ==========================================================
# 42. VISUALIZATION SUMMARY
# ==========================================================

figure_report = pd.DataFrame({

    "Figure_Number": range(
        1,
        len(generated_figures) + 1
    ),

    "Figure_Name": generated_figures

})

figure_report.to_csv(
    EDA_REPORT_DIR
    / "univariate_figure_summary.csv",
    index=False
)

print("\n20. GENERATED VISUALIZATIONS")

print(
    figure_report.to_string(index=False)
)

print(
    "\nTotal visualizations generated:",
    len(generated_figures)
)

print("\nFigures saved to:")

print(UNIVARIATE_DIR)


# ==========================================================
# 43. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 70)

print(
    "PHASE 3 - PART 2 COMPLETED SUCCESSFULLY"
)

print("=" * 70)

print(
    "\nUnivariate analysis performed "
    "using training data only."
)

print(
    "Original training dataset remains unchanged."
)

print(
    "Testing dataset reserved for final evaluation."
)

print(
    "No statistical outliers removed."
)

# ==========================================================
# PHASE 3 - PART 3: BIVARIATE ANALYSIS
# Project: Intelligent Used Car Price Prediction
# Level: MSc Data Science
# ==========================================================

print("\n" + "=" * 70)
print("PHASE 3 - PART 3: BIVARIATE ANALYSIS")
print("=" * 70)


# ==========================================================
# 44. BIVARIATE ANALYSIS CONFIGURATION
# ==========================================================

BIVARIATE_DIR = FIGURE_DIR / "bivariate"

BIVARIATE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

bivariate_figures = []

# Work on a separate copy of the training data

biv_df = eda_df.copy()

# Price in lakhs for easier visualization

biv_df["price_lakh"] = (
    biv_df["selling_price"] / 100000
)

biv_df["log_price"] = np.log1p(
    biv_df["selling_price"]
)


# ==========================================================
# 45. FUNCTION TO SAVE BIVARIATE FIGURES
# ==========================================================

def save_bivariate_figure(filename):

    path = BIVARIATE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    bivariate_figures.append(filename)

    print(f"Figure saved: {filename}")


# ==========================================================
# 46. NUMERICAL CORRELATION WITH SELLING PRICE
# ==========================================================

print("\n21. NUMERICAL CORRELATION ANALYSIS")

# Mileage is excluded from pooled correlation
# because it contains two different units.

correlation_features = [
    "year",
    "km_driven",
    "seats",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"
]

correlation_records = []

for feature in correlation_features:

    pair_data = biv_df[
        [
            feature,
            "selling_price",
            "log_price"
        ]
    ].dropna()

    pearson = pair_data[feature].corr(
        pair_data["selling_price"],
        method="pearson"
    )

    spearman = pair_data[feature].corr(
        pair_data["selling_price"],
        method="spearman"
    )

    log_pearson = pair_data[feature].corr(
        pair_data["log_price"],
        method="pearson"
    )

    correlation_records.append({

        "Feature": feature,

        "Valid_Records": len(pair_data),

        "Pearson_Correlation": pearson,

        "Spearman_Correlation": spearman,

        "Log_Price_Pearson": log_pearson

    })


correlation_report = pd.DataFrame(
    correlation_records
)

correlation_report["Absolute_Pearson"] = (
    correlation_report[
        "Pearson_Correlation"
    ].abs()
)

correlation_report = (
    correlation_report.sort_values(
        "Absolute_Pearson",
        ascending=False
    )
)

print(
    correlation_report.round(4)
    .to_string(index=False)
)

correlation_report.to_csv(
    EDA_REPORT_DIR
    / "price_correlation_analysis.csv",
    index=False
)


# ==========================================================
# 47. PEARSON AND SPEARMAN COMPARISON
# ==========================================================

correlation_plot = (
    correlation_report.set_index("Feature")[
        [
            "Pearson_Correlation",
            "Spearman_Correlation"
        ]
    ]
)

ax = correlation_plot.plot(
    kind="barh",
    figsize=(12, 7),
    color=["steelblue", "seagreen"]
)

plt.axvline(
    0,
    color="black",
    linewidth=1
)

plt.xlim(-1, 1)

plt.title(
    "Pearson and Spearman Correlation "
    "with Selling Price"
)

plt.xlabel("Correlation Coefficient")

plt.ylabel("Vehicle Feature")

plt.legend(
    ["Pearson", "Spearman"]
)

save_bivariate_figure(
    "01_price_correlation_comparison.png"
)


# ==========================================================
# 48. ORIGINAL VS LOG PRICE CORRELATION
# ==========================================================

log_correlation_plot = (
    correlation_report.set_index("Feature")[
        [
            "Pearson_Correlation",
            "Log_Price_Pearson"
        ]
    ]
)

log_correlation_plot.plot(
    kind="barh",
    figsize=(12, 7),
    color=["steelblue", "coral"]
)

plt.axvline(
    0,
    color="black",
    linewidth=1
)

plt.xlim(-1, 1)

plt.title(
    "Correlation with Original and "
    "Log-Transformed Price"
)

plt.xlabel("Pearson Correlation")

plt.ylabel("Vehicle Feature")

plt.legend(
    ["Original Price", "Log Price"]
)

save_bivariate_figure(
    "02_original_vs_log_price_correlation.png"
)


# ==========================================================
# 49. MANUFACTURING YEAR VS SELLING PRICE
# ==========================================================

print("\n22. MANUFACTURING YEAR VS PRICE")

year_price_summary = (
    biv_df.groupby("year")["selling_price"]
    .agg(
        Count="count",
        Mean_Price="mean",
        Median_Price="median",
        Minimum_Price="min",
        Maximum_Price="max"
    )
    .reset_index()
)

print(
    year_price_summary.round(2)
    .to_string(index=False)
)

year_price_summary.to_csv(
    EDA_REPORT_DIR
    / "year_price_analysis.csv",
    index=False
)

# Use years with at least 10 observations
# for the displayed trend.

year_plot = year_price_summary.loc[
    year_price_summary["Count"] >= 10
]

plt.figure(figsize=(13, 7))

plt.plot(
    year_plot["year"],
    year_plot["Mean_Price"] / 100000,
    marker="o",
    label="Mean Price"
)

plt.plot(
    year_plot["year"],
    year_plot["Median_Price"] / 100000,
    marker="s",
    label="Median Price"
)

plt.title(
    "Manufacturing Year vs Selling Price"
)

plt.xlabel("Manufacturing Year")

plt.ylabel("Selling Price (INR Lakhs)")

plt.legend()

save_bivariate_figure(
    "03_year_vs_price.png"
)


# ==========================================================
# 50. FUNCTION FOR NUMERICAL SCATTER PLOTS
# ==========================================================

def plot_numeric_price(
    feature,
    xlabel,
    filename,
    log_x=False
):

    plot_data = biv_df[
        [
            feature,
            "price_lakh"
        ]
    ].dropna()

    plt.figure(figsize=(11, 7))

    sns.scatterplot(
        data=plot_data,
        x=feature,
        y="price_lakh",
        alpha=0.35,
        s=22,
        color="steelblue",
        edgecolor=None
    )

    if log_x:

        plt.xscale("symlog", linthresh=1)

    plt.title(
        f"{xlabel} vs Selling Price"
    )

    plt.xlabel(xlabel)

    plt.ylabel(
        "Selling Price (INR Lakhs)"
    )

    save_bivariate_figure(filename)


# ==========================================================
# 51. KILOMETRES DRIVEN VS PRICE
# ==========================================================

plot_numeric_price(
    "km_driven",
    "Kilometres Driven",
    "04_km_driven_vs_price.png"
)

plot_numeric_price(
    "km_driven",
    "Kilometres Driven (Symlog Scale)",
    "05_log_km_driven_vs_price.png",
    log_x=True
)


# ==========================================================
# 52. ENGINE CAPACITY VS PRICE
# ==========================================================

plot_numeric_price(
    "engine_cc",
    "Engine Capacity (cc)",
    "06_engine_vs_price.png"
)


# ==========================================================
# 53. MAXIMUM POWER VS PRICE
# ==========================================================

plot_numeric_price(
    "max_power_bhp",
    "Maximum Power (bhp)",
    "07_power_vs_price.png"
)


# ==========================================================
# 54. TORQUE VS PRICE
# ==========================================================

plot_numeric_price(
    "torque_nm",
    "Torque (Nm)",
    "08_torque_vs_price.png"
)


# ==========================================================
# 55. TORQUE RPM VS PRICE
# ==========================================================

plot_numeric_price(
    "torque_rpm_min",
    "Minimum Torque RPM",
    "09_minimum_rpm_vs_price.png"
)

plot_numeric_price(
    "torque_rpm_max",
    "Maximum Torque RPM",
    "10_maximum_rpm_vs_price.png"
)


# ==========================================================
# 56. MILEAGE VS SELLING PRICE BY UNIT
# ==========================================================

print("\n23. MILEAGE VS PRICE ANALYSIS")

mileage_correlation_records = []

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6)
)

for index, unit in enumerate(
    ["km/l", "km/kg"]
):

    mileage_data = biv_df.loc[
        biv_df["mileage_unit"] == unit,
        [
            "mileage_value",
            "selling_price",
            "price_lakh"
        ]
    ].dropna()

    pearson = mileage_data[
        "mileage_value"
    ].corr(
        mileage_data["selling_price"],
        method="pearson"
    )

    spearman = mileage_data[
        "mileage_value"
    ].corr(
        mileage_data["selling_price"],
        method="spearman"
    )

    mileage_correlation_records.append({

        "Mileage_Unit": unit,

        "Valid_Records": len(mileage_data),

        "Pearson_Correlation": pearson,

        "Spearman_Correlation": spearman

    })

    sns.scatterplot(
        data=mileage_data,
        x="mileage_value",
        y="price_lakh",
        alpha=0.45,
        color="steelblue",
        ax=axes[index]
    )

    axes[index].set_title(
        f"Mileage ({unit}) vs Price"
    )

    axes[index].set_xlabel(
        f"Mileage ({unit})"
    )

    axes[index].set_ylabel(
        "Selling Price (INR Lakhs)"
    )

save_bivariate_figure(
    "11_mileage_vs_price_by_unit.png"
)

mileage_correlation_report = pd.DataFrame(
    mileage_correlation_records
)

print(
    mileage_correlation_report.round(4)
    .to_string(index=False)
)

mileage_correlation_report.to_csv(
    EDA_REPORT_DIR
    / "mileage_price_correlation.csv",
    index=False
)


# ==========================================================
# 57. CATEGORICAL PRICE SUMMARY FUNCTION
# ==========================================================

def category_price_summary(feature):

    summary = (
        biv_df.groupby(
            feature,
            dropna=False
        )["selling_price"]
        .agg(
            Count="count",
            Mean_Price="mean",
            Median_Price="median",
            Std_Price="std",
            Minimum_Price="min",
            Maximum_Price="max"
        )
        .reset_index()
    )

    summary["Q1_Price"] = (
        biv_df.groupby(
            feature,
            dropna=False
        )["selling_price"]
        .quantile(0.25)
        .values
    )

    summary["Q3_Price"] = (
        biv_df.groupby(
            feature,
            dropna=False
        )["selling_price"]
        .quantile(0.75)
        .values
    )

    summary["IQR_Price"] = (
        summary["Q3_Price"]
        - summary["Q1_Price"]
    )

    summary = summary.sort_values(
        "Median_Price",
        ascending=False
    )

    print(f"\nPrice analysis by {feature}:")

    print(
        summary.round(2)
        .to_string(index=False)
    )

    summary.to_csv(
        EDA_REPORT_DIR
        / f"{feature}_price_analysis.csv",
        index=False
    )

    return summary


# ==========================================================
# 58. CATEGORICAL PRICE BOXPLOT FUNCTION
# ==========================================================

def plot_category_price(
    feature,
    title,
    filename
):

    order = (
        biv_df.groupby(feature)["selling_price"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    plt.figure(figsize=(12, 7))

    sns.boxplot(
        data=biv_df,
        x=feature,
        y="price_lakh",
        order=order,
        color="skyblue"
    )

    plt.title(title)

    plt.xlabel(
        feature.replace("_", " ").title()
    )

    plt.ylabel(
        "Selling Price (INR Lakhs)"
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    save_bivariate_figure(filename)


# ==========================================================
# 59. FUEL TYPE VS SELLING PRICE
# ==========================================================

print("\n24. CATEGORICAL PRICE ANALYSIS")

fuel_price = category_price_summary(
    "fuel"
)

plot_category_price(
    "fuel",
    "Fuel Type vs Selling Price",
    "12_fuel_vs_price.png"
)


# ==========================================================
# 60. TRANSMISSION VS SELLING PRICE
# ==========================================================

transmission_price = category_price_summary(
    "transmission"
)

plot_category_price(
    "transmission",
    "Transmission Type vs Selling Price",
    "13_transmission_vs_price.png"
)


# ==========================================================
# 61. SELLER TYPE VS SELLING PRICE
# ==========================================================

seller_price = category_price_summary(
    "seller_type"
)

plot_category_price(
    "seller_type",
    "Seller Type vs Selling Price",
    "14_seller_type_vs_price.png"
)


# ==========================================================
# 62. OWNERSHIP VS SELLING PRICE
# ==========================================================

owner_price = category_price_summary(
    "owner"
)

plot_category_price(
    "owner",
    "Vehicle Ownership vs Selling Price",
    "15_owner_vs_price.png"
)


# ==========================================================
# 63. SEATING CAPACITY VS SELLING PRICE
# ==========================================================

seats_price = category_price_summary(
    "seats"
)

plot_category_price(
    "seats",
    "Seating Capacity vs Selling Price",
    "16_seats_vs_price.png"
)


# ==========================================================
# 64. BRAND VS SELLING PRICE
# ==========================================================

print("\n25. BRAND PRICE ANALYSIS")

brand_price = category_price_summary(
    "brand"
)

# Require at least 20 observations per brand
# for the displayed price comparison.

eligible_brands = brand_price.loc[
    brand_price["Count"] >= 20
].copy()

top_price_brands = (
    eligible_brands.nlargest(
        15,
        "Median_Price"
    )
)

print(
    "\nTop brands by median selling price "
    "(minimum 20 records):"
)

print(
    top_price_brands[
        [
            "brand",
            "Count",
            "Mean_Price",
            "Median_Price"
        ]
    ].round(2).to_string(index=False)
)

plt.figure(figsize=(12, 8))

ax = sns.barplot(
    data=top_price_brands,
    x=top_price_brands["Median_Price"] / 100000,
    y="brand",
    color="steelblue"
)

ax.bar_label(
    ax.containers[0],
    fmt="%.2f",
    padding=4
)

plt.title(
    "Top Brands by Median Selling Price\n"
    "(Minimum 20 Training Records)"
)

plt.xlabel(
    "Median Selling Price (INR Lakhs)"
)

plt.ylabel("Car Brand")

plt.xlim(
    0,
    top_price_brands["Median_Price"].max()
    / 100000 * 1.2
)

save_bivariate_figure(
    "17_brand_median_price.png"
)


# ==========================================================
# 65. POPULAR BRAND PRICE BOXPLOTS
# ==========================================================

popular_brands = (
    biv_df["brand"]
    .value_counts()
    .head(15)
    .index.tolist()
)

popular_brand_data = biv_df.loc[
    biv_df["brand"].isin(popular_brands)
]

plt.figure(figsize=(14, 9))

sns.boxplot(
    data=popular_brand_data,
    x="price_lakh",
    y="brand",
    order=popular_brands,
    color="skyblue"
)

plt.title(
    "Selling Price Distribution "
    "of Top 15 Frequently Listed Brands"
)

plt.xlabel(
    "Selling Price (INR Lakhs)"
)

plt.ylabel("Car Brand")

save_bivariate_figure(
    "18_popular_brand_price_boxplots.png"
)


# ==========================================================
# 66. CAR VARIANT PRICE ANALYSIS
# ==========================================================

variant_price = (
    biv_df.groupby("name")["selling_price"]
    .agg(
        Count="count",
        Mean_Price="mean",
        Median_Price="median",
        Std_Price="std"
    )
    .reset_index()
)

variant_price = variant_price.sort_values(
    "Count",
    ascending=False
)

variant_price.to_csv(
    EDA_REPORT_DIR
    / "variant_price_analysis.csv",
    index=False
)

top_variants = (
    variant_price.head(15)
    .sort_values(
        "Median_Price",
        ascending=False
    )
)

plt.figure(figsize=(13, 9))

ax = sns.barplot(
    data=top_variants,
    x=top_variants["Median_Price"] / 100000,
    y="name",
    color="seagreen"
)

ax.bar_label(
    ax.containers[0],
    fmt="%.2f",
    padding=4
)

plt.title(
    "Median Selling Price of "
    "15 Frequently Listed Car Variants"
)

plt.xlabel(
    "Median Selling Price (INR Lakhs)"
)

plt.ylabel("Car Variant")

plt.xlim(
    0,
    top_variants["Median_Price"].max()
    / 100000 * 1.2
)

save_bivariate_figure(
    "19_popular_variant_median_price.png"
)


# ==========================================================
# 67. PRICE DISTRIBUTION BY USAGE GROUP
# ==========================================================

# Exploratory mileage bands.
# These are not final model features.

km_bins = [
    -np.inf,
    25000,
    50000,
    100000,
    150000,
    200000,
    np.inf
]

km_labels = [
    "Up to 25k",
    "25k-50k",
    "50k-100k",
    "100k-150k",
    "150k-200k",
    "Above 200k"
]

biv_df["usage_group"] = pd.cut(
    biv_df["km_driven"],
    bins=km_bins,
    labels=km_labels
)

usage_price = (
    biv_df.groupby(
        "usage_group",
        observed=True
    )["selling_price"]
    .agg(
        Count="count",
        Mean_Price="mean",
        Median_Price="median"
    )
    .reset_index()
)

print("\n26. VEHICLE USAGE GROUP ANALYSIS")

print(
    usage_price.round(2)
    .to_string(index=False)
)

usage_price.to_csv(
    EDA_REPORT_DIR
    / "usage_group_price_analysis.csv",
    index=False
)

plt.figure(figsize=(12, 7))

ax = sns.barplot(
    data=usage_price,
    x="usage_group",
    y=usage_price["Median_Price"] / 100000,
    color="steelblue"
)

ax.bar_label(
    ax.containers[0],
    fmt="%.2f",
    padding=4
)

plt.title(
    "Vehicle Usage Group vs Median Price"
)

plt.xlabel("Kilometres Driven Group")

plt.ylabel(
    "Median Selling Price (INR Lakhs)"
)

plt.xticks(
    rotation=20
)

plt.ylim(
    0,
    usage_price["Median_Price"].max()
    / 100000 * 1.2
)

save_bivariate_figure(
    "20_usage_group_vs_price.png"
)


# ==========================================================
# 68. MISSING SPECIFICATIONS VS PRICE
# ==========================================================

print("\n27. MISSING SPECIFICATION PRICE ANALYSIS")

missing_price_records = []

for feature in numerical_features:

    if biv_df[feature].isna().any():

        for status, mask in [

            (
                "Missing",
                biv_df[feature].isna()
            ),

            (
                "Available",
                biv_df[feature].notna()
            )

        ]:

            prices = biv_df.loc[
                mask,
                "selling_price"
            ]

            missing_price_records.append({

                "Feature": feature,

                "Status": status,

                "Count": len(prices),

                "Mean_Price": prices.mean(),

                "Median_Price": prices.median()

            })

missing_price_report = pd.DataFrame(
    missing_price_records
)

print(
    missing_price_report.round(2)
    .to_string(index=False)
)

missing_price_report.to_csv(
    EDA_REPORT_DIR
    / "missing_specification_price_analysis.csv",
    index=False
)

if not missing_price_report.empty:

    missing_plot = (
        missing_price_report.pivot(
            index="Feature",
            columns="Status",
            values="Median_Price"
        ) / 100000
    )

    missing_plot.plot(
        kind="barh",
        figsize=(12, 7),
        color=["steelblue", "coral"]
    )

    plt.title(
        "Median Price by Specification Availability"
    )

    plt.xlabel(
        "Median Selling Price (INR Lakhs)"
    )

    plt.ylabel("Vehicle Feature")

    plt.legend(
        title="Specification Status"
    )

    save_bivariate_figure(
        "21_missing_specifications_vs_price.png"
    )


# ==========================================================
# 69. BIVARIATE ANALYSIS SUMMARY
# ==========================================================

bivariate_summary = pd.DataFrame({

    "Figure_Number": range(
        1,
        len(bivariate_figures) + 1
    ),

    "Figure_Name": bivariate_figures

})

bivariate_summary.to_csv(
    EDA_REPORT_DIR
    / "bivariate_figure_summary.csv",
    index=False
)

print("\n28. BIVARIATE VISUALIZATION SUMMARY")

print(
    bivariate_summary.to_string(index=False)
)

print(
    "\nTotal bivariate figures generated:",
    len(bivariate_figures)
)

print("\nFigures saved to:")

print(BIVARIATE_DIR)


# ==========================================================
# 70. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 70)

print(
    "PHASE 3 - PART 3 COMPLETED SUCCESSFULLY"
)

print("=" * 70)

print(
    "\nBivariate analysis performed "
    "using training data only."
)

print(
    "Original training dataset remains unchanged."
)

print(
    "Testing dataset reserved for final evaluation."
)

print(
    "Correlation does not establish causation."
)

# ==========================================================
# PHASE 3 - PART 4: MULTIVARIATE ANALYSIS
# Project: Intelligent Used Car Price Prediction
# Level: MSc Data Science
# ==========================================================

from sklearn.linear_model import LinearRegression

print("\n" + "=" * 70)
print("PHASE 3 - PART 4: MULTIVARIATE ANALYSIS")
print("=" * 70)


# ==========================================================
# 71. MULTIVARIATE CONFIGURATION
# ==========================================================

MULTIVARIATE_DIR = FIGURE_DIR / "multivariate"

MULTIVARIATE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

multivariate_figures = []

multi_df = eda_df.copy()

multi_df["price_lakh"] = (
    multi_df["selling_price"] / 100000
)

multi_df["log_price"] = np.log1p(
    multi_df["selling_price"]
)


# ==========================================================
# 72. FUNCTION TO SAVE FIGURES
# ==========================================================

def save_multivariate_figure(filename):

    path = MULTIVARIATE_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    multivariate_figures.append(filename)

    print(f"Figure saved: {filename}")


# ==========================================================
# 73. SELECT NUMERICAL FEATURES
# ==========================================================

# Pooled mileage is excluded because it
# contains different measurement units.

multi_features = [
    "year",
    "km_driven",
    "seats",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm_min",
    "torque_rpm_max"
]

correlation_columns = (
    multi_features + ["selling_price"]
)

print("\n29. MULTIVARIATE CORRELATION ANALYSIS")


# ==========================================================
# 74. PEARSON CORRELATION MATRIX
# ==========================================================

pearson_matrix = multi_df[
    correlation_columns
].corr(method="pearson")

print("\nPearson correlation matrix:")

print(pearson_matrix.round(3))

pearson_matrix.to_csv(
    EDA_REPORT_DIR
    / "pearson_correlation_matrix.csv"
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    pearson_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    square=True
)

plt.title(
    "Pearson Correlation Matrix"
)

save_multivariate_figure(
    "01_pearson_correlation_heatmap.png"
)


# ==========================================================
# 75. SPEARMAN CORRELATION MATRIX
# ==========================================================

spearman_matrix = multi_df[
    correlation_columns
].corr(method="spearman")

print("\nSpearman correlation matrix:")

print(spearman_matrix.round(3))

spearman_matrix.to_csv(
    EDA_REPORT_DIR
    / "spearman_correlation_matrix.csv"
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    spearman_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    square=True
)

plt.title(
    "Spearman Correlation Matrix"
)

save_multivariate_figure(
    "02_spearman_correlation_heatmap.png"
)


# ==========================================================
# 76. IDENTIFY HIGHLY CORRELATED PREDICTORS
# ==========================================================

print("\n30. HIGHLY CORRELATED PREDICTORS")

CORRELATION_THRESHOLD = 0.75

high_correlation_records = []

for i in range(len(multi_features)):

    for j in range(i + 1, len(multi_features)):

        feature_1 = multi_features[i]

        feature_2 = multi_features[j]

        correlation = pearson_matrix.loc[
            feature_1,
            feature_2
        ]

        if abs(correlation) >= CORRELATION_THRESHOLD:

            high_correlation_records.append({

                "Feature_1": feature_1,

                "Feature_2": feature_2,

                "Pearson_Correlation": correlation,

                "Absolute_Correlation": abs(
                    correlation
                ),

                "Valid_Records": len(
                    multi_df[
                        [feature_1, feature_2]
                    ].dropna()
                )

            })

high_correlation_report = pd.DataFrame(
    high_correlation_records,
    columns=[
        "Feature_1",
        "Feature_2",
        "Pearson_Correlation",
        "Absolute_Correlation",
        "Valid_Records"
    ]
)

high_correlation_report = (
    high_correlation_report.sort_values(
        "Absolute_Correlation",
        ascending=False
    )
)

print(
    high_correlation_report.round(4)
    .to_string(index=False)
)

high_correlation_report.to_csv(
    EDA_REPORT_DIR
    / "highly_correlated_predictors.csv",
    index=False
)

print(
    "\nHighly correlated feature pairs:",
    len(high_correlation_report)
)

print("No predictors have been removed.")


# ==========================================================
# 77. VARIANCE INFLATION FACTOR
# ==========================================================

print("\n31. MULTICOLLINEARITY ANALYSIS")

# VIF is calculated using complete observations.
# No imputation is performed during this analysis.

vif_data = multi_df[
    multi_features
].dropna()

vif_records = []

for feature in multi_features:

    y_vif = vif_data[feature]

    X_vif = vif_data.drop(
        columns=[feature]
    )

    if y_vif.nunique() <= 1:

        r_squared = np.nan
        vif = np.nan

    else:

        vif_model = LinearRegression()

        vif_model.fit(
            X_vif,
            y_vif
        )

        r_squared = vif_model.score(
            X_vif,
            y_vif
        )

        if r_squared >= 1 - 1e-12:

            vif = np.inf

        else:

            vif = 1 / (1 - r_squared)

    if pd.isna(vif):

        interpretation = "Undefined"

    elif vif >= 10:

        interpretation = "High Multicollinearity"

    elif vif >= 5:

        interpretation = "Moderate Multicollinearity"

    else:

        interpretation = "Low Multicollinearity"

    vif_records.append({

        "Feature": feature,

        "R_Squared": r_squared,

        "VIF": vif,

        "Interpretation": interpretation,

        "Valid_Records": len(vif_data)

    })

vif_report = pd.DataFrame(
    vif_records
).sort_values(
    "VIF",
    ascending=False
)

print("\nComplete observations:", len(vif_data))

print(
    vif_report.round(4)
    .to_string(index=False)
)

vif_report.to_csv(
    EDA_REPORT_DIR
    / "variance_inflation_factor.csv",
    index=False
)

# Plot finite VIF values only.

finite_vif = vif_report.loc[
    np.isfinite(vif_report["VIF"])
].copy()

if not finite_vif.empty:

    plt.figure(figsize=(12, 7))

    ax = sns.barplot(
        data=finite_vif,
        x="VIF",
        y="Feature",
        color="steelblue"
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.2f",
        padding=4
    )

    plt.axvline(
        5,
        color="orange",
        linestyle="--",
        label="VIF = 5"
    )

    plt.axvline(
        10,
        color="red",
        linestyle="--",
        label="VIF = 10"
    )

    plt.xlim(
        0,
        max(
            11,
            finite_vif["VIF"].max() * 1.2
        )
    )

    plt.title(
        "Variance Inflation Factor Analysis"
    )

    plt.xlabel("VIF")

    plt.ylabel("Numerical Predictor")

    plt.legend()

    save_multivariate_figure(
        "03_variance_inflation_factor.png"
    )


# ==========================================================
# 78. ENGINE CAPACITY, POWER AND TORQUE
# ==========================================================

print("\n32. ENGINE SPECIFICATION INTERACTIONS")

engine_features = [
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "price_lakh"
]

engine_data = multi_df[
    engine_features
].dropna()

# Limit pairplot size for efficient execution.

sample_size = min(
    2000,
    len(engine_data)
)

engine_sample = engine_data.sample(
    n=sample_size,
    random_state=42
)

pair_grid = sns.pairplot(
    engine_sample,
    diag_kind="hist",
    corner=True,
    plot_kws={
        "alpha": 0.4,
        "s": 18
    }
)

pair_grid.fig.suptitle(
    "Engine Specifications and Selling Price",
    y=1.02
)

save_multivariate_figure(
    "04_engine_specification_pairplot.png"
)


# ==========================================================
# 79. POWER, TRANSMISSION AND SELLING PRICE
# ==========================================================

plt.figure(figsize=(12, 7))

sns.scatterplot(
    data=multi_df,
    x="max_power_bhp",
    y="price_lakh",
    hue="transmission",
    alpha=0.45,
    s=25
)

plt.title(
    "Maximum Power and Transmission vs Price"
)

plt.xlabel("Maximum Power (bhp)")

plt.ylabel("Selling Price (INR Lakhs)")

save_multivariate_figure(
    "05_power_transmission_price.png"
)


# ==========================================================
# 80. ENGINE CAPACITY, FUEL AND PRICE
# ==========================================================

plt.figure(figsize=(12, 7))

sns.scatterplot(
    data=multi_df,
    x="engine_cc",
    y="price_lakh",
    hue="fuel",
    alpha=0.45,
    s=25
)

plt.title(
    "Engine Capacity and Fuel Type vs Price"
)

plt.xlabel("Engine Capacity (cc)")

plt.ylabel("Selling Price (INR Lakhs)")

save_multivariate_figure(
    "06_engine_fuel_price.png"
)


# ==========================================================
# 81. MANUFACTURING YEAR AND TRANSMISSION
# ==========================================================

print("\n33. YEAR AND TRANSMISSION ANALYSIS")

year_transmission_report = (
    multi_df.groupby(
        ["year", "transmission"]
    )["selling_price"]
    .agg(
        Count="count",
        Mean_Price="mean",
        Median_Price="median"
    )
    .reset_index()
)

year_transmission_report.to_csv(
    EDA_REPORT_DIR
    / "year_transmission_price_analysis.csv",
    index=False
)

year_transmission_plot = (
    year_transmission_report.loc[
        year_transmission_report["Count"] >= 10
    ].copy()
)

year_transmission_plot["Median_Price_Lakh"] = (
    year_transmission_plot["Median_Price"]
    / 100000
)

plt.figure(figsize=(13, 7))

sns.lineplot(
    data=year_transmission_plot,
    x="year",
    y="Median_Price_Lakh",
    hue="transmission",
    marker="o"
)

plt.title(
    "Manufacturing Year and Transmission "
    "vs Median Price"
)

plt.xlabel("Manufacturing Year")

plt.ylabel("Median Selling Price (INR Lakhs)")

save_multivariate_figure(
    "07_year_transmission_price.png"
)


# ==========================================================
# 82. MANUFACTURING YEAR AND FUEL TYPE
# ==========================================================

year_fuel_report = (
    multi_df.groupby(
        ["year", "fuel"]
    )["selling_price"]
    .agg(
        Count="count",
        Median_Price="median"
    )
    .reset_index()
)

year_fuel_report.to_csv(
    EDA_REPORT_DIR
    / "year_fuel_price_analysis.csv",
    index=False
)

year_fuel_plot = year_fuel_report.loc[
    year_fuel_report["Count"] >= 10
].copy()

year_fuel_plot["Median_Price_Lakh"] = (
    year_fuel_plot["Median_Price"]
    / 100000
)

plt.figure(figsize=(13, 7))

sns.lineplot(
    data=year_fuel_plot,
    x="year",
    y="Median_Price_Lakh",
    hue="fuel",
    marker="o"
)

plt.title(
    "Manufacturing Year and Fuel Type vs Price"
)

plt.xlabel("Manufacturing Year")

plt.ylabel("Median Selling Price (INR Lakhs)")

save_multivariate_figure(
    "08_year_fuel_price.png"
)


# ==========================================================
# 83. BRAND AND FUEL INTERACTIONS
# ==========================================================

print("\n34. BRAND AND FUEL ANALYSIS")

top_10_brands = (
    multi_df["brand"]
    .value_counts()
    .head(10)
    .index.tolist()
)

brand_fuel_data = multi_df.loc[
    multi_df["brand"].isin(top_10_brands)
]

brand_fuel_report = (
    brand_fuel_data.groupby(
        ["brand", "fuel"]
    )["selling_price"]
    .agg(
        Count="count",
        Median_Price="median"
    )
    .reset_index()
)

brand_fuel_report.to_csv(
    EDA_REPORT_DIR
    / "brand_fuel_price_analysis.csv",
    index=False
)

# Suppress groups with fewer than 10 observations.

brand_fuel_plot = brand_fuel_report.loc[
    brand_fuel_report["Count"] >= 10
]

brand_fuel_matrix = (
    brand_fuel_plot.pivot(
        index="brand",
        columns="fuel",
        values="Median_Price"
    ) / 100000
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    brand_fuel_matrix,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    linewidths=0.5
)

plt.title(
    "Brand and Fuel Type Median Price\n"
    "(INR Lakhs; Minimum 10 Records)"
)

plt.xlabel("Fuel Type")

plt.ylabel("Car Brand")

save_multivariate_figure(
    "09_brand_fuel_price_heatmap.png"
)


# ==========================================================
# 84. BRAND AND TRANSMISSION INTERACTIONS
# ==========================================================

brand_transmission_report = (
    brand_fuel_data.groupby(
        ["brand", "transmission"]
    )["selling_price"]
    .agg(
        Count="count",
        Median_Price="median"
    )
    .reset_index()
)

brand_transmission_report.to_csv(
    EDA_REPORT_DIR
    / "brand_transmission_price_analysis.csv",
    index=False
)

brand_transmission_plot = (
    brand_transmission_report.loc[
        brand_transmission_report["Count"] >= 10
    ]
)

brand_transmission_matrix = (
    brand_transmission_plot.pivot(
        index="brand",
        columns="transmission",
        values="Median_Price"
    ) / 100000
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    brand_transmission_matrix,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    linewidths=0.5
)

plt.title(
    "Brand and Transmission Median Price\n"
    "(INR Lakhs; Minimum 10 Records)"
)

plt.xlabel("Transmission")

plt.ylabel("Car Brand")

save_multivariate_figure(
    "10_brand_transmission_price_heatmap.png"
)


# ==========================================================
# 85. VEHICLE YEAR AND USAGE INTERACTION
# ==========================================================

print("\n35. VEHICLE YEAR AND USAGE ANALYSIS")

multi_df["year_group"] = pd.cut(
    multi_df["year"],
    bins=[
        -np.inf,
        2005,
        2010,
        2015,
        2020
    ],
    labels=[
        "Up to 2005",
        "2006-2010",
        "2011-2015",
        "2016-2020"
    ]
)

multi_df["km_group"] = pd.cut(
    multi_df["km_driven"],
    bins=[
        -np.inf,
        25000,
        50000,
        100000,
        150000,
        np.inf
    ],
    labels=[
        "Up to 25k",
        "25k-50k",
        "50k-100k",
        "100k-150k",
        "Above 150k"
    ]
)

year_usage_report = (
    multi_df.groupby(
        ["year_group", "km_group"],
        observed=True
    )["selling_price"]
    .agg(
        Count="count",
        Mean_Price="mean",
        Median_Price="median"
    )
    .reset_index()
)

print(
    year_usage_report.round(2)
    .to_string(index=False)
)

year_usage_report.to_csv(
    EDA_REPORT_DIR
    / "year_usage_price_analysis.csv",
    index=False
)

year_usage_plot = year_usage_report.loc[
    year_usage_report["Count"] >= 10
]

year_usage_matrix = (
    year_usage_plot.pivot(
        index="year_group",
        columns="km_group",
        values="Median_Price"
    ) / 100000
)

plt.figure(figsize=(12, 7))

sns.heatmap(
    year_usage_matrix,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    linewidths=0.5
)

plt.title(
    "Manufacturing Year and Usage vs Median Price\n"
    "(INR Lakhs; Minimum 10 Records)"
)

plt.xlabel("Kilometres Driven Group")

plt.ylabel("Manufacturing Year Group")

save_multivariate_figure(
    "11_year_usage_price_heatmap.png"
)


# ==========================================================
# 86. MISSING VALUE RELATIONSHIP ANALYSIS
# ==========================================================

print("\n36. MISSING VALUE RELATIONSHIPS")

missing_features = [
    feature
    for feature in train_df.columns
    if multi_df[feature].isna().any()
]

missing_indicators = (
    multi_df[missing_features]
    .isna()
    .astype(int)
)

missing_correlation = (
    missing_indicators.corr()
)

print(
    missing_correlation.round(3)
)

missing_correlation.to_csv(
    EDA_REPORT_DIR
    / "missing_value_correlation_matrix.csv"
)

plt.figure(figsize=(11, 8))

sns.heatmap(
    missing_correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title(
    "Correlation Between Missing Value Indicators"
)

save_multivariate_figure(
    "12_missing_value_correlation.png"
)


# ==========================================================
# 87. EXPLORATORY MULTIVARIATE REGRESSION
# ==========================================================

print("\n37. EXPLORATORY REGRESSION ANALYSIS")

# This is an in-sample diagnostic analysis.
# It is NOT final model training or evaluation.

regression_data = multi_df[
    multi_features + ["selling_price"]
].dropna()

X_explore = regression_data[
    multi_features
]

y_explore = regression_data[
    "selling_price"
]

# Standardize predictors for coefficient comparison.

feature_means = X_explore.mean()

feature_std = X_explore.std(ddof=0)

X_standardized = (
    X_explore - feature_means
) / feature_std.replace(0, 1)

exploratory_model = LinearRegression()

exploratory_model.fit(
    X_standardized,
    y_explore
)

exploratory_predictions = (
    exploratory_model.predict(
        X_standardized
    )
)

exploratory_r2 = exploratory_model.score(
    X_standardized,
    y_explore
)

coefficient_report = pd.DataFrame({

    "Feature": multi_features,

    "Coefficient_INR_Per_SD":
        exploratory_model.coef_

})

coefficient_report["Absolute_Coefficient"] = (
    coefficient_report[
        "Coefficient_INR_Per_SD"
    ].abs()
)

coefficient_report = (
    coefficient_report.sort_values(
        "Absolute_Coefficient",
        ascending=False
    )
)

print(
    "\nComplete regression records:",
    len(regression_data)
)

print(
    "Exploratory in-sample R2:",
    round(exploratory_r2, 4)
)

print(
    coefficient_report.round(2)
    .to_string(index=False)
)

coefficient_report.to_csv(
    EDA_REPORT_DIR
    / "exploratory_regression_coefficients.csv",
    index=False
)

pd.DataFrame({

    "Metric": [
        "Complete_Records",
        "In_Sample_R2"
    ],

    "Value": [
        len(regression_data),
        exploratory_r2
    ]

}).to_csv(
    EDA_REPORT_DIR
    / "exploratory_regression_summary.csv",
    index=False
)


# ==========================================================
# 88. REGRESSION COEFFICIENT VISUALIZATION
# ==========================================================

coefficient_plot = (
    coefficient_report.sort_values(
        "Coefficient_INR_Per_SD"
    )
)

coefficient_colors = [

    "coral" if value < 0 else "steelblue"

    for value in coefficient_plot[
        "Coefficient_INR_Per_SD"
    ]

]

plt.figure(figsize=(12, 7))

plt.barh(
    coefficient_plot["Feature"],
    coefficient_plot[
        "Coefficient_INR_Per_SD"
    ] / 100000,
    color=coefficient_colors
)

plt.axvline(
    0,
    color="black",
    linewidth=1
)

plt.title(
    "Exploratory Regression Coefficients"
)

plt.xlabel(
    "Price Change (INR Lakhs) "
    "per Predictor Standard Deviation"
)

plt.ylabel("Predictor")

save_multivariate_figure(
    "13_exploratory_regression_coefficients.png"
)


# ==========================================================
# 89. EXPLORATORY RESIDUAL ANALYSIS
# ==========================================================

residuals = (
    y_explore.to_numpy()
    - exploratory_predictions
)

plt.figure(figsize=(11, 7))

plt.scatter(
    exploratory_predictions / 100000,
    residuals / 100000,
    alpha=0.35,
    s=20,
    color="steelblue"
)

plt.axhline(
    0,
    color="red",
    linestyle="--"
)

plt.title(
    "Exploratory Linear Regression Residuals"
)

plt.xlabel(
    "Fitted Price (INR Lakhs)"
)

plt.ylabel(
    "Residual (INR Lakhs)"
)

save_multivariate_figure(
    "14_exploratory_residual_plot.png"
)


# ==========================================================
# 90. MULTIVARIATE VISUALIZATION SUMMARY
# ==========================================================

multivariate_summary = pd.DataFrame({

    "Figure_Number": range(
        1,
        len(multivariate_figures) + 1
    ),

    "Figure_Name": multivariate_figures

})

multivariate_summary.to_csv(
    EDA_REPORT_DIR
    / "multivariate_figure_summary.csv",
    index=False
)

print("\n38. MULTIVARIATE VISUALIZATION SUMMARY")

print(
    multivariate_summary.to_string(
        index=False
    )
)

print(
    "\nTotal multivariate figures generated:",
    len(multivariate_figures)
)

print("\nFigures saved to:")

print(MULTIVARIATE_DIR)


# ==========================================================
# 91. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 70)

print(
    "PHASE 3 - PART 4 COMPLETED SUCCESSFULLY"
)

print("=" * 70)

print(
    "\nMultivariate analysis performed "
    "using training data only."
)

print("No predictors have been removed.")

print("No permanent imputation performed.")

print("Testing dataset remains reserved.")

print(
    "Exploratory regression results are "
    "not final model performance metrics."
)

# ==========================================================
# PHASE 3 - PART 5: STATISTICAL HYPOTHESIS TESTING
# Project: Intelligent Used Car Price Prediction
# Level: MSc Data Science
# ==========================================================

from scipy.stats import (
    mannwhitneyu,
    kruskal,
    spearmanr
)

from itertools import combinations

print("\n" + "=" * 70)
print("PHASE 3 - PART 5: STATISTICAL HYPOTHESIS TESTING")
print("=" * 70)


# ==========================================================
# 92. STATISTICAL ANALYSIS CONFIGURATION
# ==========================================================

STATISTICAL_DIR = FIGURE_DIR / "statistical"

STATISTICAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ALPHA = 0.05

MIN_GROUP_SIZE = 20

stat_df = eda_df.copy()

statistical_figures = []

hypothesis_records = []

posthoc_records = []

excluded_group_records = []

eligible_group_cache = {}


# ==========================================================
# 93. FUNCTION TO SAVE STATISTICAL FIGURES
# ==========================================================

def save_statistical_figure(filename):

    path = STATISTICAL_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    statistical_figures.append(filename)

    print(f"Figure saved: {filename}")


# ==========================================================
# 94. HOLM MULTIPLE-TESTING CORRECTION
# ==========================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    if len(valid_indices) == 0:

        return adjusted

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    number_of_tests = len(sorted_p)

    sorted_adjusted = (
        sorted_p
        * (
            number_of_tests
            - np.arange(number_of_tests)
        )
    )

    sorted_adjusted = np.maximum.accumulate(
        sorted_adjusted
    )

    sorted_adjusted = np.minimum(
        sorted_adjusted,
        1.0
    )

    adjusted[
        valid_indices[order]
    ] = sorted_adjusted

    return adjusted


# ==========================================================
# 95. EFFECT SIZE INTERPRETATION
# ==========================================================

def interpret_rank_effect(value):

    if pd.isna(value):

        return "Undefined"

    value = abs(value)

    if value < 0.10:

        return "Negligible"

    elif value < 0.30:

        return "Small"

    elif value < 0.50:

        return "Moderate"

    else:

        return "Large"


def interpret_epsilon_squared(value):

    if pd.isna(value):

        return "Undefined"

    if value < 0.01:

        return "Negligible"

    elif value < 0.06:

        return "Small"

    elif value < 0.14:

        return "Moderate"

    else:

        return "Large"


# ==========================================================
# 96. MANN-WHITNEY U TEST: TRANSMISSION
# ==========================================================

print("\n39. TRANSMISSION HYPOTHESIS TEST")

automatic_prices = stat_df.loc[
    stat_df["transmission"] == "Automatic",
    "selling_price"
].dropna()

manual_prices = stat_df.loc[
    stat_df["transmission"] == "Manual",
    "selling_price"
].dropna()

u_statistic, transmission_p = mannwhitneyu(
    automatic_prices,
    manual_prices,
    alternative="two-sided",
    method="asymptotic"
)

# Rank-biserial correlation
# Positive means Automatic tends to have higher prices.

transmission_effect = (
    2 * u_statistic
    / (
        len(automatic_prices)
        * len(manual_prices)
    )
    - 1
)

print("H0: Transmission groups have the same price distribution.")

print("H1: Transmission groups have different price distributions.")

print("\nAutomatic records:", len(automatic_prices))

print("Manual records:", len(manual_prices))

print("U statistic:", round(u_statistic, 4))

print(f"Raw p-value: {transmission_p:.6e}")

print(
    "Rank-biserial correlation:",
    round(transmission_effect, 4)
)

print(
    "Effect size:",
    interpret_rank_effect(
        transmission_effect
    )
)

hypothesis_records.append({

    "Feature": "transmission",

    "Test": "Mann-Whitney U",

    "Statistic": u_statistic,

    "Raw_P_Value": transmission_p,

    "Effect_Size": transmission_effect,

    "Effect_Size_Type": "Rank-biserial correlation",

    "Effect_Interpretation": interpret_rank_effect(
        transmission_effect
    ),

    "Valid_Records": (
        len(automatic_prices)
        + len(manual_prices)
    ),

    "Groups": 2

})


# ==========================================================
# 97. FUNCTION FOR KRUSKAL-WALLIS TEST
# ==========================================================

def perform_kruskal_test(feature):

    feature_data = stat_df[
        [feature, "selling_price"]
    ].dropna()

    groups = {}

    for group_name, group_data in feature_data.groupby(
        feature,
        observed=True
    ):

        prices = group_data[
            "selling_price"
        ].to_numpy()

        if len(prices) >= MIN_GROUP_SIZE:

            groups[str(group_name)] = prices

        else:

            excluded_group_records.append({

                "Feature": feature,

                "Group": str(group_name),

                "Records": len(prices),

                "Reason": (
                    "Below minimum group size"
                )

            })

    eligible_group_cache[feature] = groups

    if len(groups) < 2:

        print(
            f"Insufficient eligible groups: {feature}"
        )

        return

    h_statistic, p_value = kruskal(
        *groups.values()
    )

    total_records = sum(
        len(values)
        for values in groups.values()
    )

    number_of_groups = len(groups)

    # Adjusted rank-based effect size.
    # Negative sampling estimates are clipped to zero.

    epsilon_squared = max(

        0.0,

        (
            h_statistic
            - number_of_groups
            + 1
        )
        / (
            total_records
            - number_of_groups
        )

    )

    print(f"\nFeature: {feature}")

    print("Eligible groups:", list(groups.keys()))

    print("Valid records:", total_records)

    print("H statistic:", round(h_statistic, 4))

    print(f"Raw p-value: {p_value:.6e}")

    print(
        "Adjusted rank effect size:",
        round(epsilon_squared, 4)
    )

    hypothesis_records.append({

        "Feature": feature,

        "Test": "Kruskal-Wallis",

        "Statistic": h_statistic,

        "Raw_P_Value": p_value,

        "Effect_Size": epsilon_squared,

        "Effect_Size_Type": "Adjusted rank epsilon squared",

        "Effect_Interpretation":
            interpret_epsilon_squared(
                epsilon_squared
            ),

        "Valid_Records": total_records,

        "Groups": number_of_groups

    })


# ==========================================================
# 98. CATEGORICAL HYPOTHESIS TESTING
# ==========================================================

print("\n40. CATEGORICAL HYPOTHESIS TESTING")

categorical_test_features = [

    "fuel",

    "seller_type",

    "owner",

    "brand",

    "seats"

]

for feature in categorical_test_features:

    perform_kruskal_test(feature)


# ==========================================================
# 99. NUMERICAL SPEARMAN SIGNIFICANCE TESTS
# ==========================================================

print("\n41. NUMERICAL CORRELATION SIGNIFICANCE")

numerical_test_features = [

    "year",

    "km_driven",

    "seats",

    "engine_cc",

    "max_power_bhp",

    "torque_nm",

    "torque_rpm_min",

    "torque_rpm_max"

]

for feature in numerical_test_features:

    pair_data = stat_df[
        [feature, "selling_price"]
    ].dropna()

    if (
        len(pair_data) < MIN_GROUP_SIZE
        or pair_data[feature].nunique() < 2
    ):

        continue

    rho, p_value = spearmanr(

        pair_data[feature],

        pair_data["selling_price"]

    )

    print(
        f"{feature:20s} "
        f"rho={rho:8.4f} "
        f"p={p_value:.6e}"
    )

    hypothesis_records.append({

        "Feature": feature,

        "Test": "Spearman correlation",

        "Statistic": rho,

        "Raw_P_Value": p_value,

        "Effect_Size": rho,

        "Effect_Size_Type": "Spearman rho",

        "Effect_Interpretation":
            interpret_rank_effect(rho),

        "Valid_Records": len(pair_data),

        "Groups": np.nan

    })


# ==========================================================
# 100. MILEAGE SIGNIFICANCE BY UNIT
# ==========================================================

print("\n42. MILEAGE HYPOTHESIS TESTING")

for unit in ["km/l", "km/kg"]:

    mileage_data = stat_df.loc[

        stat_df["mileage_unit"] == unit,

        [
            "mileage_value",
            "selling_price"
        ]

    ].dropna()

    if (
        len(mileage_data) < MIN_GROUP_SIZE
        or mileage_data["mileage_value"].nunique() < 2
    ):

        continue

    rho, p_value = spearmanr(

        mileage_data["mileage_value"],

        mileage_data["selling_price"]

    )

    print(
        f"Mileage ({unit}): "
        f"rho={rho:.4f}, "
        f"p={p_value:.6e}"
    )

    hypothesis_records.append({

        "Feature": f"mileage_{unit}",

        "Test": "Spearman correlation",

        "Statistic": rho,

        "Raw_P_Value": p_value,

        "Effect_Size": rho,

        "Effect_Size_Type": "Spearman rho",

        "Effect_Interpretation":
            interpret_rank_effect(rho),

        "Valid_Records": len(mileage_data),

        "Groups": np.nan

    })


# ==========================================================
# 101. MULTIPLE-TESTING CORRECTION
# ==========================================================

print("\n43. HOLM MULTIPLE-TESTING CORRECTION")

hypothesis_report = pd.DataFrame(
    hypothesis_records
)

hypothesis_report["Adjusted_P_Value"] = (
    holm_adjust(
        hypothesis_report["Raw_P_Value"]
    )
)

hypothesis_report["Significant"] = (

    hypothesis_report["Adjusted_P_Value"]
    <= ALPHA

)

hypothesis_report["Decision"] = np.where(

    hypothesis_report["Significant"],

    "Reject H0",

    "Fail to reject H0"

)

hypothesis_report = (
    hypothesis_report.sort_values(
        "Adjusted_P_Value"
    )
)

print(

    hypothesis_report[

        [
            "Feature",
            "Test",
            "Raw_P_Value",
            "Adjusted_P_Value",
            "Effect_Size",
            "Decision"
        ]

    ].to_string(index=False)

)

hypothesis_report.to_csv(

    EDA_REPORT_DIR
    / "statistical_hypothesis_tests.csv",

    index=False

)


# ==========================================================
# 102. EXCLUDED SMALL GROUPS REPORT
# ==========================================================

excluded_groups_report = pd.DataFrame(

    excluded_group_records,

    columns=[
        "Feature",
        "Group",
        "Records",
        "Reason"
    ]

)

print("\n44. EXCLUDED SMALL GROUPS")

print(
    excluded_groups_report.to_string(
        index=False
    )
)

excluded_groups_report.to_csv(

    EDA_REPORT_DIR
    / "statistical_excluded_groups.csv",

    index=False

)


# ==========================================================
# 103. POST-HOC PAIRWISE COMPARISONS
# ==========================================================

print("\n45. POST-HOC PAIRWISE COMPARISONS")

significant_kruskal_features = (

    hypothesis_report.loc[

        (
            hypothesis_report["Test"]
            == "Kruskal-Wallis"
        )

        & hypothesis_report["Significant"],

        "Feature"

    ].tolist()

)

for feature in significant_kruskal_features:

    groups = eligible_group_cache[feature]

    for group_1, group_2 in combinations(
        groups.keys(),
        2
    ):

        values_1 = groups[group_1]

        values_2 = groups[group_2]

        u_statistic, p_value = mannwhitneyu(

            values_1,

            values_2,

            alternative="two-sided",

            method="asymptotic"

        )

        rank_biserial = (

            2 * u_statistic

            / (
                len(values_1)
                * len(values_2)
            )

            - 1

        )

        posthoc_records.append({

            "Feature": feature,

            "Group_1": group_1,

            "Group_2": group_2,

            "Group_1_Count": len(values_1),

            "Group_2_Count": len(values_2),

            "Group_1_Median": np.median(
                values_1
            ),

            "Group_2_Median": np.median(
                values_2
            ),

            "U_Statistic": u_statistic,

            "Raw_P_Value": p_value,

            "Rank_Biserial_Correlation":
                rank_biserial,

            "Effect_Interpretation":
                interpret_rank_effect(
                    rank_biserial
                )

        })


# ==========================================================
# 104. POST-HOC MULTIPLE-TESTING CORRECTION
# ==========================================================

posthoc_report = pd.DataFrame(

    posthoc_records,

    columns=[

        "Feature",

        "Group_1",

        "Group_2",

        "Group_1_Count",

        "Group_2_Count",

        "Group_1_Median",

        "Group_2_Median",

        "U_Statistic",

        "Raw_P_Value",

        "Rank_Biserial_Correlation",

        "Effect_Interpretation"

    ]

)

posthoc_report["Adjusted_P_Value"] = (
    holm_adjust(
        posthoc_report["Raw_P_Value"]
    )
)

posthoc_report["Significant"] = (

    posthoc_report["Adjusted_P_Value"]
    <= ALPHA

)

posthoc_report = posthoc_report.sort_values(
    "Adjusted_P_Value"
)

posthoc_report.to_csv(

    EDA_REPORT_DIR
    / "posthoc_pairwise_comparisons.csv",

    index=False

)

print(
    "\nTotal pairwise comparisons:",
    len(posthoc_report)
)

print(

    "Significant pairwise comparisons:",

    posthoc_report["Significant"].sum()

)

print("\nTop 20 post-hoc results:")

print(

    posthoc_report[

        [
            "Feature",
            "Group_1",
            "Group_2",
            "Adjusted_P_Value",
            "Rank_Biserial_Correlation",
            "Significant"
        ]

    ].head(20).to_string(index=False)

)


# ==========================================================
# 105. HYPOTHESIS TEST SIGNIFICANCE PLOT
# ==========================================================

significance_plot = hypothesis_report.copy()

significance_plot["Test_Label"] = (

    significance_plot["Feature"]

    + " | "

    + significance_plot["Test"]

)

# Cap numerical zero p-values for visualization.

significance_plot["Negative_Log10_P"] = (

    -np.log10(

        significance_plot[
            "Adjusted_P_Value"
        ].clip(lower=1e-300)

    )

)

significance_plot = (
    significance_plot.sort_values(
        "Negative_Log10_P"
    )
)

colors = [

    "seagreen" if significant else "gray"

    for significant in significance_plot[
        "Significant"
    ]

]

plt.figure(figsize=(13, 10))

plt.barh(

    significance_plot["Test_Label"],

    significance_plot["Negative_Log10_P"],

    color=colors

)

plt.axvline(

    -np.log10(ALPHA),

    color="red",

    linestyle="--",

    label="Adjusted p = 0.05"

)

plt.title(
    "Statistical Hypothesis Testing Results"
)

plt.xlabel(
    "-log10(Holm Adjusted P-Value)"
)

plt.ylabel("Hypothesis Test")

plt.legend()

save_statistical_figure(
    "01_hypothesis_significance.png"
)


# ==========================================================
# 106. NUMERICAL EFFECT SIZE VISUALIZATION
# ==========================================================

spearman_results = hypothesis_report.loc[

    hypothesis_report["Test"]
    == "Spearman correlation"

].copy()

spearman_results = (
    spearman_results.sort_values(
        "Effect_Size"
    )
)

colors = [

    "coral" if value < 0 else "steelblue"

    for value in spearman_results[
        "Effect_Size"
    ]

]

plt.figure(figsize=(12, 8))

plt.barh(

    spearman_results["Feature"],

    spearman_results["Effect_Size"],

    color=colors

)

plt.axvline(
    0,
    color="black"
)

plt.xlim(-1, 1)

plt.title(
    "Numerical Feature Effect Sizes"
)

plt.xlabel(
    "Spearman Rank Correlation"
)

plt.ylabel("Feature")

save_statistical_figure(
    "02_numerical_effect_sizes.png"
)


# ==========================================================
# 107. CATEGORICAL EFFECT SIZE VISUALIZATION
# ==========================================================

categorical_results = hypothesis_report.loc[

    hypothesis_report["Test"]
    == "Kruskal-Wallis"

].copy()

if not categorical_results.empty:

    categorical_results = (
        categorical_results.sort_values(
            "Effect_Size"
        )
    )

    plt.figure(figsize=(11, 6))

    plt.barh(

        categorical_results["Feature"],

        categorical_results["Effect_Size"],

        color="steelblue"

    )

    plt.axvline(

        0.14,

        color="red",

        linestyle="--",

        label="Large effect heuristic"

    )

    plt.xlim(

        0,

        max(

            0.16,

            categorical_results[
                "Effect_Size"
            ].max() * 1.15

        )

    )

    plt.title(
        "Categorical Feature Effect Sizes"
    )

    plt.xlabel(
        "Adjusted Rank Epsilon Squared"
    )

    plt.ylabel("Categorical Feature")

    plt.legend()

    save_statistical_figure(
        "03_categorical_effect_sizes.png"
    )


# ==========================================================
# 108. TRANSMISSION PRICE DISTRIBUTION
# ==========================================================

plt.figure(figsize=(11, 7))

for group_name in [
    "Automatic",
    "Manual"
]:

    group_prices = stat_df.loc[

        stat_df["transmission"] == group_name,

        "selling_price"

    ].dropna()

    sns.ecdfplot(

        x=group_prices / 100000,

        label=group_name

    )

plt.title(
    "Cumulative Selling Price Distribution "
    "by Transmission"
)

plt.xlabel(
    "Selling Price (INR Lakhs)"
)

plt.ylabel(
    "Cumulative Proportion"
)

plt.legend()

save_statistical_figure(
    "04_transmission_price_ecdf.png"
)


# ==========================================================
# 109. POST-HOC EFFECT SIZE VISUALIZATION
# ==========================================================

significant_posthoc = posthoc_report.loc[

    posthoc_report["Significant"]

].copy()

if not significant_posthoc.empty:

    significant_posthoc["Absolute_Effect"] = (

        significant_posthoc[
            "Rank_Biserial_Correlation"
        ].abs()

    )

    top_posthoc = significant_posthoc.nlargest(

        15,

        "Absolute_Effect"

    ).sort_values(

        "Rank_Biserial_Correlation"

    )

    top_posthoc["Comparison"] = (

        top_posthoc["Feature"]

        + ": "

        + top_posthoc["Group_1"]

        + " vs "

        + top_posthoc["Group_2"]

    )

    colors = [

        "coral" if value < 0 else "seagreen"

        for value in top_posthoc[
            "Rank_Biserial_Correlation"
        ]

    ]

    plt.figure(figsize=(14, 9))

    plt.barh(

        top_posthoc["Comparison"],

        top_posthoc[
            "Rank_Biserial_Correlation"
        ],

        color=colors

    )

    plt.axvline(
        0,
        color="black"
    )

    plt.xlim(-1, 1)

    plt.title(
        "Top 15 Significant Pairwise Effect Sizes"
    )

    plt.xlabel(
        "Rank-Biserial Correlation"
    )

    plt.ylabel("Group Comparison")

    save_statistical_figure(
        "05_posthoc_effect_sizes.png"
    )


# ==========================================================
# 110. STATISTICAL ANALYSIS SUMMARY
# ==========================================================

statistical_summary = pd.DataFrame({

    "Metric": [

        "Training Records",

        "Significance Level",

        "Minimum Group Size",

        "Total Primary Hypothesis Tests",

        "Significant Primary Tests",

        "Non-Significant Primary Tests",

        "Excluded Small Groups",

        "Total Posthoc Comparisons",

        "Significant Posthoc Comparisons",

        "Statistical Visualizations"

    ],

    "Value": [

        len(stat_df),

        ALPHA,

        MIN_GROUP_SIZE,

        len(hypothesis_report),

        hypothesis_report["Significant"].sum(),

        (~hypothesis_report["Significant"]).sum(),

        len(excluded_groups_report),

        len(posthoc_report),

        posthoc_report["Significant"].sum(),

        len(statistical_figures)

    ]

})

statistical_summary.to_csv(

    EDA_REPORT_DIR
    / "statistical_analysis_summary.csv",

    index=False

)

print("\n46. STATISTICAL ANALYSIS SUMMARY")

print(

    statistical_summary.to_string(
        index=False
    )

)


# ==========================================================
# 111. STATISTICAL FIGURE SUMMARY
# ==========================================================

statistical_figure_report = pd.DataFrame({

    "Figure_Number": range(

        1,

        len(statistical_figures) + 1

    ),

    "Figure_Name": statistical_figures

})

statistical_figure_report.to_csv(

    EDA_REPORT_DIR
    / "statistical_figure_summary.csv",

    index=False

)

print("\n47. GENERATED STATISTICAL FIGURES")

print(

    statistical_figure_report.to_string(
        index=False
    )

)


# ==========================================================
# 112. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 70)

print(
    "PHASE 3 - PART 5 COMPLETED SUCCESSFULLY"
)

print("=" * 70)

print(
    "\nStatistical tests performed "
    "using training data only."
)

print(
    "Holm correction applied to "
    "primary and post-hoc test families."
)

print(
    "Effect sizes reported alongside p-values."
)

print(
    "Statistical significance does not "
    "establish causation."
)

print(
    "No features or vehicle records removed."
)

print(
    "Testing dataset remains reserved."
)

print("\nStatistical figures saved to:")

print(STATISTICAL_DIR)

# ==========================================================
# PHASE 3 - PART 6: FINAL EDA FINDINGS
# Project: Intelligent Used Car Price Prediction
# Level: MSc Data Science
# ==========================================================

print("\n" + "=" * 70)
print("PHASE 3 - PART 6: FINAL EDA FINDINGS")
print("=" * 70)


# ==========================================================
# 113. FINAL EDA CONFIGURATION
# ==========================================================

final_eda_df = eda_df.copy()

FINAL_REPORT_DIR = EDA_REPORT_DIR / "final"

FINAL_REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 114. LOAD GENERATED ANALYTICAL REPORTS
# ==========================================================

required_reports = {

    "correlation":
        "price_correlation_analysis.csv",

    "mileage":
        "mileage_price_correlation.csv",

    "transmission":
        "transmission_price_analysis.csv",

    "high_correlation":
        "highly_correlated_predictors.csv",

    "vif":
        "variance_inflation_factor.csv",

    "regression":
        "exploratory_regression_summary.csv",

    "hypothesis":
        "statistical_hypothesis_tests.csv",

    "posthoc":
        "posthoc_pairwise_comparisons.csv",

    "statistical_summary":
        "statistical_analysis_summary.csv",

    "excluded_groups":
        "statistical_excluded_groups.csv"

}

loaded_reports = {}

for report_name, filename in required_reports.items():

    report_path = EDA_REPORT_DIR / filename

    if not report_path.exists():

        raise FileNotFoundError(
            f"Required report missing: {report_path}"
        )

    loaded_reports[report_name] = pd.read_csv(
        report_path
    )

    print(f"Report loaded: {filename}")


# ==========================================================
# 115. EXTRACT IMPORTANT RESEARCH METRICS
# ==========================================================

final_correlation = loaded_reports["correlation"]

final_vif = loaded_reports["vif"]

final_hypothesis = loaded_reports["hypothesis"]

final_posthoc = loaded_reports["posthoc"]

final_regression = loaded_reports["regression"]

final_transmission = loaded_reports["transmission"]

final_mileage = loaded_reports["mileage"]

final_high_correlation = loaded_reports[
    "high_correlation"
]

strongest_pearson = final_correlation.loc[
    final_correlation[
        "Pearson_Correlation"
    ].abs().idxmax()
]

strongest_spearman = final_correlation.loc[
    final_correlation[
        "Spearman_Correlation"
    ].abs().idxmax()
]

highest_vif = final_vif.loc[
    final_vif["VIF"].idxmax()
]

significant_primary = final_hypothesis[
    "Significant"
].eq(True).sum()

significant_posthoc_count = final_posthoc[
    "Significant"
].eq(True).sum()

non_significant_tests = final_hypothesis.loc[
    ~final_hypothesis["Significant"].eq(True)
]

exploratory_r2 = float(

    final_regression.loc[

        final_regression["Metric"]
        == "In_Sample_R2",

        "Value"

    ].iloc[0]

)

automatic_median = float(

    final_transmission.loc[

        final_transmission["transmission"]
        == "Automatic",

        "Median_Price"

    ].iloc[0]

)

manual_median = float(

    final_transmission.loc[

        final_transmission["transmission"]
        == "Manual",

        "Median_Price"

    ].iloc[0]

)

transmission_ratio = (
    automatic_median / manual_median
)

target_skewness = final_eda_df[
    "selling_price"
].skew()

log_target_skewness = np.log1p(

    final_eda_df["selling_price"]

).skew()


# ==========================================================
# 116. COUNT GENERATED EDA VISUALIZATIONS
# ==========================================================

figure_inventory = []

eda_figure_categories = [

    "univariate",

    "bivariate",

    "multivariate",

    "statistical"

]

for category in eda_figure_categories:

    category_path = FIGURE_DIR / category

    figure_files = sorted(
        category_path.glob("*.png")
    )

    figure_inventory.append({

        "Analysis_Category": category,

        "Figure_Count": len(figure_files)

    })

figure_inventory_report = pd.DataFrame(
    figure_inventory
)

total_eda_figures = int(

    figure_inventory_report[
        "Figure_Count"
    ].sum()

)

figure_inventory_report.to_csv(

    FINAL_REPORT_DIR
    / "eda_figure_inventory.csv",

    index=False

)

print("\nEDA FIGURE INVENTORY")

print(
    figure_inventory_report.to_string(
        index=False
    )
)

print(
    "\nTotal EDA figures:",
    total_eda_figures
)


# ==========================================================
# 117. CONSOLIDATED RESEARCH FINDINGS
# ==========================================================

research_findings = [

    {

        "Finding_ID": "F01",

        "Analysis": "Target distribution",

        "Evidence":
            f"Price skewness = {target_skewness:.4f}",

        "Interpretation":
            "Evaluate the degree of target asymmetry.",

        "Proposed_Action":
            "Compare original and log target regression."

    },

    {

        "Finding_ID": "F02",

        "Analysis": "Log target distribution",

        "Evidence":
            f"Log price skewness = "
            f"{log_target_skewness:.4f}",

        "Interpretation":
            "Target transformation changes distribution.",

        "Proposed_Action":
            "Evaluate both targets using INR-scale metrics."

    },

    {

        "Finding_ID": "F03",

        "Analysis": "Pearson correlation",

        "Evidence":

            f"{strongest_pearson['Feature']}: "

            f"{strongest_pearson['Pearson_Correlation']:.4f}",

        "Interpretation":
            "Strongest observed numerical linear association.",

        "Proposed_Action":
            "Retain as candidate predictor."

    },

    {

        "Finding_ID": "F04",

        "Analysis": "Spearman correlation",

        "Evidence":

            f"{strongest_spearman['Feature']}: "

            f"{strongest_spearman['Spearman_Correlation']:.4f}",

        "Interpretation":
            "Strongest observed numerical monotonic association.",

        "Proposed_Action":
            "Investigate nonlinear relationships."

    },

    {

        "Finding_ID": "F05",

        "Analysis": "Multicollinearity",

        "Evidence":

            f"{highest_vif['Feature']}: "

            f"VIF = {highest_vif['VIF']:.4f}",

        "Interpretation":
            "Potential instability in linear coefficients.",

        "Proposed_Action":
            "Compare regularization and feature ablation."

    },

    {

        "Finding_ID": "F06",

        "Analysis": "Transmission",

        "Evidence":

            f"Automatic/manual median ratio = "

            f"{transmission_ratio:.4f}",

        "Interpretation":
            "Observed price distributions differ.",

        "Proposed_Action":
            "Retain transmission and examine interactions."

    },

    {

        "Finding_ID": "F07",

        "Analysis": "Mileage units",

        "Evidence":
            "Mileage recorded in km/l and km/kg.",

        "Interpretation":
            "Different measurement units are not equivalent.",

        "Proposed_Action":
            "Implement unit-aware mileage features."

    },

    {

        "Finding_ID": "F08",

        "Analysis": "Primary hypothesis tests",

        "Evidence":

            f"{significant_primary}/"

            f"{len(final_hypothesis)} significant tests.",

        "Interpretation":
            "Statistical support for exploratory associations.",

        "Proposed_Action":
            "Evaluate predictive value using cross-validation."

    },

    {

        "Finding_ID": "F09",

        "Analysis": "Post-hoc comparisons",

        "Evidence":

            f"{significant_posthoc_count}/"

            f"{len(final_posthoc)} significant comparisons.",

        "Interpretation":
            "Price distributions differ across multiple groups.",

        "Proposed_Action":
            "Preserve relevant categorical information."

    },

    {

        "Finding_ID": "F10",

        "Analysis": "Exploratory regression",

        "Evidence":
            f"In-sample R2 = {exploratory_r2:.4f}",

        "Interpretation":
            "Numerical-only linear regression diagnostic.",

        "Proposed_Action":
            "Compare full-feature regression and ensemble models."

    },

    {

        "Finding_ID": "F11",

        "Analysis": "Rare categories",

        "Evidence":

            f"{len(loaded_reports['excluded_groups'])} "

            "groups excluded from applicable tests.",

        "Interpretation":
            "Some categories have limited observations.",

        "Proposed_Action":
            "Investigate training-fitted rare category handling."

    },

    {

        "Finding_ID": "F12",

        "Analysis": "Missing specifications",

        "Evidence":

            f"{final_eda_df.isna().any(axis=1).sum()} "

            "training rows contain missing values.",

        "Interpretation":
            "Missing specifications require careful treatment.",

        "Proposed_Action":
            "Fit imputation within cross-validation pipelines."

    }

]

research_findings_report = pd.DataFrame(
    research_findings
)

research_findings_report.to_csv(

    FINAL_REPORT_DIR
    / "eda_research_findings.csv",

    index=False

)

print("\nCONSOLIDATED RESEARCH FINDINGS")

print(

    research_findings_report[

        [
            "Finding_ID",
            "Analysis",
            "Evidence"
        ]

    ].to_string(index=False)

)


# ==========================================================
# 118. FEATURE ENGINEERING RECOMMENDATIONS
# ==========================================================

feature_recommendations = [

    (
        "name",
        "brand, model, variant",
        "Categorical information extraction",
        "Evaluate"
    ),

    (
        "year",
        "vehicle_age",
        "Fixed reference year minus manufacturing year",
        "Evaluate"
    ),

    (
        "km_driven",
        "log_km_driven",
        "Log1p transformation",
        "Evaluate"
    ),

    (
        "year, km_driven",
        "annual_km_estimate",
        "Estimated usage intensity using reference age",
        "Evaluate"
    ),

    (
        "engine_cc",
        "engine_litres",
        "Engine capacity divided by 1000",
        "Evaluate"
    ),

    (
        "max_power_bhp, engine_cc",
        "power_density",
        "Power per litre of engine capacity",
        "Evaluate"
    ),

    (
        "torque_nm, engine_cc",
        "torque_density",
        "Torque per litre of engine capacity",
        "Evaluate"
    ),

    (
        "torque_rpm_min, torque_rpm_max",
        "rpm_range",
        "Maximum RPM minus minimum RPM",
        "Evaluate"
    ),

    (
        "torque_rpm_min, torque_rpm_max",
        "rpm_midpoint",
        "Average of minimum and maximum RPM",
        "Evaluate"
    ),

    (
        "mileage_value, mileage_unit",
        "mileage_kmpl, mileage_kmkg",
        "Separate measurement units",
        "Evaluate"
    ),

    (
        "owner",
        "owner_order",
        "Ordinal encoding with special categories handled",
        "Evaluate"
    ),

    (
        "numerical specifications",
        "missing_indicators",
        "Preserve specification availability information",
        "Evaluate"
    ),

    (
        "fuel, transmission, seller_type",
        "encoded_categories",
        "Model-compatible categorical preprocessing",
        "Retain"
    ),

    (
        "selling_price",
        "log_selling_price",
        "Experimental log1p target transformation",
        "Evaluate"
    )

]

feature_recommendation_report = pd.DataFrame(

    feature_recommendations,

    columns=[

        "Original_Feature",

        "Proposed_Feature",

        "Method",

        "Decision"

    ]

)

feature_recommendation_report.to_csv(

    FINAL_REPORT_DIR
    / "feature_engineering_recommendations.csv",

    index=False

)

print("\nFEATURE ENGINEERING RECOMMENDATIONS")

print(

    feature_recommendation_report.to_string(
        index=False
    )

)


# ==========================================================
# 119. MODEL DEVELOPMENT STRATEGY
# ==========================================================

model_strategy = [

    (
        "Dummy Regressor",
        "Reference baseline",
        "Median price prediction"
    ),

    (
        "Linear Regression",
        "Interpretable baseline",
        "Measure linear predictive performance"
    ),

    (
        "Ridge Regression",
        "L2 regularization",
        "Address correlated predictors"
    ),

    (
        "Lasso Regression",
        "L1 regularization",
        "Investigate sparse coefficients"
    ),

    (
        "Elastic Net",
        "Combined regularization",
        "Evaluate correlated predictor groups"
    ),

    (
        "Decision Tree",
        "Nonlinear baseline",
        "Investigate nonlinear relationships"
    ),

    (
        "Random Forest",
        "Bagging ensemble",
        "Learn nonlinear feature interactions"
    ),

    (
        "Gradient Boosting",
        "Boosting ensemble",
        "Sequential prediction improvement"
    ),

    (
        "XGBoost",
        "Advanced boosting",
        "Regularized nonlinear regression"
    ),

    (
        "LightGBM",
        "Advanced boosting",
        "Efficient gradient boosting"
    ),

    (
        "CatBoost",
        "Categorical boosting",
        "Native categorical feature handling"
    )

]

model_strategy_report = pd.DataFrame(

    model_strategy,

    columns=[

        "Model",

        "Model_Category",

        "Research_Purpose"

    ]

)

model_strategy_report.to_csv(

    FINAL_REPORT_DIR
    / "model_development_strategy.csv",

    index=False

)


# ==========================================================
# 120. RESEARCH LIMITATIONS
# ==========================================================

limitations = [

    (

        "Historical dataset",

        "Recorded prices may not represent the current market.",

        "Describe predictions as historical-data estimates."

    ),

    (

        "Missing observation dates",

        "Exact vehicle age at listing is unavailable.",

        "Use a documented fixed reference year or year directly."

    ),

    (

        "Missing vehicle condition",

        "Accident and service history are unavailable.",

        "Document omitted predictor limitations."

    ),

    (

        "Missing geographical information",

        "Regional price differences cannot be modelled.",

        "Avoid unsupported location-specific claims."

    ),

    (

        "No unique vehicle identifier",

        "Observation independence cannot be fully verified.",

        "Document duplicate and repeated-vehicle risks."

    ),

    (

        "Rare categorical groups",

        "Some brands have limited observations.",

        "Evaluate rare and unseen category handling."

    ),

    (

        "Multicollinearity",

        "Correlated predictors can destabilize coefficients.",

        "Compare regularized models and ablation experiments."

    ),

    (

        "Exploratory statistical testing",

        "Hypotheses were informed by previous EDA.",

        "Do not claim independent confirmatory evidence."

    ),

    (

        "P-value numerical underflow",

        "Extremely small p-values may appear as zero.",

        "Report numerical underflow rather than exact zero."

    ),

    (

        "Missing specifications",

        "Missingness may introduce selection bias.",

        "Use training-fitted imputation and sensitivity analysis."

    ),

    (

        "Brand extraction",

        "Multiword brands may be incorrectly shortened.",

        "Audit brand extraction before model development."

    ),

    (

        "Exploratory regression",

        "In-sample R2 is not generalization performance.",

        "Use cross-validation and reserved test evaluation."

    )

]

limitations_report = pd.DataFrame(

    limitations,

    columns=[

        "Limitation",

        "Research_Impact",

        "Mitigation"

    ]

)

limitations_report.to_csv(

    FINAL_REPORT_DIR
    / "research_limitations.csv",

    index=False

)


# ==========================================================
# 121. FINAL EDA SUMMARY
# ==========================================================

final_eda_summary = pd.DataFrame({

    "Metric": [

        "Training Records",

        "Test Records",

        "Original Target Skewness",

        "Log Target Skewness",

        "Strongest Pearson Feature",

        "Strongest Pearson Correlation",

        "Strongest Spearman Feature",

        "Strongest Spearman Correlation",

        "Highly Correlated Predictor Pairs",

        "Highest VIF Feature",

        "Highest VIF",

        "Exploratory In-Sample R2",

        "Primary Hypothesis Tests",

        "Significant Primary Tests",

        "Non-Significant Primary Tests",

        "Posthoc Comparisons",

        "Significant Posthoc Comparisons",

        "Total EDA Visualizations",

        "Research Findings",

        "Feature Engineering Recommendations",

        "Proposed Models",

        "Documented Research Limitations"

    ],

    "Value": [

        len(final_eda_df),

        len(test_df),

        target_skewness,

        log_target_skewness,

        strongest_pearson["Feature"],

        strongest_pearson["Pearson_Correlation"],

        strongest_spearman["Feature"],

        strongest_spearman["Spearman_Correlation"],

        len(final_high_correlation),

        highest_vif["Feature"],

        highest_vif["VIF"],

        exploratory_r2,

        len(final_hypothesis),

        significant_primary,

        len(non_significant_tests),

        len(final_posthoc),

        significant_posthoc_count,

        total_eda_figures,

        len(research_findings_report),

        len(feature_recommendation_report),

        len(model_strategy_report),

        len(limitations_report)

    ]

})

final_eda_summary.to_csv(

    FINAL_REPORT_DIR
    / "final_eda_summary.csv",

    index=False

)

print("\nFINAL EDA SUMMARY")

print(

    final_eda_summary.to_string(
        index=False
    )

)


# ==========================================================
# 122. GENERATE GITHUB-READY MARKDOWN REPORT
# ==========================================================

markdown_lines = [

    "# Exploratory Data Analysis Report",

    "",

    "## Intelligent Used Car Price Prediction",

    "",

    "### MSc Data Science Project",

    "",

    "## 1. Dataset and Methodology",

    "",

    f"- Training observations: {len(final_eda_df)}",

    f"- Reserved test observations: {len(test_df)}",

    "- Model-guiding EDA performed on training data.",

    "- No permanent imputation performed during EDA.",

    "- Statistical significance level: 0.05.",

    "- Holm correction applied to multiple comparisons.",

    "",

    "## 2. Target Distribution",

    "",

    f"- Original price skewness: {target_skewness:.4f}",

    f"- Log price skewness: {log_target_skewness:.4f}",

    "",

    "Original and log-transformed targets will be compared "

    "using cross-validation and original INR-scale metrics.",

    "",

    "## 3. Key Research Findings",

    ""

]

for _, finding in research_findings_report.iterrows():

    markdown_lines.extend([

        f"### {finding['Finding_ID']} - "
        f"{finding['Analysis']}",

        "",

        f"- Evidence: {finding['Evidence']}",

        f"- Interpretation: {finding['Interpretation']}",

        f"- Proposed action: {finding['Proposed_Action']}",

        ""

    ])

markdown_lines.extend([

    "## 4. Statistical Hypothesis Testing",

    "",

    f"- Primary tests: {len(final_hypothesis)}",

    f"- Significant primary tests: {significant_primary}",

    f"- Post-hoc comparisons: {len(final_posthoc)}",

    f"- Significant post-hoc comparisons: "
    f"{significant_posthoc_count}",

    "",

    "### Non-significant results",

    ""

])

for _, result in non_significant_tests.iterrows():

    markdown_lines.append(

        f"- {result['Feature']}: "

        f"adjusted p-value = "

        f"{result['Adjusted_P_Value']:.6g}"

    )

markdown_lines.extend([

    "",

    "Statistical significance does not establish causation "

    "or guarantee predictive importance.",

    "",

    "## 5. Feature Engineering Strategy",

    ""

])

for _, recommendation in (
    feature_recommendation_report.iterrows()
):

    markdown_lines.append(

        f"- **{recommendation['Proposed_Feature']}**: "

        f"{recommendation['Method']}."

    )

markdown_lines.extend([

    "",

    "## 6. Proposed Machine Learning Models",

    ""

])

for _, model in model_strategy_report.iterrows():

    markdown_lines.append(

        f"- **{model['Model']}**: "

        f"{model['Research_Purpose']}."

    )

markdown_lines.extend([

    "",

    "## 7. Model Evaluation Strategy",

    "",

    "- Use identical cross-validation folds for model comparison.",

    "- Fit learned preprocessing within each training fold.",

    "- Compare MAE, RMSE and R2 on the original INR scale.",

    "- Compare original and log-transformed targets.",

    "- Evaluate feature ablation and engineered features.",

    "- Reserve the test dataset for final evaluation.",

    "- Report model limitations and subgroup performance.",

    "",

    "## 8. Research Limitations",

    ""

])

for _, limitation in limitations_report.iterrows():

    markdown_lines.extend([

        f"### {limitation['Limitation']}",

        "",

        f"- Impact: {limitation['Research_Impact']}",

        f"- Mitigation: {limitation['Mitigation']}",

        ""

    ])

markdown_lines.extend([

    "## 9. Visualization Inventory",

    ""

])

for _, category in figure_inventory_report.iterrows():

    markdown_lines.append(

        f"- {category['Analysis_Category']}: "

        f"{category['Figure_Count']} figures"

    )

markdown_lines.extend([

    "",

    f"Total EDA visualizations: {total_eda_figures}",

    "",

    "## 10. Conclusion",

    "",

    "The exploratory analysis identified important numerical "

    "and categorical associations, potential nonlinear "

    "relationships, multicollinearity and data quality concerns.",

    "",

    "The findings provide a foundation for advanced feature "

    "engineering and controlled machine learning experiments.",

    "",

    "Final predictive performance has not yet been established.",

    ""

])

markdown_report_path = (

    FINAL_REPORT_DIR

    / "EDA_RESEARCH_REPORT.md"

)

markdown_report_path.write_text(

    "\n".join(markdown_lines),

    encoding="utf-8"

)

print("\nMarkdown research report generated:")

print(markdown_report_path)


# ==========================================================
# 123. FINAL EDA VALIDATION
# ==========================================================

assert len(final_eda_df) == len(train_df), (

    "Training record count changed during EDA."

)

assert final_eda_df[
    "selling_price"
].notna().all(), (

    "Missing target values detected."

)

assert (

    final_eda_df["selling_price"] > 0

).all(), (

    "Invalid target values detected."

)

assert len(final_hypothesis) > 0

assert markdown_report_path.exists()

print("\nFinal EDA validation passed.")


# ==========================================================
# 124. PHASE 3 COMPLETION
# ==========================================================

print("\n" + "=" * 70)

print(
    "PHASE 3 - EXPLORATORY DATA ANALYSIS COMPLETED"
)

print("=" * 70)

print("\nCompleted EDA sections:")

print("1. Descriptive Analysis")

print("2. Univariate Analysis")

print("3. Bivariate Analysis")

print("4. Multivariate Analysis")

print("5. Statistical Hypothesis Testing")

print("6. Final EDA Findings")

print("\nTotal training records:", len(final_eda_df))

print("Reserved test records:", len(test_df))

print("Total EDA visualizations:", total_eda_figures)

print("\nFinal research reports saved to:")

print(FINAL_REPORT_DIR)

print("\nNo permanent feature engineering performed.")

print("No final predictive model selected.")

print("Reserved test data remains unchanged.")

print("\nNEXT PHASE:")

print("PHASE 4 - ADVANCED FEATURE ENGINEERING")

print("=" * 70)
