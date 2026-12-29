
# Phase 1: Data Understanding
# Intelligent Used Car Price Prediction

import pandas as pd
import numpy as np
from pathlib import Path

# Display settings
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)

# Define dataset path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Car details v3.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("INTELLIGENT USED CAR PRICE PREDICTION")
print("PHASE 1: DATA UNDERSTANDING")
print("=" * 70)

# First five records
print("\n1. FIRST FIVE RECORDS")
print(df.head())

# Last five records
print("\n2. LAST FIVE RECORDS")
print(df.tail())

# Dataset dimensions
print("\n3. DATASET DIMENSIONS")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Column names
print("\n4. COLUMN NAMES")
print(df.columns.tolist())

# Dataset information
print("\n5. DATASET INFORMATION")
df.info()

# Data types
print("\n6. DATA TYPES")
print(df.dtypes)

# Descriptive statistics
print("\n7. NUMERICAL STATISTICS")
print(df.describe().T)

# Categorical statistics
print("\n8. CATEGORICAL STATISTICS")
print(df.describe(include=["object", "string"]).T)

# Missing values
print("\n9. MISSING VALUES")
print(df.isnull().sum())

# Duplicate records
print("\n10. DUPLICATE RECORDS")
print("Total duplicates:", df.duplicated().sum())

# Unique values
print("\n11. UNIQUE VALUES")
print(df.nunique())

print("\n" + "=" * 70)
print("INITIAL DATA UNDERSTANDING COMPLETED")
print("=" * 70)

# 12. Detailed data quality audit

print("\n12. DATA QUALITY AUDIT")

data_audit = pd.DataFrame({
    "Data_Type": df.dtypes.astype(str),
    "Total_Records": len(df),
    "Non_Null_Count": df.notnull().sum(),
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (
        df.isnull().mean() * 100
    ).round(2),
    "Unique_Values": df.nunique()
})

print(data_audit)

# Define report directory
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Export data audit report
data_audit.to_csv(
    REPORT_DIR / "data_audit_report.csv",
    index_label="Feature"
)

# Export descriptive statistics
df.describe(include="all").T.to_csv(
    REPORT_DIR / "descriptive_statistics.csv",
    index_label="Feature"
)

# Create dataset summary
dataset_summary = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Total Columns",
        "Numerical Columns",
        "Non-Numerical Columns",
        "Duplicate Records",
        "Duplicate Percentage",
        "Total Missing Cells",
        "Rows With Missing Values",
        "Average Selling Price",
        "Median Selling Price",
        "Minimum Selling Price",
        "Maximum Selling Price"
    ],

    "Value": [
        len(df),
        df.shape[1],
        df.select_dtypes(include="number").shape[1],
        df.select_dtypes(exclude="number").shape[1],
        df.duplicated().sum(),
        round(df.duplicated().mean() * 100, 2),
        df.isnull().sum().sum(),
        df.isnull().any(axis=1).sum(),
        round(df["selling_price"].mean(), 2),
        df["selling_price"].median(),
        df["selling_price"].min(),
        df["selling_price"].max()
    ]
})

print("\n13. DATASET SUMMARY")
print(dataset_summary)

# Export dataset summary
dataset_summary.to_csv(
    REPORT_DIR / "dataset_summary.csv",
    index=False
)

print("\nReports generated successfully!")
print("Report location:", REPORT_DIR)

print("\n" + "=" * 70)
print("PHASE 1 COMPLETED SUCCESSFULLY")
print("=" * 70)
