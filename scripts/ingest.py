
from pathlib import Path
import pandas as pd
import re

# ==========================================
# 1. DEFINE PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "superstore.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "superstore_cleaned.csv"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_FILE = REPORT_DIR / "data_quality_report.txt"

# Create output directories if they do not exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. STANDARDIZE COLUMN NAMES
# ==========================================

def standardize_column_name(column):
    column = str(column).strip().lower()

    # Replace special characters with underscores
    column = re.sub(r"[^a-z0-9]+", "_", column)

    return column.strip("_")


# ==========================================
# 3. LOAD RAW DATASET
# ==========================================

def main():

    print("\n========== DATA ENGINEERING PIPELINE ==========\n")

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_FILE}"
        )

    try:
        df = pd.read_csv(RAW_FILE, encoding="utf-8-sig")
    except UnicodeDecodeError:
        print("UTF-8 encoding failed. Trying Windows-1252...")
        df = pd.read_csv(RAW_FILE, encoding="cp1252")

    # Initial dataset information
    initial_rows = len(df)
    initial_columns = len(df.columns)

    print("STEP 1: DATASET LOADED")
    print("----------------------------------")
    print(f"Total records: {initial_rows}")
    print(f"Total columns: {initial_columns}")

    print("\nOriginal column names:")
    print(df.columns.tolist())

    # ==========================================
    # 4. INSPECT DATASET
    # ==========================================

    print("\nSTEP 2: DATASET INSPECTION")
    print("----------------------------------")

    print("\nDataset information:")
    print(df.info())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nData types:")
    print(df.dtypes)

    missing_before = df.isnull().sum().sum()
    duplicates_before = df.duplicated().sum()

    # ==========================================
    # 5. STANDARDIZE COLUMN NAMES
    # ==========================================

    df.columns = [
        standardize_column_name(col)
        for col in df.columns
    ]

    # Handle common variations in column names
    column_aliases = {
        "orderdate": "order_date",
        "shipdate": "ship_date",
        "subcategory": "sub_category",
        "customerid": "customer_id",
        "productid": "product_id",
        "orderid": "order_id",
        "rowid": "row_id"
    }

    df = df.rename(columns=column_aliases)

    if df.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names found after standardization."
        )

    # ==========================================
    # 6. REMOVE DUPLICATE RECORDS
    # ==========================================

    duplicates_removed = int(df.duplicated().sum())

    df = df.drop_duplicates().copy()

    print("\nSTEP 3: DUPLICATE REMOVAL")
    print("----------------------------------")
    print(f"Duplicates removed: {duplicates_removed}")

    # ==========================================
    # 7. HANDLE MISSING VALUES
    # ==========================================

    print("\nSTEP 4: MISSING VALUE HANDLING")
    print("----------------------------------")

    missing_category_before = 0

    if "category" in df.columns:

        missing_category_before = int(
            df["category"].isnull().sum()
        )

        # Preserve records with missing categories
        df["category"] = (
            df["category"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
        )

        df.loc[
            df["category"] == "",
            "category"
        ] = "Unknown"

    print(
        f"Missing category values handled: "
        f"{missing_category_before}"
    )

    # Do not blindly delete rows containing missing values.
    # Other missing values are retained and reported.

    # ==========================================
    # 8. CONVERT DATA TYPES
    # ==========================================

    print("\nSTEP 5: DATA TYPE CONVERSION")
    print("----------------------------------")

    date_columns = [
        "order_date",
        "ship_date"
    ]

    numeric_columns = [
        "sales",
        "profit",
        "quantity",
        "discount"
    ]

    for column in date_columns:

        if column in df.columns:

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            print(f"Converted {column} to datetime.")

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            print(f"Converted {column} to numeric.")

    # ==========================================
    # 9. VALIDATE DATA
    # ==========================================

    print("\nSTEP 6: DATA QUALITY VALIDATION")
    print("----------------------------------")

    required_columns = [
        "order_date",
        "sales",
        "category"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # Check invalid order dates
    invalid_order_dates = int(
        df["order_date"].isnull().sum()
    )

    # Check invalid sales values
    invalid_sales = int(
        df["sales"].isnull().sum()
    )

    negative_sales = int(
        (df["sales"] < 0).sum()
    )

    # Check missing product categories
    missing_categories = int(
        df["category"].isnull().sum()
        + (df["category"] == "Unknown").sum()
    )

    # Check remaining duplicates
    remaining_duplicates = int(
        df.duplicated().sum()
    )

    # Check expected columns
    expected_columns_present = all(
        col in df.columns
        for col in required_columns
    )

    # Check numerical data types
    sales_is_numeric = pd.api.types.is_numeric_dtype(
        df["sales"]
    )

    # Check date data type
    order_date_is_datetime = pd.api.types.is_datetime64_any_dtype(
        df["order_date"]
    )

    # ==========================================
    # 10. SAVE CLEANED DATASET
    # ==========================================

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSTEP 7: CLEANED DATASET SAVED")
    print("----------------------------------")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Final records: {len(df)}")
    print(f"Final columns: {len(df.columns)}")

    # ==========================================
    # 11. GENERATE DATA QUALITY REPORT
    # ==========================================

    quality_checks = [
        ("Required columns present", expected_columns_present),
        ("No remaining duplicate records", remaining_duplicates == 0),
        ("Order dates valid", invalid_order_dates == 0),
        ("Sales values numeric", sales_is_numeric),
        ("No missing product categories", missing_categories == 0),
        ("Order date has datetime type", order_date_is_datetime)
    ]

    report = []

    report.append("DATA QUALITY VALIDATION REPORT")
    report.append("=" * 45)

    report.append("\n1. DATASET SUMMARY")
    report.append("-" * 30)
    report.append(f"Original records: {initial_rows}")
    report.append(f"Original columns: {initial_columns}")
    report.append(f"Final records: {len(df)}")
    report.append(f"Final columns: {len(df.columns)}")

    report.append("\n2. DATA CLEANING SUMMARY")
    report.append("-" * 30)
    report.append(f"Duplicates removed: {duplicates_removed}")
    report.append(f"Missing values before cleaning: {missing_before}")
    report.append(f"Missing category values handled: {missing_category_before}")

    report.append("\n3. DATA QUALITY CHECKS")
    report.append("-" * 30)

    for check_name, passed in quality_checks:
        status = "PASS" if passed else "FAIL"
        report.append(f"{check_name}: {status}")

    report.append("\n4. DATA QUALITY ISSUES")
    report.append("-" * 30)
    report.append(f"Invalid order dates: {invalid_order_dates}")
    report.append(f"Missing or non-numeric sales: {invalid_sales}")
    report.append(f"Negative sales values: {negative_sales}")
    report.append(f"Missing or unknown categories: {missing_categories}")
    report.append(f"Remaining duplicates: {remaining_duplicates}")

    report.append("\n5. FINAL DATA TYPES")
    report.append("-" * 30)

    for column, dtype in df.dtypes.items():
        report.append(f"{column}: {dtype}")

    report.append("\n6. MISSING VALUES AFTER CLEANING")
    report.append("-" * 30)

    for column, count in df.isnull().sum().items():
        report.append(f"{column}: {count}")

    report.append("\n7. FINAL RESULT")
    report.append("-" * 30)

    passed_checks = sum(
        passed for _, passed in quality_checks
    )

    total_checks = len(quality_checks)

    report.append(
        f"Checks passed: {passed_checks}/{total_checks}"
    )

    report.append(
        f"Overall status: "
        f"{'PASS' if passed_checks == total_checks else 'REVIEW REQUIRED'}"
    )

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n".join(report))

    print("\nReport saved successfully:")
    print(REPORT_FILE)

    print("\n========== PIPELINE COMPLETED ==========\n")


if __name__ == "__main__":
    main()
