
# =====================================================
# RETAIL SALES INTELLIGENCE
# STAGE 6 - AI/ML SALES PREDICTION
# =====================================================

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "aiml" / "monthly_sales.csv"

MODEL_DIR = PROJECT_ROOT / "aiml" / "models"
OUTPUT_DIR = PROJECT_ROOT / "aiml" / "outputs"

MODEL_FILE = MODEL_DIR / "sales_linear_regression.pkl"

PREDICTION_FILE = OUTPUT_DIR / "monthly_sales_predictions.csv"

EVALUATION_FILE = OUTPUT_DIR / "model_evaluation.txt"

GRAPH_FILE = OUTPUT_DIR / "actual_vs_predicted.png"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD MONTHLY SALES DATASET
# =====================================================

print("\n============================================")
print("RETAIL SALES - MACHINE LEARNING PIPELINE")
print("============================================")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

required_columns = [
    "month_start",
    "total_revenue",
    "total_orders",
    "total_quantity",
    "total_profit"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nSTEP 1: DATASET LOADED")
print("--------------------------------------------")

print("Total records:", len(df))
print("Columns:", df.columns.tolist())

print("\nFirst five records:")
print(df.head())


# =====================================================
# 3. DATA CLEANING AND VALIDATION
# =====================================================

print("\nSTEP 2: DATA VALIDATION")
print("--------------------------------------------")

# Convert date column
df["month_start"] = pd.to_datetime(
    df["month_start"],
    errors="coerce"
)

# Convert numerical columns
numeric_columns = [
    "total_revenue",
    "total_orders",
    "total_quantity",
    "total_profit"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Remove rows with invalid dates or target values
df = df.dropna(
    subset=["month_start", "total_revenue"]
).copy()

# Remove duplicate monthly records
df = df.drop_duplicates(
    subset=["month_start"],
    keep="last"
)

# Sort chronologically
df = df.sort_values("month_start").reset_index(drop=True)

# Ensure one record per month
if df["month_start"].dt.to_period("M").duplicated().any():
    raise ValueError(
        "Multiple records found for the same month. "
        "Aggregate them before training."
    )

# Check sufficient data
if len(df) < 12:
    raise ValueError(
        "At least 12 monthly records are required "
        "for this project. More historical data is recommended."
    )

if (df["total_revenue"] < 0).any():
    print("Warning: Negative revenue values detected. Review them.")

print("Valid monthly records:", len(df))
print("Start month:", df["month_start"].min())
print("Latest month:", df["month_start"].max())

print("Dataset validation completed.")


# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

print("\nSTEP 3: FEATURE ENGINEERING")
print("--------------------------------------------")

# Extract year and month
df["year"] = df["month_start"].dt.year

df["month"] = df["month_start"].dt.month

# Create sequential time index
df["time_index"] = np.arange(1, len(df) + 1)

# Input features
feature_columns = [
    "year",
    "month",
    "time_index"
]

X = df[feature_columns]

# Target variable
y = df["total_revenue"]

print("Input features:")
print(X.head())

print("\nTarget variable:")
print(y.head())


# =====================================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# =====================================================

print("\nSTEP 4: TRAIN-TEST SPLIT")
print("--------------------------------------------")

split_index = int(len(df) * 0.8)

if split_index < 2 or len(df) - split_index < 2:
    raise ValueError(
        "Not enough records for a reliable chronological "
        "train-test evaluation."
    )

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# =====================================================
# 6. TRAIN LINEAR REGRESSION MODEL
# =====================================================

print("\nSTEP 5: MODEL TRAINING")
print("--------------------------------------------")

evaluation_model = LinearRegression()

evaluation_model.fit(
    X_train,
    y_train
)

print("Linear Regression model trained successfully.")


# =====================================================
# 7. PREDICT TEST DATA
# =====================================================

print("\nSTEP 6: TEST DATA PREDICTION")
print("--------------------------------------------")

y_pred = evaluation_model.predict(X_test)

comparison = pd.DataFrame({
    "month_start": df.loc[X_test.index, "month_start"].values,
    "actual_sales": y_test.values,
    "predicted_sales": y_pred
})

print("\nActual vs Predicted Sales:")
print(comparison.to_string(index=False))


# =====================================================
# 8. MODEL EVALUATION
# =====================================================

print("\nSTEP 7: MODEL EVALUATION")
print("--------------------------------------------")

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(
    y_test,
    y_pred
)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")


# Save evaluation results
evaluation_text = f"""
RETAIL SALES - MODEL EVALUATION REPORT
============================================

Model: Linear Regression

Dataset Summary:
----------------
Total monthly records: {len(df)}
Training records: {len(X_train)}
Testing records: {len(X_test)}

Date Range:
-----------
First month: {df['month_start'].min().date()}
Latest month: {df['month_start'].max().date()}

Evaluation Metrics:
-------------------
Mean Absolute Error (MAE): {mae:.2f}
Root Mean Squared Error (RMSE): {rmse:.2f}
R2 Score: {r2:.4f}

Interpretation:
---------------
MAE measures the average absolute prediction error.
RMSE penalizes larger prediction errors.
R2 measures how well the model explains variation
in the test dataset.

These metrics evaluate historical test predictions.
They do not guarantee future prediction accuracy.

"""

EVALUATION_FILE.write_text(
    evaluation_text,
    encoding="utf-8"
)


# =====================================================
# 9. PLOT ACTUAL VS PREDICTED SALES
# =====================================================

print("\nSTEP 8: GENERATING GRAPH")
print("--------------------------------------------")

plt.figure(figsize=(12, 6))

plt.plot(
    comparison["month_start"],
    comparison["actual_sales"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    comparison["month_start"],
    comparison["predicted_sales"],
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Monthly Sales")

plt.xlabel("Month")
plt.ylabel("Revenue")

plt.xticks(rotation=45)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    GRAPH_FILE,
    dpi=300
)

plt.close()

print("Graph saved successfully.")


# =====================================================
# 10. TRAIN FINAL MODEL USING ALL DATA
# =====================================================

print("\nSTEP 9: FINAL MODEL TRAINING")
print("--------------------------------------------")

final_model = LinearRegression()

final_model.fit(
    X,
    y
)

# Save trained model
joblib.dump(
    final_model,
    MODEL_FILE
)

print("Final model saved:", MODEL_FILE)


# =====================================================
# 11. PREDICT NEXT THREE MONTHS
# =====================================================

print("\nSTEP 10: FUTURE SALES PREDICTION")
print("--------------------------------------------")

latest_month = df["month_start"].max()

future_dates = pd.date_range(
    start=latest_month + pd.offsets.MonthBegin(1),
    periods=3,
    freq="MS"
)

future_df = pd.DataFrame({
    "month_start": future_dates
})

future_df["year"] = future_df["month_start"].dt.year

future_df["month"] = future_df["month_start"].dt.month

future_df["time_index"] = np.arange(
    len(df) + 1,
    len(df) + 4
)

future_X = future_df[feature_columns]

future_predictions = final_model.predict(future_X)

# Store prediction results
future_df["predicted_revenue"] = future_predictions

# Add prediction status for negative estimates
future_df["prediction_status"] = np.where(
    future_df["predicted_revenue"] < 0,
    "Review negative prediction",
    "Estimated"
)

# Save future predictions
future_df.to_csv(
    PREDICTION_FILE,
    index=False
)

print("\nFuture Sales Predictions:")

print(
    future_df[
        ["month_start", "predicted_revenue", "prediction_status"]
    ].to_string(index=False)
)


# =====================================================
# 12. FINAL OUTPUT SUMMARY
# =====================================================

print("\n============================================")
print("AI/ML PIPELINE COMPLETED")
print("============================================")

print("\nGenerated Files:")

print("Model:", MODEL_FILE)
print("Evaluation:", EVALUATION_FILE)
print("Predictions:", PREDICTION_FILE)
print("Graph:", GRAPH_FILE)

print("\nAll outputs generated successfully!")
