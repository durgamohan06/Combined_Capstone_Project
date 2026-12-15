# Retail Sales Intelligence

An integrated Data Engineering, Microsoft Fabric, and AI/ML project that transforms raw retail sales data into meaningful business insights and future sales predictions.

## 1. Project Overview

Retail businesses generate large amounts of sales data every day. Analyzing this data manually can make it difficult to understand sales performance, identify trends, and estimate future revenue.

The **Retail Sales Intelligence** project aims to build a simple end-to-end analytics solution that processes retail sales data, stores and transforms it using Microsoft Fabric, and applies Machine Learning to predict future sales.

The project combines three major technical areas:

- **Data Engineering:** Data ingestion, cleaning, validation, and transformation using Python and Pandas.
- **Microsoft Fabric:** Lakehouse storage, Medallion Architecture, SQL analysis, and Power BI reporting.
- **AI/ML:** Monthly sales forecasting using Python and Scikit-learn.

## 2. Project Objectives

- Collect and process retail sales data.
- Identify and handle missing values, duplicate records, and invalid data.
- Implement a Bronze, Silver, and Gold data architecture.
- Store and transform data using Microsoft Fabric.
- Perform business analysis using SQL.
- Develop an interactive Power BI sales dashboard.
- Build a Machine Learning model to predict future monthly sales.
- Integrate sales predictions into Microsoft Fabric and Power BI.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Engineering | Data Ingestion, Data Cleaning, Data Validation |
| Cloud Data Platform | Microsoft Fabric |
| Data Storage | Fabric Lakehouse, Delta Lake |
| Data Transformation | PySpark |
| Query Language | SQL |
| Data Visualization | Power BI, DAX |
| Machine Learning | Scikit-learn |
| ML Algorithm | Linear Regression |
| Development Tools | VS Code, Git, GitHub |

## 4. Dataset

The project uses the Sample Superstore Sales dataset.

The dataset contains retail transaction information, including:

- Order ID
- Order Date
- Customer Name
- Product Name
- Category
- Sub-Category
- Sales
- Quantity
- Discount
- Profit
- Region

**Dataset Source:** [Sample Superstore Dataset – Kaggle](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)

The original dataset is maintained separately from the processed data to preserve the raw source.

## 5. Project Architecture

The project follows a simple end-to-end architecture consisting of three major components.

### 5.1 Data Engineering Layer

Python and Pandas are used to ingest, inspect, clean, and validate the raw retail sales dataset.

Main activities:

- Read the raw CSV dataset.
- Inspect dataset structure and data types.
- Identify missing values and duplicate records.
- Standardize column names and data types.
- Validate sales and quantity values.
- Generate a cleaned dataset.

### 5.2 Microsoft Fabric Layer

Microsoft Fabric is used as the central data storage and analytics platform.

The project implements the Medallion Architecture.

| Layer | Description |
|---|---|
| Bronze | Stores the original raw sales data. |
| Silver | Contains cleaned and validated sales data. |
| Gold | Contains aggregated business data for reporting and forecasting. |

Expected Gold tables:

- `gold_monthly_sales`
- `gold_category_sales`
- `gold_region_sales`

SQL is used for business analysis, and Power BI is used to create an interactive sales dashboard.

### 5.3 AI/ML Layer

Machine Learning is used to estimate future monthly sales based on historical sales information.

The project uses Linear Regression from Scikit-learn.

Main activities:

- Prepare historical monthly sales data.
- Extract time-based features.
- Split historical data into training and testing datasets.
- Train a Linear Regression model.
- Evaluate the model using MAE, RMSE, and R².
- Generate future monthly sales predictions.
- Visualize actual and predicted sales.

## 6. Project Workflow

The overall workflow is:

1. Collect the raw retail sales dataset.
2. Ingest and clean the data using Python and Pandas.
3. Upload the raw data into the Microsoft Fabric Lakehouse.
4. Transform the data using PySpark notebooks.
5. Create Bronze, Silver, and Gold data layers.
6. Perform SQL-based business analysis.
7. Develop an interactive Power BI dashboard.
8. Export monthly sales data for Machine Learning.
9. Train and evaluate the sales prediction model.
10. Generate future sales predictions.
11. Load prediction results back into the Fabric Lakehouse.
12. Integrate predictions into the Power BI dashboard.

## 7. Power BI Dashboard

The dashboard is designed to provide an overview of retail sales performance.

Expected dashboard components:

| Visualization | Purpose |
|---|---|
| Total Revenue | Displays overall sales revenue. |
| Total Profit | Displays total profit generated. |
| Total Orders | Displays the number of orders. |
| Total Quantity Sold | Displays the total quantity sold. |
| Monthly Sales Trend | Shows changes in sales over time. |
| Sales by Category | Compares product category performance. |
| Sales by Region | Compares regional sales performance. |
| Top Products | Identifies products with the highest sales. |
| Sales Forecast | Displays historical and predicted sales. |

## 8. Machine Learning Model

The project uses Linear Regression to predict future monthly sales.

**Input Features:**
- Year
- Month
- Sequential time index

**Target Variable:**
- Monthly Sales

**Evaluation Metrics:**

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The model's performance is evaluated using historical data before generating future predictions.

## 9. Project Folder Structure

```text
retail-sales-intelligence/
│
├── data/
│   ├── raw/
│   │   └── superstore.csv
│   │
│   └── processed/
│       └── superstore_cleaned.csv
│
├── data_engineering/
│   ├── ingest.py
│   └── requirements.txt
│
├── fabric/
│   ├── notebooks/
│   │   ├── 01_data_transformation
│   │   └── 02_sales_analysis
│   │
│   └── documentation/
│
├── aiml/
│   ├── monthly_sales.csv
│   ├── sales_prediction.py
│   └── requirements.txt
│
├── reports/
│   └── README.md
│
├── screenshots/
│
├── README.md
└── .gitignore
```

## 10. Expected Project Outcomes

After completing the project, the solution will provide:

- A cleaned and validated retail sales dataset.
- A working data processing workflow using Python.
- A Microsoft Fabric Lakehouse with Bronze, Silver, and Gold layers.
- SQL-based retail sales analysis.
- An interactive Power BI dashboard.
- A trained and evaluated Machine Learning model.
- Future monthly sales predictions.
- An integrated dashboard showing historical and predicted sales.

## 11. Learning Outcomes

This project provides practical experience in:

- Data ingestion and data preprocessing.
- Data quality validation.
- Python-based data engineering.
- Microsoft Fabric Lakehouse architecture.
- PySpark and SQL-based transformations.
- Power BI dashboard development.
- Machine Learning model development and evaluation.
- Integrating Machine Learning outputs with an analytics platform.
- Version control and project documentation using GitHub.

## 12. Project Status

**Status:** In Development

The project is being implemented in stages, covering Data Engineering, Microsoft Fabric, and AI/ML.

Individual components and their integration will be validated throughout development.

## 13. Conclusion

Retail Sales Intelligence demonstrates how Data Engineering, Microsoft Fabric, and Machine Learning can work together to transform raw retail data into useful business insights.

By combining data processing, centralized storage, business intelligence, and sales forecasting in one solution, the project provides a practical understanding of an end-to-end data analytics workflow.