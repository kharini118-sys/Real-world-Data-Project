import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Load dataset
df = pd.read_csv("dataset/retail_sales_data.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Data cleaning
df = df.drop_duplicates()
df["Date"] = pd.to_datetime(df["Date"])
df["Month"] = df["Date"].dt.month

# Save cleaned data
df.to_csv("dataset/cleaned_retail_sales_data.csv", index=False)

# Sales by category
category_sales = df.groupby("Product_Category")["Sales"].sum().sort_values(ascending=False)

plt.figure(figsize=(7,4))
category_sales.plot(kind="bar")
plt.title("Total Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("visuals/sales_by_category.png")
plt.close()

# Profit by region
region_profit = df.groupby("Region")["Profit"].sum().sort_values(ascending=False)

plt.figure(figsize=(7,4))
region_profit.plot(kind="bar")
plt.title("Profit by Region")
plt.xlabel("Region")
plt.ylabel("Total Profit")
plt.tight_layout()
plt.savefig("visuals/profit_by_region.png")
plt.close()

# Monthly sales trend
monthly_sales = df.groupby("Month")["Sales"].sum()

plt.figure(figsize=(7,4))
monthly_sales.plot(kind="line", marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("visuals/monthly_sales_trend.png")
plt.close()

# Correlation heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("visuals/correlation_heatmap.png")
plt.close()

# Predictive Modeling: Predict Sales
model_df = df.copy()

label_encoders = {}
for col in ["Product_Category", "Region"]:
    le = LabelEncoder()
    model_df[col] = le.fit_transform(model_df[col])
    label_encoders[col] = le

X = model_df[["Product_Category", "Region", "Units_Sold", "Unit_Price", "Discount", "Marketing_Spend", "Customer_Rating", "Month"]]
y = model_df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestRegressor(random_state=42, n_estimators=100)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Actual vs Predicted plot
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.savefig("visuals/actual_vs_predicted_sales.png")
plt.close()

# Save model
joblib.dump(model, "models/retail_sales_prediction_model.pkl")

# Report
top_category = category_sales.idxmax()
top_region = region_profit.idxmax()

report = f"""
REAL-WORLD RETAIL DATA PROJECT REPORT
=====================================

Domain: Retail Analytics

Objective:
Analyze retail sales data and build a machine learning model to predict sales.

Dataset:
The dataset contains order details such as product category, region, units sold,
unit price, discount, marketing spend, customer rating, sales, and profit.

Key Findings:
1. Highest sales category: {top_category}
2. Most profitable region: {top_region}
3. Units sold and unit price strongly influence sales.
4. Marketing spend and customer rating also support sales growth.
5. Monthly sales trend helps identify business performance over time.

Model Used:
Random Forest Regressor

Model Evaluation:
Mean Absolute Error: {mae:.2f}
R2 Score: {r2:.2f}

Conclusion:
The project shows how real-world retail data can be cleaned, analyzed, visualized,
and used for prediction. This helps businesses understand sales trends, identify
important factors, and make better decisions.
"""

with open("reports/retail_data_project_report.txt", "w") as f:
    f.write(report)

print("\nReal-world Retail Data Project Completed Successfully!")
print("Visuals saved in visuals/ folder")
print("Report saved in reports/ folder")
print("Model saved in models/ folder")
