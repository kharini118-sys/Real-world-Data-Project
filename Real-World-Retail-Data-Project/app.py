import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Real-world Retail Data Analytics Dashboard")

df = pd.read_csv("dataset/cleaned_retail_sales_data.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Key Metrics")
col1, col2, col3 = st.columns(3)
col1.metric("Total Sales", f"₹{df['Sales'].sum():,.0f}")
col2.metric("Total Profit", f"₹{df['Profit'].sum():,.0f}")
col3.metric("Total Orders", len(df))

st.subheader("Sales by Product Category")
category_sales = df.groupby("Product_Category")["Sales"].sum()
fig1, ax1 = plt.subplots()
category_sales.plot(kind="bar", ax=ax1)
ax1.set_ylabel("Sales")
st.pyplot(fig1)

st.subheader("Profit by Region")
region_profit = df.groupby("Region")["Profit"].sum()
fig2, ax2 = plt.subplots()
region_profit.plot(kind="bar", ax=ax2)
ax2.set_ylabel("Profit")
st.pyplot(fig2)

st.subheader("Correlation Heatmap")
fig3, ax3 = plt.subplots(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax3)
st.pyplot(fig3)
