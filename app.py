
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="European Banking Churn Analytics",
    page_icon="🏦",
    layout="wide"
)

# Title
st.title("🏦 European Banking Customer Churn Analytics")
st.write("Customer segmentation and churn pattern analysis")

# Load data
df = pd.read_csv("European_Bank.csv")

# Create segments
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[17, 29, 45, 59, 100],
    labels=["Under 30", "30-45", "46-60", "60+"]
)

df["ActivityGroup"] = df["IsActiveMember"].map({
    0: "Inactive",
    1: "Active"
})

df["BalanceGroup"] = pd.cut(
    df["Balance"],
    bins=[-1, 0, 50000, 150000, float("inf")],
    labels=[
        "Zero Balance",
        "Low Balance",
        "Medium Balance",
        "High Balance"
    ]
)

threshold = df["Balance"].quantile(0.75)

df["CustomerValue"] = np.where(
    df["Balance"] >= threshold,
    "High Value",
    "Standard Value"
)

# Sidebar filters
st.sidebar.header("Filters")

country_filter = st.sidebar.multiselect(
    "Select Country",
    options=df["Geography"].unique(),
    default=df["Geography"].unique()
)

age_filter = st.sidebar.multiselect(
    "Select Age Group",
    options=df["AgeGroup"].dropna().unique(),
    default=df["AgeGroup"].dropna().unique()
)

activity_filter = st.sidebar.multiselect(
    "Select Activity",
    options=df["ActivityGroup"].unique(),
    default=df["ActivityGroup"].unique()
)

# Apply filters
filtered_df = df[
    (df["Geography"].isin(country_filter)) &
    (df["AgeGroup"].isin(age_filter)) &
    (df["ActivityGroup"].isin(activity_filter))
]

# KPI calculations
total = len(filtered_df)

churned = int(filtered_df["Exited"].sum())

retained = total - churned

churn_rate = (
    churned / total * 100
    if total > 0 else 0
)

# KPI cards
st.subheader("Customer Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total)
col2.metric("Churned Customers", churned)
col3.metric("Retained Customers", retained)
col4.metric("Churn Rate", f"{churn_rate:.2f}%")

st.divider()

# Country churn chart
st.subheader("🌍 Churn by Country")

country_data = (
    filtered_df.groupby("Geography")["Exited"]
    .mean() * 100
)

st.bar_chart(country_data)

# Age churn chart
st.subheader("👥 Churn by Age Group")

age_data = (
    filtered_df.groupby("AgeGroup", observed=True)["Exited"]
    .mean() * 100
)

st.bar_chart(age_data)

# Activity chart
st.subheader("⚡ Active vs Inactive Customers")

activity_data = (
    filtered_df.groupby("ActivityGroup")["Exited"]
    .mean() * 100
)

st.bar_chart(activity_data)

# Tenure chart
st.subheader("📅 Churn by Tenure")

tenure_data = (
    filtered_df.groupby("Tenure")["Exited"]
    .mean() * 100
)

st.line_chart(tenure_data)

# High-value analysis
st.subheader("💰 High-Value Customer Analysis")

value_data = (
    filtered_df.groupby("CustomerValue")["Exited"]
    .mean() * 100
)

st.bar_chart(value_data)

# Product analysis
st.subheader("🏦 Churn by Number of Products")

product_data = (
    filtered_df.groupby("NumOfProducts")["Exited"]
    .mean() * 100
)

st.bar_chart(product_data)

# Data table
st.subheader("📋 Customer Data")

st.dataframe(filtered_df, use_container_width=True)

# Download filtered data
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Dataset",
    data=csv,
    file_name="European_Bank_Filtered.csv",
    mime="text/csv"
)

st.success("Dashboard loaded successfully!")
