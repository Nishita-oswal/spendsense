
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="SpendSense",
    page_icon="💰",
    layout="wide"
)

# -----------------------------------
# LOAD DATA
# -----------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("data/SpendSense_Cleaned_Data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["INR"] = pd.to_numeric(df["INR"], errors="coerce")
    return df

df = load_data()
@st.cache_resource
def load_anomaly_model():
    return joblib.load("models/SpendSense_Anomaly_Model.pkl")

anomaly_model = load_anomaly_model()

# -----------------------------------------
# ML ANOMALY DETECTION
# -----------------------------------------

ml_expenses = df[
    df["Income/Expense"] == "Expense"
].copy()

# Apply the same log transformation used during training
X_anomaly = np.log1p(
    ml_expenses[["INR"]].astype(float)
)

# Predict: 1 = Normal, -1 = Anomaly
ml_expenses["Anomaly"] = anomaly_model.predict(X_anomaly)

ml_expenses["ML Result"] = ml_expenses["Anomaly"].map({
    1: "Normal",
    -1: "Unusual Transaction"
})


# -----------------------------------
# SIDEBAR FILTERS
# -----------------------------------

st.sidebar.title("⚙️ Dashboard Filters")

st.sidebar.subheader("Select Date Range")

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()

date_range = st.sidebar.date_input(
    "Choose dates",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

st.sidebar.subheader("Select Categories")

all_categories = sorted(
    df.loc[df["Income/Expense"] == "Expense", "Category"]
    .dropna()
    .unique()
)

selected_categories = st.sidebar.multiselect(
    "Choose expense categories",
    all_categories,
    default=all_categories
)


# -----------------------------------
# FILTER DATA
# -----------------------------------

if len(date_range) == 2:
    start_date, end_date = date_range

    filtered_df = df[
        (df["Date"].dt.date >= start_date) &
        (df["Date"].dt.date <= end_date)
    ].copy()
else:
    filtered_df = df.copy()

expense_df = filtered_df[
    (filtered_df["Income/Expense"] == "Expense") &
    (filtered_df["Category"].isin(selected_categories))
].copy()

income_df = filtered_df[
    filtered_df["Income/Expense"] == "Income"
].copy()

# -----------------------------------
# HEADER
# -----------------------------------

st.title("💰 SpendSense")
st.subheader("Personal Finance Analytics Dashboard")

st.write(
    "Understand your financial habits, "
    "track your expenses and analyse your savings."
)

# -----------------------------------
# KEY FINANCIAL METRICS
# -----------------------------------

total_income = income_df["INR"].sum()
total_expenses = expense_df["INR"].sum()
net_savings = total_income - total_expenses

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Income",
    f"₹{total_income:,.2f}"
)

col2.metric(
    "Total Expenses",
    f"₹{total_expenses:,.2f}"
)

col3.metric(
    "Net Savings",
    f"₹{net_savings:,.2f}"
)

st.divider()

# -----------------------------------
# MONTHLY INCOME VS EXPENSE
# -----------------------------------

st.header("📊 Monthly Financial Overview")

monthly_income = (
    income_df.groupby("Month")["INR"]
    .sum()
    .reset_index(name="Income")
)

monthly_expenses = (
    expense_df.groupby("Month")["INR"]
    .sum()
    .reset_index(name="Expenses")
)

monthly_summary = pd.merge(
    monthly_income,
    monthly_expenses,
    on="Month",
    how="outer"
).fillna(0)

monthly_summary["Savings"] = (
    monthly_summary["Income"] -
    monthly_summary["Expenses"]
)

monthly_summary["Month"] = (
    monthly_summary["Month"].astype(str)
)

fig = px.bar(
    monthly_summary,
    x="Month",
    y=["Income", "Expenses"],
    barmode="group",
    title="Monthly Income vs Expenses",
    labels={
        "value": "Amount (₹)",
        "variable": "Financial Category"
    }
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------------
# SAVINGS TREND
# -----------------------------------

st.subheader("💵 Monthly Savings Trend")

fig2 = px.line(
    monthly_summary,
    x="Month",
    y="Savings",
    markers=True,
    title="Monthly Savings",
    labels={"Savings": "Savings (₹)"}
)

fig2.add_hline(y=0, line_dash="dash")

st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------
# CATEGORY ANALYSIS
# -----------------------------------

st.header("🛍️ Expense Category Analysis")

if not expense_df.empty:

    category_summary = (
        expense_df.groupby("Category")["INR"]
        .sum()
        .reset_index()
        .sort_values("INR", ascending=False)
    )

    col4, col5 = st.columns(2)

    with col4:
        fig3 = px.pie(
            category_summary,
            names="Category",
            values="INR",
            title="Expense Distribution"
        )

        st.plotly_chart(fig3, use_container_width=True)

    with col5:
        fig4 = px.bar(
            category_summary,
            x="Category",
            y="INR",
            title="Category-wise Spending",
            labels={"INR": "Amount (₹)"}
        )

        st.plotly_chart(fig4, use_container_width=True)

else:
    st.info("No expenses found for the selected filters.")

# -----------------------------------
# TRANSACTION EXPLORER
# -----------------------------------

st.header("📋 Transaction Explorer")

transaction_type = st.selectbox(
    "Choose transaction type",
    ["All", "Income", "Expense"]
)

if transaction_type == "Income":
    transaction_df = income_df

elif transaction_type == "Expense":
    transaction_df = expense_df

else:
    transaction_df = filtered_df

st.write(
    f"Total transactions: {len(transaction_df)}"
)

display_columns = [
    "Date",
    "Category",
    "Note",
    "Income/Expense",
    "INR"
]

st.dataframe(
    transaction_df[display_columns].sort_values(
        "Date", ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

st.success("SpendSense dashboard updated successfully!")


# ==========================================
# 🤖 ML INSIGHTS
# ==========================================

st.divider()
st.header("🤖 ML Insights")
st.write("Explore predictions and patterns identified by your machine learning models.")

# ------------------------------------------
# 1. UNUSUAL EXPENSE DETECTION
# ------------------------------------------

st.subheader("1. Unusual Expense Detection")

ml_expenses = df[df["Income/Expense"] == "Expense"].copy()

# The anomaly model was trained using log-transformed INR
X_anomaly = np.log1p(ml_expenses[["INR"]].clip(lower=0))

ml_expenses["Anomaly"] = anomaly_model.predict(X_anomaly)
anomalies = ml_expenses[ml_expenses["Anomaly"] == -1]

col1, col2 = st.columns(2)

with col1:
    st.metric("Unusual Transactions Detected", len(anomalies))

with col2:
    st.metric(
        "Total Expense Transactions",
        len(ml_expenses)
    )

if len(anomalies) > 0:
    st.warning("The model has identified these transactions as unusual.")

    st.dataframe(
        anomalies[["Date", "Note", "Category", "INR"]]
        .sort_values("INR", ascending=False),
        use_container_width=True
    )
else:
    st.success("No unusual transactions detected.")

st.caption(
    "Note: These are model-flagged unusual amounts, not confirmed fraud or errors."
)


# ------------------------------------------
# 3. NEXT MONTH EXPENSE ESTIMATE
# ------------------------------------------

st.divider()
st.subheader("3. Next Month's Expense Estimate")

monthly_expenses = (
    df[df["Income/Expense"] == "Expense"]
    .groupby(["Year", "Month_Number"])["INR"]
    .sum()
    .reset_index()
    .sort_values(["Year", "Month_Number"])
)

# Exclude the latest month because it may be incomplete
if len(monthly_expenses) >= 4:
    complete_months = monthly_expenses.iloc[:-1]
    estimated_expense = complete_months["INR"].tail(3).mean()

    st.metric(
        "Estimated Expense for Next Month",
        f"₹{estimated_expense:,.2f}"
    )

    st.caption(
        "This is a 3-month moving-average baseline, not an ML-trained forecast."
    )
else:
    st.info("More complete monthly data is needed for this estimate.")

