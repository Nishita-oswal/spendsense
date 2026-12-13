import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np
from pathlib import Path

st.set_page_config(page_title="SpendSense", page_icon="💰", layout="wide")

# Header and CSV uploader
st.title("💰 SpendSense")
st.subheader("Personal Finance Analytics Dashboard")
st.write("Understand your financial habits, track your expenses and analyse your savings.")
st.markdown("### 📂 Upload your transaction data")
uploaded_file = st.file_uploader(
    "Choose a CSV file to generate analytics",
    type=["csv"],
    help="Required columns: Date, Category, Note, INR, Income/Expense."
)

REQUIRED_COLUMNS = ["Date", "Category", "Note", "INR", "Income/Expense"]

@st.cache_data
def load_default_data():
    path = Path("data/SpendSense_Cleaned_Data.csv")
    return pd.read_csv(path) if path.exists() else None

def prepare_data(raw_df):
    missing = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing) +
            ". Required columns: Date, Category, Note, INR, Income/Expense."
        )
    data = raw_df.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["INR"] = pd.to_numeric(data["INR"], errors="coerce")
    data["Category"] = data["Category"].fillna("Uncategorised").astype(str).str.strip()
    data["Note"] = data["Note"].fillna("").astype(str)
    data["Income/Expense"] = (
        data["Income/Expense"].astype(str).str.strip().str.lower()
        .map({"income": "Income", "expense": "Expense"})
    )
    data = data.dropna(subset=["Date", "INR", "Income/Expense"]).copy()
    if data.empty:
        raise ValueError("No usable transactions found. Check Date, INR and Income/Expense.")
    if (data["INR"] < 0).any():
        raise ValueError(
            "INR contains negative values. Enter amounts as positive values and "
            "identify each transaction using Income/Expense."
        )
    data["Month"] = data["Date"].dt.to_period("M").astype(str)
    data["Year"] = data["Date"].dt.year
    data["Month_Number"] = data["Date"].dt.month
    return data.sort_values("Date").reset_index(drop=True)

try:
    if uploaded_file is not None:
        df = prepare_data(pd.read_csv(uploaded_file))
        st.success(f"Loaded {len(df):,} transactions from {uploaded_file.name}.")
    else:
        raw = load_default_data()
        if raw is None:
            st.info("Upload a CSV file to get started.")
            st.stop()
        df = prepare_data(raw)
        st.info("Showing the sample dataset. Upload your own CSV above to analyse it.")
except (pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Could not read this CSV file: {error}")
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()

st.caption(
    f"Data period: {df['Date'].min().date()} to {df['Date'].max().date()} "
    f"· {len(df):,} valid transactions"
)
st.divider()

@st.cache_resource
def load_anomaly_model():
    model_path = Path("models/SpendSense_Anomaly_Model.pkl")
    return joblib.load(model_path) if model_path.exists() else None

try:
    anomaly_model = load_anomaly_model()
except Exception as error:
    anomaly_model = None
    st.warning(f"Anomaly model unavailable. Financial analytics will still work. Details: {error}")

# Apply the saved Isolation Forest model to this selected dataset.
ml_expenses = df[df["Income/Expense"] == "Expense"].copy()
if anomaly_model is not None and not ml_expenses.empty:
    X_anomaly = np.log1p(ml_expenses[["INR"]].astype(float))
    ml_expenses["Anomaly"] = anomaly_model.predict(X_anomaly)
else:
    ml_expenses["Anomaly"] = pd.Series(index=ml_expenses.index, dtype="int64")

# Sidebar filters
st.sidebar.title("⚙️ Dashboard Filters")
st.sidebar.subheader("Select Date Range")
min_date, max_date = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Choose dates", value=(min_date, max_date),
    min_value=min_date, max_value=max_date
)

st.sidebar.subheader("Select Categories")
all_categories = sorted(
    df.loc[df["Income/Expense"] == "Expense", "Category"].dropna().unique()
)
selected_categories = st.sidebar.multiselect(
    "Choose expense categories", all_categories, default=all_categories
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered_df = df[
        (df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)
    ].copy()
else:
    filtered_df = df.copy()

expense_df = filtered_df[
    (filtered_df["Income/Expense"] == "Expense") &
    (filtered_df["Category"].isin(selected_categories))
].copy()
income_df = filtered_df[filtered_df["Income/Expense"] == "Income"].copy()

# Financial metrics
st.header("💳 Financial Overview")
total_income = income_df["INR"].sum()
total_expenses = expense_df["INR"].sum()
net_savings = total_income - total_expenses
c1, c2, c3 = st.columns(3)
c1.metric("Total Income", f"₹{total_income:,.2f}")
c2.metric("Total Expenses", f"₹{total_expenses:,.2f}")
c3.metric("Net Savings", f"₹{net_savings:,.2f}")
st.divider()

# Monthly overview
st.header("📊 Monthly Financial Overview")
monthly_income = income_df.groupby("Month")["INR"].sum().reset_index(name="Income")
monthly_expenses = expense_df.groupby("Month")["INR"].sum().reset_index(name="Expenses")
monthly_summary = pd.merge(
    monthly_income, monthly_expenses, on="Month", how="outer"
).fillna(0)
monthly_summary["Savings"] = monthly_summary["Income"] - monthly_summary["Expenses"]
monthly_summary = monthly_summary.sort_values("Month")

if not monthly_summary.empty:
    fig = px.bar(
        monthly_summary, x="Month", y=["Income", "Expenses"], barmode="group",
        title="Monthly Income vs Expenses",
        labels={"value": "Amount (₹)", "variable": "Financial Category"}
    )
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("💵 Monthly Savings Trend")
    fig2 = px.line(
        monthly_summary, x="Month", y="Savings", markers=True,
        title="Monthly Savings", labels={"Savings": "Savings (₹)"}
    )
    fig2.add_hline(y=0, line_dash="dash")
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No transactions found for the selected filters.")

# Category analysis
st.header("🛍️ Expense Category Analysis")
if not expense_df.empty:
    category_summary = (
        expense_df.groupby("Category")["INR"].sum().reset_index()
        .sort_values("INR", ascending=False)
    )
    c4, c5 = st.columns(2)
    with c4:
        fig3 = px.pie(
            category_summary, names="Category", values="INR",
            title="Expense Distribution"
        )
        st.plotly_chart(fig3, use_container_width=True)
    with c5:
        fig4 = px.bar(
            category_summary, x="Category", y="INR",
            title="Category-wise Spending", labels={"INR": "Amount (₹)"}
        )
        st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("No expenses found for the selected filters.")

# Transaction explorer
st.header("📋 Transaction Explorer")
transaction_type = st.selectbox("Choose transaction type", ["All", "Income", "Expense"])
if transaction_type == "Income":
    transaction_df = income_df
elif transaction_type == "Expense":
    transaction_df = expense_df
else:
    transaction_df = filtered_df
st.write(f"Total transactions: {len(transaction_df):,}")
display_columns = ["Date", "Category", "Note", "Income/Expense", "INR"]
st.dataframe(
    transaction_df[display_columns].sort_values("Date", ascending=False),
    use_container_width=True, hide_index=True
)
st.success("SpendSense dashboard updated successfully!")

# ML insights
st.divider()
st.header("🤖 ML Insights")
st.write("Explore unusual transactions identified by the trained model and a baseline expense estimate.")
st.subheader("1. Unusual Expense Detection")

if anomaly_model is None:
    st.info("Anomaly detection is unavailable because the saved model could not be loaded.")
else:
    anomaly_view = ml_expenses.copy()
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        anomaly_view = anomaly_view[
            (anomaly_view["Date"].dt.date >= date_range[0]) &
            (anomaly_view["Date"].dt.date <= date_range[1])
        ]
    anomaly_view = anomaly_view[anomaly_view["Category"].isin(selected_categories)]
    anomalies = anomaly_view[anomaly_view["Anomaly"] == -1]
    normal_count = int((anomaly_view["Anomaly"] == 1).sum())
    m1, m2 = st.columns(2)
    m1.metric("Unusual Transactions Detected", len(anomalies))
    m2.metric("Normal Transactions", normal_count)
    if not anomalies.empty:
        st.warning(
            "These transactions were flagged by Isolation Forest for review. "
            "A flagged amount is not necessarily incorrect or fraudulent."
        )
        st.dataframe(
            anomalies[["Date", "Note", "Category", "INR"]]
            .sort_values("INR", ascending=False),
            use_container_width=True, hide_index=True
        )
    else:
        st.success("No unusual transactions detected in the selected data.")

st.caption(
    "The saved Isolation Forest model is applied to the uploaded data; "
    "it does not automatically retrain on each upload."
)

# Monthly estimate baseline
st.subheader("2. Next Month's Expense Estimate")
monthly_for_estimate = (
    expense_df.groupby("Month")["INR"].sum().reset_index().sort_values("Month")
)
if len(monthly_for_estimate) >= 4:
    complete_months = monthly_for_estimate.iloc[:-1]
    estimate = complete_months["INR"].tail(3).mean()
    st.metric("Estimated Expense for Next Month", f"₹{estimate:,.2f}")
    st.caption(
        "Three-month moving-average baseline using the three months before "
        "the latest available month. This is not an ML-trained forecast."
    )
elif len(monthly_for_estimate) > 0:
    st.info(
        "At least four distinct months are needed for this estimate because "
        "the latest month is excluded as potentially incomplete."
    )
else:
    st.info("No expense data is available for the selected filters.")
