# 💰 SpendSense – Personal Finance Analytics Dashboard

**Understand your spending. Track your savings. Make informed financial decisions.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://spendsense-kzapb6wruhkyd2oqrkltxo.streamlit.app)

## 🚀 Project Overview

SpendSense is a personal finance analytics dashboard built using Python and Streamlit. It helps users understand their financial habits by analysing income, expenses, savings and spending patterns.

Users can upload their own transaction data in CSV format and instantly generate interactive financial visualisations and insights.

The dashboard also incorporates an Isolation Forest machine learning model to identify unusual expense transactions and provides a baseline estimate of future expenses.

**Live Application:** https://spendsense-kzapb6wruhkyd2oqrkltxo.streamlit.app

## 🎯 Problem Statement

Managing personal finances requires understanding where money comes from, where it goes and how spending habits change over time.

Without proper analysis, it can be difficult to:
- Track income and expenses effectively.
- Identify major spending categories.
- Understand monthly savings patterns.
- Recognise unusual transactions.
- Estimate upcoming expenses.

SpendSense addresses these challenges through an interactive, data-driven financial analytics platform.

## ✨ Key Features

### 1. CSV Data Upload
- Upload personal transaction records in CSV format.
- Automatically validate required columns.
- Process and analyse uploaded transactions.
- Generate analytics from the selected dataset.

Required CSV columns:
`Date`, `Category`, `Note`, `INR`, `Income/Expense`

### 2. Financial Overview
Displays:
- Total Income
- Total Expenses
- Net Savings

All financial calculations are performed using the INR column.

### 3. Monthly Financial Analysis
- Monthly income vs. expenses comparison.
- Monthly savings trend.
- Interactive charts for understanding financial patterns.

### 4. Expense Category Analysis
- Expense distribution through pie charts.
- Category-wise spending comparison.
- Identification of major spending categories.

### 5. Transaction Explorer
- View individual transactions.
- Filter transactions by Income, Expense or All.
- Explore transaction dates, categories, notes and amounts.

### 6. Machine Learning – Anomaly Detection

SpendSense uses the **Isolation Forest algorithm** to identify unusual expense transactions.

- Analyses expense amounts using the INR column.
- Applies a logarithmic transformation using `log1p`.
- Identifies transactions that differ from typical spending patterns.
- Displays flagged transactions for further review.

The trained model is loaded from the saved model file and applied to the selected dataset.

*Note: An unusual transaction is not necessarily fraudulent or incorrect. The model does not automatically retrain when a new CSV is uploaded.*

### 7. Monthly Expense Estimation

SpendSense calculates a baseline estimate for the next month's expenses using a three-month moving average.

The estimate is calculated using the three complete months preceding the latest available month.

This is a statistical baseline, not an ML-trained forecasting model.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard development |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Plotly | Interactive data visualisations |
| Scikit-learn | Machine learning model |
| Isolation Forest | Anomaly detection |
| Joblib | Loading the saved ML model |

## ⚙️ Project Workflow

1. User uploads a transaction CSV file.
2. The application validates the required columns.
3. Data preprocessing handles dates, numerical values and missing information.
4. Financial metrics and interactive visualisations are generated.
5. The saved Isolation Forest model analyses expense transactions.
6. Unusual transactions are displayed for review.
7. A moving-average baseline estimates upcoming monthly expenses.

## 📁 Project Structure

```text
SpendSense/
│
├── app.py
│
├── data/
│   └── SpendSense_Cleaned_Data.csv
│
├── models/
│   └── SpendSense_Anomaly_Model.pkl
│
├── requirements.txt
│
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Nishita-oswal/spendsense.git
```

### 2. Navigate to the project directory

```bash
cd spendsense
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

For macOS/Linux:

```bash
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 📊 Machine Learning Methodology

**Algorithm: Isolation Forest**

Isolation Forest is an unsupervised machine learning algorithm used for anomaly detection.

It identifies unusual observations by isolating data points that behave differently from the majority of the dataset.

In SpendSense:
- Only expense transactions are analysed.
- INR values are transformed using `log1p`.
- The trained Isolation Forest model predicts whether transactions are normal or anomalous.
- Flagged transactions are presented in the ML Insights section.

## 🔮 Future Enhancements

- Improved expense forecasting using time-series machine learning models.
- More advanced financial trend analysis.
- Personalised spending insights.
- Enhanced anomaly detection using additional transaction features.
- Exportable financial reports.

## 👩‍💻 Author

**Nishita Oswal**

Electronics and Telecommunication Engineering

## 🌐 Live Demo

Explore SpendSense:

https://spendsense-kzapb6wruhkyd2oqrkltxo.streamlit.app

---


*SpendSense – Making personal finance analysis simpler, smarter and more accessible.*
