# FESTIVAL-SEASON SALES FORECASTING DASHBOARD

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load saved model and information
model = joblib.load(
    os.path.join(MODEL_DIR, "best_sales_forecasting_model.pkl")
)

model_info = joblib.load(
    os.path.join(MODEL_DIR, "model_information.pkl")
)

dashboard_data = joblib.load(
    os.path.join(MODEL_DIR, "dashboard_data.pkl")
)
# Remove duplicate column names
dashboard_data = dashboard_data.loc[
    :, ~dashboard_data.columns.duplicated()
].copy()

# Ensure date is in datetime format
dashboard_data["date"] = pd.to_datetime(
    dashboard_data["date"]
)

print("Dashboard data loaded successfully!")

feature_columns = model_info["feature_columns"]

# Dashboard title
st.set_page_config(
    page_title="Festival Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Festival-Season Sales Forecasting")
st.write(
    "An interactive machine learning application "
    "for analyzing and predicting retail sales."
)

st.divider()

# Display model information
st.subheader("Machine Learning Model")
st.success(f"Selected Model: {model_info['model_name']}")

# User selection
st.subheader("Select Sales Details")

date_options = sorted(
    dashboard_data["date"].dt.strftime("%Y-%m-%d").unique()
)

selected_date = st.selectbox(
    "Select Date",
    date_options
)

date_data = dashboard_data[
    dashboard_data["date"].dt.strftime("%Y-%m-%d")
    == selected_date
]

store_options = sorted(
    date_data["store_nbr"].unique().tolist()
)

selected_store = st.selectbox(
    "Select Store Number",
    store_options
)

store_data = date_data[
    date_data["store_nbr"] == selected_store
]

family_options = sorted(
    store_data["family"].unique().tolist()
)

selected_family = st.selectbox(
    "Select Product Category",
    family_options
)

# Generate prediction
if st.button("Predict Sales"):

    selected_row = store_data[
        store_data["family"] == selected_family
    ]

    if not selected_row.empty:

        input_data = selected_row[feature_columns]

        prediction = model.predict(input_data)[0]

        prediction = max(0, prediction)

        actual_sales = selected_row["sales"].iloc[0]

        st.divider()
        st.subheader("Sales Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Sales",
                f"{prediction:,.2f}"
            )

        with col2:
            st.metric(
                "Actual Sales (for comparison)",
                f"{actual_sales:,.2f}"
            )

        # Display comparison chart
        chart_data = pd.DataFrame({
            "Sales Type": ["Actual Sales", "Predicted Sales"],
            "Sales": [actual_sales, prediction]
        })

        st.subheader("Actual vs Predicted Sales")

        st.bar_chart(
            chart_data.set_index("Sales Type")
        )

        st.info(
            "This demonstration uses held-out test-period records "
            "from the dataset. Actual sales are shown for comparison."
        )

    else:
        st.warning("No matching sales record found.")

st.divider()

st.caption(
    "Festival-Season Sales Forecasting Using Machine Learning"
)