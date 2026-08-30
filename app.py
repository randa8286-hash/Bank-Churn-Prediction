import streamlit as st
import pandas as pd
import joblib


# =========================
# Load Model
# =========================

model = joblib.load("xgb_churn_model.pkl")


# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="Bank Churn Prediction",
    page_icon="🏦",
    layout="centered"
)


# =========================
# Title
# =========================

st.title("🏦 Bank Customer Churn Prediction")

st.write(
    "Enter the customer's information to predict the churn risk."
)

st.divider()


# =========================
# Customer Information
# =========================

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=650
)


geography = st.selectbox(
    "Geography",
    ["France", "Germany", "Spain"]
)


gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)


age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=35
)


tenure = st.number_input(
    "Tenure",
    min_value=0,
    max_value=10,
    value=5
)


balance = st.number_input(
    "Balance",
    min_value=0.0,
    value=50000.0
)


num_products = st.number_input(
    "Number of Products",
    min_value=1,
    max_value=4,
    value=1
)


has_credit_card = st.selectbox(
    "Has Credit Card?",
    ["Yes", "No"]
)


is_active = st.selectbox(
    "Is Active Member?",
    ["Yes", "No"]
)


estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=100000.0
)


# =========================
# Prediction
# =========================

if st.button("🔮 Predict Churn"):

    # Convert Yes / No to 1 / 0

    has_credit_card_value = (
        1 if has_credit_card == "Yes" else 0
    )

    is_active_value = (
        1 if is_active == "Yes" else 0
    )


    # =========================
    # Create Input Data
    # =========================

    input_data = pd.DataFrame({

        "CreditScore": [credit_score],

        "Age": [age],

        "Tenure": [tenure],

        "Balance": [balance],

        "NumOfProducts": [num_products],

        "HasCrCard": [has_credit_card_value],

        "IsActiveMember": [is_active_value],

        "EstimatedSalary": [estimated_salary],

        "Geography_Germany": [
            1 if geography == "Germany" else 0
        ],

        "Geography_Spain": [
            1 if geography == "Spain" else 0
        ],

        "Gender_Male": [
            1 if gender == "Male" else 0
        ]
    })


    # =========================
    # Make Sure Feature Order
    # Matches Training Data
    # =========================

    expected_columns = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "Geography_Germany",
        "Geography_Spain",
        "Gender_Male"
    ]

    input_data = input_data[
        expected_columns
    ]


    # =========================
    # Prediction
    # =========================

    prediction = model.predict(
        input_data
    )[0]


    probability = model.predict_proba(
        input_data
    )[0][1]


    # =========================
    # Display Result
    # =========================

    st.divider()


    if prediction == 1:

        st.error(
            "⚠️ High Churn Risk"
        )

        st.write(
            "The customer is predicted to leave the bank."
        )

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )


    else:

        st.success(
            "✅ Low Churn Risk"
        )

        st.write(
            "The customer is predicted to stay with the bank."
        )

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )