import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "customer_churn_model.joblib"
THRESHOLD_PATH = MODELS_DIR / "best_threshold.joblib"
DATA_PATH = BASE_DIR / "customer_churn_feature_engineered.csv"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction Dashboard")
st.write(
    "Predict whether a customer is likely to churn using the trained Random Forest model."
)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    threshold = joblib.load(THRESHOLD_PATH)
    return model, threshold

model, threshold = load_model()

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

numeric_defaults = (
    df.select_dtypes(include=np.number)
    .drop(columns=["churn"])
    .median()
)

categorical_defaults = (
    df.select_dtypes(include="object")
    .mode()
    .iloc[0]
)

st.sidebar.header("About")
st.sidebar.info(
"""
**Model:** Random Forest
**Target:** Customer Churn
**Threshold:** Optimized using Precision-Recall Curve
"""
)

st.header("Customer Information")
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender",sorted(df["gender"].unique()))
    age = st.number_input("Age",18,100,int(numeric_defaults["age"]))
    country = st.selectbox("Country",sorted(df["country"].unique()))
    customer_segment = st.selectbox("Customer Segment",sorted(df["customer_segment"].unique()))
    tenure_months = st.number_input("Tenure (Months)",0,120,int(numeric_defaults["tenure_months"]))
    signup_channel = st.selectbox("Signup Channel",sorted(df["signup_channel"].unique()))
    contract_type = st.selectbox("Contract Type",sorted(df["contract_type"].unique()))
    payment_method = st.selectbox("Payment Method",sorted(df["payment_method"].unique()))

with col2:
    monthly_logins = st.number_input("Monthly Logins",0,300,int(numeric_defaults["monthly_logins"]))
    weekly_active_days = st.slider("Weekly Active Days",0,7,int(numeric_defaults["weekly_active_days"]))
    features_used = st.number_input("Features Used",0,100,int(numeric_defaults["features_used"]))
    usage_growth_rate = st.number_input("Usage Growth Rate",value=float(numeric_defaults["usage_growth_rate"]))
    last_login_days_ago = st.number_input("Last Login (Days Ago)",0,365,int(numeric_defaults["last_login_days_ago"])) 
    monthly_fee = st.number_input("Monthly Fee",value=float(numeric_defaults["monthly_fee"]))
    total_revenue = st.number_input("Total Revenue",value=float(numeric_defaults["total_revenue"]))   


st.subheader("Customer Support")
col3, col4 = st.columns(2)

with col3:
    payment_failures = st.number_input("Payment Failures",0,20,int(numeric_defaults["payment_failures"]))
    discount_applied = st.selectbox("Discount Applied",sorted(df["discount_applied"].unique()))
    price_increase_last_3m = st.selectbox("Price Increase (Last 3 Months)",sorted(df["price_increase_last_3m"].unique()))
    support_tickets = st.number_input("Support Tickets",0,50,int(numeric_defaults["support_tickets"]))
    avg_resolution_time = st.number_input("Average Resolution Time",value=float(numeric_defaults["avg_resolution_time"]))
    complaint_type = st.selectbox("Complaint Type",sorted(df["complaint_type"].unique()))

with col4:
    csat_score = st.slider("CSAT Score",1,5,int(numeric_defaults["csat_score"]))

    escalations = st.number_input("Escalations",0,20,int(numeric_defaults["escalations"]))

    email_open_rate = st.slider("Email Open Rate",0.0,1.0,float(numeric_defaults["email_open_rate"]))

    marketing_click_rate = st.slider(
        "Marketing Click Rate",
        0.0,
        1.0,
        float(numeric_defaults["marketing_click_rate"])
    )

    nps_score = st.slider(
        "NPS Score",
        0,
        100,
        int(numeric_defaults["nps_score"])
    )

    survey_response = st.selectbox(
        "Survey Response",
        sorted(df["survey_response"].unique())
    )

    referral_count = st.number_input(
        "Referral Count",
        0,
        20,
        int(numeric_defaults["referral_count"])
    )

st.markdown("---")

if st.button(" Predict Churn", use_container_width=True):

    support_tickets_per_month = support_tickets / (tenure_months + 1)

    revenue_per_month = total_revenue / (tenure_months + 1)

    is_low_engagement = int(
        (monthly_logins < df["monthly_logins"].median()) &
        (weekly_active_days < df["weekly_active_days"].median())
    )

    billing_friction = (
        payment_failures *
        price_increase_last_3m
    )

    slow_support_experience = (
        support_tickets *
        avg_resolution_time
    )

    sentiment_gap = abs(
        (nps_score / 20) -
        csat_score
    )

    activity_score = (
        monthly_logins +
        weekly_active_days * 4 +
        features_used
    )

    input_data = pd.DataFrame([{

        "gender": gender,
        "age": age,
        "country": country,
        "customer_segment": customer_segment,
        "tenure_months": tenure_months,
        "signup_channel": signup_channel,
        "contract_type": contract_type,
        "monthly_logins": monthly_logins,
        "weekly_active_days": weekly_active_days,
        "avg_session_time": numeric_defaults["avg_session_time"],
        "features_used": features_used,
        "usage_growth_rate": usage_growth_rate,
        "last_login_days_ago": last_login_days_ago,
        "monthly_fee": monthly_fee,
        "total_revenue": total_revenue,
        "payment_method": payment_method,
        "payment_failures": payment_failures,
        "discount_applied": discount_applied,
        "price_increase_last_3m": price_increase_last_3m,
        "support_tickets": support_tickets,
        "avg_resolution_time": avg_resolution_time,
        "complaint_type": complaint_type,
        "csat_score": csat_score,
        "escalations": escalations,
        "email_open_rate": email_open_rate,
        "marketing_click_rate": marketing_click_rate,
        "nps_score": nps_score,
        "survey_response": survey_response,
        "referral_count": referral_count,

        "support_tickets_per_month": support_tickets_per_month,
        "revenue_per_month": revenue_per_month,
        "is_low_engagement": is_low_engagement,
        "billing_friction": billing_friction,
        "slow_support_experience": slow_support_experience,
        "sentiment_gap": sentiment_gap,
        "activity_score": activity_score

    }])

    probability = model.predict_proba(input_data)[0][1]

    prediction = int(probability >= threshold)


    st.markdown("---")

    st.subheader("Prediction Result")

    st.progress(float(probability))

    st.metric(
        "Churn Probability",
        f"{probability:.1%}"
    )

    if prediction == 1:

        st.error("🔴 HIGH CHURN RISK")

        st.markdown("""
### Recommended Actions

- 📞 Contact customer immediately

- 🎁 Offer retention discount

- ⚡ Prioritize support request

- 📈 Monitor engagement weekly
""")

    elif probability >= 0.40:

        st.warning("🟡 MEDIUM CHURN RISK")

        st.markdown("""
### Recommended Actions

- 📧 Send personalized offers

- 😊 Improve customer engagement

- 📊 Monitor activity
""")

    else:

        st.success("🟢 LOW CHURN RISK")

        st.markdown("""
### Recommended Actions

- ✅ Continue regular engagement

- 💌 Send loyalty rewards

- 📈 Maintain service quality
""")  

st.markdown("---")

st.caption(
    "Developed by Anshika Jain | Customer Churn Prediction using Machine Learning"
)          
        