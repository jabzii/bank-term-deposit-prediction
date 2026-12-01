import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bank Term Deposit Prediction",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

st.title("🏦 Bank Term Deposit Subscription Prediction")
st.write(
    "Enter customer and campaign details to estimate the likelihood "
    "of subscribing to a term deposit."
)

try:
    model = load_model()
except FileNotFoundError:
    st.error("model.pkl was not found. Run the Jupyter Notebook first to train and save the model.")
    st.stop()

job_options = [
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
    "retired", "self-employed", "services", "student", "technician",
    "unemployed", "unknown"
]
marital_options = ["divorced", "married", "single"]
education_options = ["primary", "secondary", "tertiary", "unknown"]
yes_no = ["no", "yes"]
contact_options = ["cellular", "telephone", "unknown"]
month_options = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
poutcome_options = ["failure", "other", "success", "unknown"]

with st.form("customer_form"):
    st.subheader("Customer information")
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        job = st.selectbox("Job", job_options)
        marital = st.selectbox("Marital status", marital_options)
        education = st.selectbox("Education", education_options)
        default = st.selectbox("Credit in default?", yes_no)

    with c2:
        balance = st.number_input("Account balance", value=1500, step=100)
        housing = st.selectbox("Housing loan?", yes_no)
        loan = st.selectbox("Personal loan?", yes_no)
        contact = st.selectbox("Contact type", contact_options)
        day = st.number_input("Last contact day", min_value=1, max_value=31, value=15)

    with c3:
        month = st.selectbox("Last contact month", month_options, index=4)
        campaign = st.number_input("Contacts during this campaign", min_value=1, value=1)
        pdays = st.number_input("Days since previous contact (-1 if never contacted)", min_value=-1, value=-1)
        previous = st.number_input("Previous contacts", min_value=0, value=0)
        poutcome = st.selectbox("Previous campaign outcome", poutcome_options)

    submitted = st.form_submit_button("Predict subscription", type="primary")

if submitted:
    customer = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    prediction = int(model.predict(customer)[0])
    probability = float(model.predict_proba(customer)[0, 1])

    st.divider()
    st.subheader("Prediction result")

    result_col, probability_col = st.columns(2)
    with result_col:
        if prediction == 1:
            st.success("Prediction: Likely to subscribe (YES)")
        else:
            st.warning("Prediction: Unlikely to subscribe (NO)")

    with probability_col:
        st.metric("Estimated subscription probability", f"{probability:.1%}")
        st.progress(min(max(probability, 0.0), 1.0))

    st.caption(
        "This is a model estimate, not a guarantee. Predictions depend on the "
        "training data and should be validated before real-world use."
    )
