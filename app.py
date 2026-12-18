
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)

st.title("🚢 Titanic Survival Predictor")
st.subheader("Machine Learning Web Application")

st.write("Enter passenger details to predict the estimated chance of survival.")

st.divider()
st.header("Passenger Information")

pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
sex = st.radio("Gender", ["Female", "Male"], horizontal=True)
age = st.slider("Passenger Age", 1, 80, 30)
fare = st.slider("Ticket Fare (£)", 0, 500, 30)

if st.button("Predict Survival", use_container_width=True):
    try:
        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Results")
        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.success("The model predicts that the passenger would have survived.")
        else:
            st.error("The model predicts that the passenger would not have survived.")

        st.subheader("Passenger Details")
        st.dataframe(input_data, use_container_width=True)

    except FileNotFoundError:
        st.error("model.joblib is missing from the project folder.")
    except Exception as e:
        st.error("Prediction failed. Please check your model.")
        st.caption(str(e))

st.divider()
st.subheader("About This Project")

st.write("""
This application uses a Decision Tree Classifier trained on the Titanic dataset.

Features:
- Passenger class
- Gender
- Age
- Ticket fare
""")

st.info("This is an educational machine learning project based on historical Titanic passenger data.")

st.caption("Project 05 | Data Science & AI | InternCircle")
