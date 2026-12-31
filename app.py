import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="AI Academic Risk Predictor", page_icon="🎓")
st.title("🎓 AI Academic Risk Predictor")
st.write("Adjust the student details below to predict whether they are academically **At Risk** (GPA < 2.0).")

# Load the trained model
model = joblib.load('real_academic_risk_model.pkl')

# Input controls
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 15, 18, 16)
    gender = st.selectbox("Gender", [0, 1], format_func=lambda x: "Male" if x == 0 else "Female")
    ethnicity = st.selectbox("Ethnicity Group", [0, 1, 2, 3])
    parent_edu = st.slider("Parental Education Level (0-4)", 0, 4, 2)
    study_time = st.slider("Study Time Weekly (Hours)", 0.0, 20.0, 10.0, 0.5)
    absences = st.slider("Absences", 0, 30, 10)

with col2:
    tutoring = st.selectbox("Tutoring", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    parent_support = st.slider("Parental Support (0-4)", 0, 4, 2)
    extra = st.selectbox("Extracurricular Activities", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    sports = st.selectbox("Sports", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    music = st.selectbox("Music", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    volunteer = st.selectbox("Volunteering", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

if st.button("Predict Academic Risk", type="primary"):
    student = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Ethnicity': ethnicity,
        'ParentalEducation': parent_edu,
        'StudyTimeWeekly': study_time,
        'Absences': absences,
        'Tutoring': tutoring,
        'ParentalSupport': parent_support,
        'Extracurricular': extra,
        'Sports': sports,
        'Music': music,
        'Volunteering': volunteer
    }])
    pred = model.predict(student)[0]
    prob = model.predict_proba(student)[0][1] * 100

    if pred == 1:
        st.error(f"⚠️ **AT RISK (GPA < 2.0)** — Risk Probability: **{prob:.1f}%**")
    else:
        st.success(f"✅ **SAFE (GPA >= 2.0)** — Risk Probability: **{prob:.1f}%**")