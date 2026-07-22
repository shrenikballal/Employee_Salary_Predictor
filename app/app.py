import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
from src.utils import load_model



# Set Page Configuration
st.set_page_config(
    page_title="Employee Salary Predictor",
    page_icon="💼",
    layout="centered"
)

@st.cache_resource
def get_pipeline_artifacts():
    model_dir = ROOT_DIR / "models"
    preprocessor = load_model(model_dir / "preprocessor.joblib")
    model = load_model(model_dir / "best_model.joblib")
    return preprocessor, model
    

# Header & Introduction
st.title("💼 Employee Salary Predictor")
st.markdown(
    "Estimate an employee's expected compensation package based on their profile, "
    "experience level, and background."
)
st.divider()

# Input Form
st.subheader("📋 Enter Employee Details")

col1, col2 = st.columns(2)

with col1:
    years_exp = st.number_input(
        "Years of Experience",
        min_value=0.0,
        max_value=50.0,
        value=3.0,
        step=0.5,
        help="Total years of professional experience."
    )
    
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=75,
        value=28,
        step=1
    )
    
    gender = st.selectbox(
        "Gender",
        options=["Male", "Female", "Other"]
    )

with col2:
    education = st.selectbox(
        "Education Level",
        options=["High School", "Bachelor's", "Master's", "PhD"]
    )
    
    job_title = st.selectbox(
        "Job Title",
        options=[
            "Software Engineer",
            "Data Scientist",
            "Data Analyst",
            "Product Manager",
            "Sales Manager",
            "HR Manager",
            "Marketing Manager",
            "Other"
        ]
    )

st.divider()

# Prediction Action
if st.button("🚀 Estimate Salary", use_container_width=True, type="primary"):
    # Construct input DataFrame matching exact feature names
    input_data = pd.DataFrame([{
        "Years of Experience": years_exp,
        "Age": age,
        "Education Level": education,
        "Gender": gender,
        "Job Title": job_title
    }])
    preprocessor, model = get_pipeline_artifacts()
    try:
        # Run prediction through the full ColumnTransformer + Model pipeline
        
        transformed = preprocessor.transform(input_data)
        predicted_salary = model.predict(transformed)[0]
        
        # Display Result
        st.success("### Estimated Annual Salary")
        st.metric(
            label="Predicted Compensation", 
            value=f"${predicted_salary:,.2f}"
        )
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")