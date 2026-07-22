import numpy as np
import pandas as pd
from pathlib import Path
from src.preprocess import mapping_education, group_job_titles
from src.utils import load_model
from src.logger import logger

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
_PREPROCESSOR = None
_MODEL = None


def load_artifacts():
    """
    Singleton pattern to load and cache saved model and preprocessor.
    """
    global _PREPROCESSOR, _MODEL
    if _PREPROCESSOR is None or _MODEL is None:
        logger.info("Loading model and preprocessor artifacts...")
        _PREPROCESSOR = load_model(MODEL_DIR / "preprocessor.joblib")
        _MODEL = load_model(MODEL_DIR / "best_model.joblib")
    return _PREPROCESSOR, _MODEL


def predict_single_salary(input_data: dict) -> float:
    """
    Predicts the salary for a single candidate profile input dictionary.
    
    Expected input keys:
    - Age (float/int)
    - Gender (str): 'Male', 'Female', 'Other'
    - Education Level (str): "Bachelor's", "Master's", "PhD", "High School"
    - Job Title (str): e.g. "Software Engineer", "Data Analyst", etc.
    - Years of Experience (float/int)
    """
    preprocessor, model = load_artifacts()

    # Convert input dict to single-row DataFrame
    df = pd.DataFrame([input_data])

    # Map Education Level variations (e.g., "Master's Degree" -> "Master's")
    df = mapping_education(df)

    # Group low-frequency job titles if applicable
    df = group_job_titles(df)

    # Transform input features via Scikit-Learn ColumnTransformer
    transformed_features = preprocessor.transform(df)

    # Direct salary prediction in USD (No log scale transformation was applied during training)
    predicted_salary = float(model.predict(transformed_features)[0])

    logger.info(
        f"Input Profile: {input_data.get('Job Title')} | "
        f"Exp: {input_data.get('Years of Experience')} yrs | "
        f"Predicted Salary: ${predicted_salary:,.2f}"
    )

    return round(predicted_salary, 2)