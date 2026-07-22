from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from pathlib import Path

TARGET = "Salary"

NUMERICAL_FEATURES = ["Years of Experience", "Age"]

ORDINAL_FEATURES = ["Education Level"]

NOMINAL_FEATURES = ["Gender", "Job Title"]

EDUCATION_ORDER = [["High School", "Bachelor's", "Master's", "PhD"]]

EDUCATION_MAPPING = {
    "Bachelor's Degree": "Bachelor's",
    "Master's Degree": "Master's",
    "phD": "PhD"
}

RANDOM_STATE = 42

MODELS = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(max_iter=1000, random_state=RANDOM_STATE),
    "Lasso": Lasso(random_state=RANDOM_STATE),
    "ElasticNet": ElasticNet(l1_ratio=0.5, max_iter=1000, tol=0.01, random_state=RANDOM_STATE),
    "RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE, max_depth=5, min_samples_leaf=1),
    "XGBoost": XGBRegressor(random_state=RANDOM_STATE, n_estimators=200, learning_rate=0.05)
}

MODEL_DIR = Path("models")

DATA_PATH = "data/Salary_Data.csv"

MODEL_PATH = Path("models/best_model.joblib")