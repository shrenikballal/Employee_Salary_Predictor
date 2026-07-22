# 💼 Employee Salary Prediction System

An end-to-end, production-ready Machine Learning system designed to predict employee compensation packages based on professional background, experience level, education, and role characteristics. Built using a modular engineering architecture, custom preprocessing pipelines, structured logging, and interactive web deployment with Streamlit.

---

## 📌 Executive Summary

Predicting employee compensation requires balancing continuous numerical signals (experience, age) and categorical domain profiles (job title, education). This project implements a model-agnostic ML pipeline that automates data ingestion, cleaning, feature transformation, model selection, and artifact persistence.

The pipeline compares multiple linear and ensemble models with cross-validation checks to guard against overfitting. The winning model (**XGBoost**) achieves an **$R^2$ score of 0.9047** and a **Test RMSE of $16,139.78**, deployed cleanly via a user-friendly Streamlit interface.

## Dataset Features

The model predicts salary using:

- Age
- Gender
- Education Level
- Job Title
- Years of Experience
---

## 🛠️ Project Structure

```text
EMPLOYEE-SALARY-PREDICTOR/
│
├── app/
│   └── app.py             # Streamlit graphical interface
├── data/
│   └── Salary_Data.csv    # Raw employee salary dataset
├── logs/
│   └── production.log     # UTF-8 encoded runtime logs
├── models/
│   ├── best_model.joblib  # Winning model artifact (XGBoost)
│   └── preprocessor.joblib# Scalers and encoders pipeline artifact
├── notebooks/
│   └── eda.ipynb          # Target analysis, boxplots, and feature correlations
├── src/
│   ├── __init__.py
│   ├── evaluate.py        # Evaluation metrics module (R², RMSE, MAE)
│   ├── logger.py          # Unified logging system
│   ├── predict.py         # Batch and single inference engine
│   ├── preprocess.py     # Custom ColumnTransformer & data cleaner
│   ├── train.py           # Model training orchestration
│   └── utils.py           # IO utilities for joblib/json persistence
├── .gitignore             # Standard ML environment ignore rules
├── config.py              # Centralized hyperparameter and path configs
├── readme.md              # Documentation
└── requirements.txt       # Project dependencies
```
## 📊 Exploratory Data Analysis & Target Behavior
1. **Target Distribution** (`Salary`):
- Skewness: `0.057` (Approximately symmetric, normal target distribution).
- Transformation: No `np.log1p` transformation was needed as the raw target showed zero extreme leverage points.
2. **Outlier Assessment**: Boxplot analysis confirmed zero mathematical outliers in `Salary`, spanning cleanly from $0 to **$250,000**.
3. **Multimodal Salary Bands:** Histogram breakdown revealed three distinct clusters representing Entry-Level, Mid-Level, and Executive compensation tiers.

## 📈 Model Performance & Overfitting Matrix
Six distinct model architectures were evaluated using cross-validation and split-sample validation to detect overfitting.
| Model | Train R² | Test R² | Train RMSE ($) | Test RMSE ($) | Status |
|:------|---------:|---------:|---------------:|--------------:|:------|
| Linear Regression | 0.8296 | 0.8343 | 21,197.51 | 21,288.15 | ✅ Good Fit |
| Ridge Regression | 0.8294 | 0.8332 | 21,212.94 | 21,358.27 | ✅ Good Fit |
| Lasso Regression | 0.8296 | 0.8342 | 21,197.61 | 21,294.39 | ✅ Good Fit |
| ElasticNet | 0.7032 | 0.6695 | 27,980.92 | 30,063.79 | ⚠️ Underfitting |
| Random Forest | 0.8614 | 0.8431 | 19,120.29 | 20,711.33 | ✅ Robust |
| **XGBoost 🏆** | **0.9576** | **0.9047** | **10,576.30** | **16,139.78** | **🥇 Winning Model** |

**Selection Decision: XGBoost** achieved the highest explanation of variance ($R^2 = 0.9047$) and lowest root mean squared error (Test RMSE: $16,139.78), successfully capturing complex non-linear feature interactions between experience level and specific job titles.

## 🚀 Getting Started
1. Clone & Set Up Environment 
# Clone repository
```bash
git clone [https://github.com/shrenikballal/Employee_Salary_Predictor.git](https://github.com/shrenikballal/Employee_Salary_Predictor.git)
cd Employee_Salary_Predictor

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```
2. Train Models & Save Artifacts
Execute the training pipeline orchestrator. This cleans data, handles rare categories, trains all candidate models, logs results to `logs/production.log`, and saves winning artifacts to `models/`:
```bash
python -m src.train
```
3. Launch Streamlit Web Application to Serve the interactive UI locally:
```bash
streamlit run app/app.py
```

## 💻 Tech Stack
- Language: Python 3.10+
- Core ML Libraries: Scikit-Learn, XGBoost, Pandas, NumPy
- Data Visualization: Seaborn, Matplotlib
- Deployment & Interface: Streamlit
- Model Persistence: Joblib

## Future Improvements

- Hyperparameter tuning using Optuna
- Docker containerization
- CI/CD with GitHub Actions
- Cloud deployment (Render/AWS)
- SHAP explainability
- REST API using FastAPI

## 🛡️ License
Distributed under the MIT License. See `LICENSE` for more information.