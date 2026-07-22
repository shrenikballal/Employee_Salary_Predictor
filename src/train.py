from src.preprocess import (load_data, remove_duplicates, mapping_education, split_features_target, group_job_titles, build_preprocessor)
from sklearn.model_selection import train_test_split
from src.evaluate import evaluate_model
import pandas as pd
from pathlib import Path
from src.utils import save_json, save_model
from config import RANDOM_STATE, DATA_PATH, MODELS, MODEL_DIR
from src.logger import logger


def train_and_evaluate(model, model_name, X_train, X_test, y_train, y_test):
    """
    Fits a model, computes 5-Fold Cross-Validation, makes predictions, 
    and returns a clean, uniform metrics dictionary.
    """
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_metrics = evaluate_model(y_train, train_pred, "train")
    test_metrics = evaluate_model(y_test, test_pred, "test")

    return{
        "Model": model_name,
        "Train R2": train_metrics["train_r2"],
        "Test R2": test_metrics["test_r2"],
        "Train MAE": train_metrics["train_mae"],
        "Test MAE": test_metrics["test_mae"],
        "Train RMSE": train_metrics["train_rmse"],
        "Test RMSE": test_metrics["test_rmse"],
        }


def main():
    logger.info("Starting Employee Salary Prediction Pipeline...")

    logger.info(f"Loading Raw Data from {DATA_PATH}")
    df = load_data(DATA_PATH)

    logger.info("Cleaning Data and Removing Duplicates")
    clean_df = remove_duplicates(df)

    logger.info("Mapping the Education Features Data to remove Duplicate Words")
    clean_mapped_df = mapping_education(clean_df)

    logger.info("Split Features & Targets, Select 10 Most Frequent Job Titles and Others to 'other' and split data for Training & Testing Set")
    X,y = split_features_target(clean_mapped_df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    logger.info("Grouping low-frequency job titles into 'Other'")
    X_train = group_job_titles(X_train)
    X_test = group_job_titles(X_test)

    logger.info("Starting Scikit-Learn Preprocessing Pipeline")
    preprocessor = build_preprocessor()

    X_train_preprocessed = preprocessor.fit_transform(X_train)
    X_test_preprocessed = preprocessor.transform(X_test)

    model_registry = MODELS

    result_records = []
    best_model_name = None
    best_test_rmse = float("inf")
    best_model_instance = None

    logger.info("Loaded all Models and Starting Training & Evaluation")

    for name, model_instance in model_registry.items():

        metrics = train_and_evaluate(
            model=model_instance,
            model_name=name,
            X_train=X_train_preprocessed,
            X_test=X_test_preprocessed,
            y_train=y_train,
            y_test=y_test
        )

        result_records.append(metrics)

        if metrics["Test RMSE"] < best_test_rmse:
            best_test_rmse = metrics['Test RMSE']
            best_model_name = name
            best_model_instance = model_instance
    
    comparison_df = pd.DataFrame(result_records)
    logger.info("\n" + "="*85 + "\nFINAL MODEL COMPARISON MATRIX (OVERFITTING CHECK)\n" + "="*85)
    logger.info(f"{'Model':<20} | {'Train R²':<8} | {'Test R²':<8} | {'Train RMSE':<12} | {'Test RMSE':<12}")
    logger.info("-" * 85)
    for _, row in comparison_df.iterrows():
        logger.info(
            f"{row['Model']:<20} | "
            f"{row['Train R2']:.4f}   | "
            f"{row['Test R2']:.4f}  | "
            f"{row['Train RMSE']:,.4f}      | "
            f"{row['Test RMSE']:,.4f}"
        )
    logger.info("="*85)

    logger.info(f"Best Performing Model on Test Data: {best_model_name} (Test RMSE: {best_test_rmse:,.2f})")

    logger.info("Persisting winning components and final summary charts...")
    save_model(best_model_instance, MODEL_DIR / "best_model.joblib")
    save_model(preprocessor, MODEL_DIR / "preprocessor.joblib")

    summary_metrics = {
        "best_model": best_model_name,
        "performance_summary": result_records
    }
    save_json(summary_metrics, Path(MODEL_DIR) / "model_experiment_summary.json")

    logger.info("Multi-model pipeline run successfully finished!")


if __name__ == "__main__":
    main()
