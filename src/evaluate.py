from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from src.logger import logger

def evaluate_model(y_true, y_predicted, dataset_type: str = "Test") -> dict:
    """
    Calculates regression evaluation metrics and logs the summaries.
    
    Parameters:
    - y_true: Ground truth target values.
    - y_predicted: Predicted target values.
    - dataset_type: String label for logging output (e.g., 'Train', 'Test').
    
    Returns:
    - Dict containing R2, RMSE, and MAE scores.
    """
    r2 = r2_score(y_true, y_predicted)
    mae = mean_absolute_error(y_true, y_predicted)
    rmse = np.sqrt(mean_squared_error(y_true, y_predicted))

    metrics = {
        f"{dataset_type}_r2": float(r2),
        f"{dataset_type}_mae": float(mae),
        f"{dataset_type}_rmse": float(rmse)
    }
    logger.info(f"--- Performance Metrics ({dataset_type}) ---")
    logger.info(f"R2 score: {r2:.4f}")
    logger.info(f"MAE: {mae:.4f}")
    logger.info(f"RMSE: {rmse:.4f}")
    return metrics