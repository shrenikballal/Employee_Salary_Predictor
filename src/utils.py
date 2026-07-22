import json
import joblib
from pathlib import Path
from src.logger import logger

def save_model(model, filepath: Path) -> None:
    """Saves a trained model or preprocessor pipeline to a file."""
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, filepath)
        logger.info(f"Model/Artifact successfully saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save model to {filepath}: {str(e)}")
        raise e

def load_model(filepath: Path):
    """Loads a saved model or preprocessor pipeline from a file."""
    try:
        if not filepath.exists():
            raise FileNotFoundError(f"No file found at {filepath}")
        model = joblib.load(filepath)
        logger.info(f"Model/Artifact loaded successfully from {filepath}")
        return model
    except Exception as e:
        logger.error(f"Failed to Load Model from {filepath}: {str(e)}")
        raise e

def save_json(data: dict, filepath: Path) -> None:
    """Saves a dictionary to a JSON file (great for metrics)."""
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=4)
        logger.info(f"Metrics successfully saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save JSON to {filepath}: {str(e)}")
        raise e