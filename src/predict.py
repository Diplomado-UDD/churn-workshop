"""Batch prediction pipeline for churn scoring."""

import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from config import (
    CUSTOMERS_FILE,
    DATA_RAW,
    MODELS_DIR,
    MODEL_FILE,
    PREDICTIONS_DIR,
    PREPROCESSOR_FILE,
)
from preprocessing import preprocess_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model(model_path: str = None):
    """Load trained model from disk."""
    if model_path is None:
        model_path = MODELS_DIR / MODEL_FILE

    model = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path}")
    return model


def load_preprocessor_for_prediction(preprocessor_path: str = None):
    """Load fitted preprocessor from disk."""
    if preprocessor_path is None:
        preprocessor_path = MODELS_DIR / PREPROCESSOR_FILE

    preprocessor = joblib.load(preprocessor_path)
    logger.info(f"Preprocessor loaded from {preprocessor_path}")
    return preprocessor


def assign_risk_tier(probabilities: np.ndarray) -> np.ndarray:
    """Assign risk tier based on churn probability."""
    risk_tiers = np.empty(len(probabilities), dtype=object)

    risk_tiers[probabilities < 0.3] = "low"
    risk_tiers[(probabilities >= 0.3) & (probabilities < 0.6)] = "medium"
    risk_tiers[probabilities >= 0.6] = "high"

    return risk_tiers


def predict_churn(
    df: pd.DataFrame,
    model,
    preprocessor,
    include_features: bool = True
) -> pd.DataFrame:
    """Generate churn predictions for customers."""
    logger.info(f"Generating predictions for {len(df)} customers...")

    # Store customer IDs
    customer_ids = df["customer_id"].copy()

    # Preprocess features
    X_transformed, _, _, feature_names = preprocess_data(
        df, preprocessor=preprocessor, fit=False
    )

    # Generate predictions
    predictions = model.predict(X_transformed)
    probabilities = model.predict_proba(X_transformed)[:, 1]

    # Create results dataframe
    results = pd.DataFrame({
        "customer_id": customer_ids,
        "churn_probability": probabilities,
        "predicted_churn": predictions,
        "risk_tier": assign_risk_tier(probabilities),
    })

    # Optionally include original features
    if include_features:
        feature_cols = [
            col for col in df.columns
            if col not in ["customer_id", "churned"]
        ]
        results = pd.concat([results, df[feature_cols].reset_index(drop=True)], axis=1)

    # Sort by churn probability (highest risk first)
    results = results.sort_values("churn_probability", ascending=False).reset_index(drop=True)

    logger.info(f"Predictions complete")
    logger.info(f"  High risk: {(results['risk_tier'] == 'high').sum()}")
    logger.info(f"  Medium risk: {(results['risk_tier'] == 'medium').sum()}")
    logger.info(f"  Low risk: {(results['risk_tier'] == 'low').sum()}")

    return results


def save_predictions(
    predictions_df: pd.DataFrame,
    output_path: str = None
) -> str:
    """Save predictions to CSV file."""
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d")
        filename = f"churn_predictions_{timestamp}.csv"
        output_path = PREDICTIONS_DIR / filename

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")

    return str(output_path)


def batch_predict_pipeline(
    input_file: str = None,
    output_file: str = None
) -> pd.DataFrame:
    """Execute complete batch prediction pipeline."""
    logger.info("Starting batch prediction pipeline...")

    # Load input data
    if input_file is None:
        input_file = DATA_RAW / CUSTOMERS_FILE

    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} customers from {input_file}")

    # Load model and preprocessor
    model = load_model()
    preprocessor = load_preprocessor_for_prediction()

    # Generate predictions
    predictions_df = predict_churn(df, model, preprocessor, include_features=True)

    # Save results
    output_path = save_predictions(predictions_df, output_file)

    logger.info("Batch prediction pipeline complete!")
    logger.info(f"Results available at: {output_path}")

    return predictions_df


if __name__ == "__main__":
    predictions = batch_predict_pipeline()
    print("\nTop 10 highest-risk customers:")
    print(predictions[["customer_id", "churn_probability", "risk_tier"]].head(10))
