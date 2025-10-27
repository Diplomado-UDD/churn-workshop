"""Model training and evaluation pipeline."""

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config import (
    CUSTOMERS_FILE,
    DATA_RAW,
    MODELS_DIR,
    MODEL_FILE,
    RANDOM_SEED,
    RESULTS_DIR,
    RF_PARAMS,
    STRATIFY,
    TEST_SIZE,
    TRAINING_LOG_FILE,
    XGBOOST_PARAMS,
)
from preprocessing import load_preprocessor, preprocess_data, save_preprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(file_path: str = None) -> pd.DataFrame:
    """Load customer data."""
    if file_path is None:
        file_path = DATA_RAW / CUSTOMERS_FILE

    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df)} customers from {file_path}")
    return df


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED
) -> tuple:
    """Split data into train and test sets with stratification."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if STRATIFY else None
    )

    logger.info(f"Train set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    logger.info(f"Train churn rate: {y_train.mean():.2%}")
    logger.info(f"Test churn rate: {y_test.mean():.2%}")

    return X_train, X_test, y_train, y_test


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    """Train XGBoost classifier."""
    logger.info("Training XGBoost model...")

    # Calculate scale_pos_weight for imbalanced classes
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    params = XGBOOST_PARAMS.copy()
    params["scale_pos_weight"] = scale_pos_weight

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    logger.info("XGBoost training complete")
    return model


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Train Random Forest classifier."""
    logger.info("Training Random Forest model...")

    params = RF_PARAMS.copy()
    params["class_weight"] = "balanced"

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    logger.info("Random Forest training complete")
    return model


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str
) -> dict:
    """Evaluate model and return metrics."""
    logger.info(f"Evaluating {model_name}...")

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    auc = roc_auc_score(y_test, y_pred_proba)

    metrics = {
        "model": model_name,
        "recall": float(recall),
        "precision": float(precision),
        "f1_score": float(f1),
        "auc_roc": float(auc),
    }

    logger.info(f"{model_name} Metrics:")
    logger.info(f"  Recall: {recall:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  F1-Score: {f1:.4f}")
    logger.info(f"  AUC-ROC: {auc:.4f}")

    # Print confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"  Confusion Matrix:\n{cm}")

    # Print classification report
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    return metrics


def select_best_model(
    models: dict,
    metrics: dict,
    primary_metric: str = "recall"
) -> tuple:
    """Select best model based on primary metric."""
    logger.info(f"\nSelecting best model based on {primary_metric}...")

    best_model_name = max(metrics, key=lambda x: metrics[x][primary_metric])
    best_model = models[best_model_name]
    best_metrics = metrics[best_model_name]

    logger.info(f"Best model: {best_model_name}")
    logger.info(f"  {primary_metric.capitalize()}: {best_metrics[primary_metric]:.4f}")

    return best_model, best_model_name, best_metrics


def get_feature_importance(
    model,
    feature_names: list,
    top_n: int = 10
) -> pd.DataFrame:
    """Extract and return top feature importances."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        logger.warning("Model does not have feature_importances_ attribute")
        return None

    feature_importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    logger.info(f"\nTop {top_n} Feature Importances:")
    for idx, row in feature_importance_df.head(top_n).iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.4f}")

    return feature_importance_df


def save_model(model, output_path: str = None) -> None:
    """Save trained model to disk."""
    if output_path is None:
        output_path = MODELS_DIR / MODEL_FILE

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    logger.info(f"Model saved to {output_path}")


def save_training_log(log_data: dict, output_path: str = None) -> None:
    """Save training metadata and metrics."""
    if output_path is None:
        output_path = RESULTS_DIR / TRAINING_LOG_FILE

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    log_data["timestamp"] = datetime.now().isoformat()

    with open(output_path, "w") as f:
        json.dump(log_data, f, indent=4)

    logger.info(f"Training log saved to {output_path}")


def train_pipeline() -> None:
    """Execute complete training pipeline."""
    logger.info("Starting training pipeline...")

    # Load data
    df = load_data()

    # Preprocess
    X, y, preprocessor, feature_names = preprocess_data(df, fit=True)
    save_preprocessor(preprocessor)

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train models
    xgb_model = train_xgboost(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # Evaluate models
    models = {
        "XGBoost": xgb_model,
        "RandomForest": rf_model,
    }

    metrics = {}
    for name, model in models.items():
        metrics[name] = evaluate_model(model, X_test, y_test, name)

    # Select best model
    best_model, best_model_name, best_metrics = select_best_model(models, metrics)

    # Feature importance
    feature_importance = get_feature_importance(best_model, feature_names)
    if feature_importance is not None:
        feature_importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # Save best model
    save_model(best_model)

    # Save training log
    log_data = {
        "best_model": best_model_name,
        "metrics": metrics,
        "feature_names": feature_names,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_seed": RANDOM_SEED,
    }
    save_training_log(log_data)

    logger.info("Training pipeline complete!")


if __name__ == "__main__":
    train_pipeline()
