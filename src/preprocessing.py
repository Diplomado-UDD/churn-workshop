"""Feature preprocessing and transformation pipeline."""

import logging

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_RAW, MODELS_DIR, PREPROCESSOR_FILE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_feature_types(df: pd.DataFrame) -> tuple[list, list]:
    """Identify categorical and numerical features."""
    # Exclude target and ID columns
    exclude_cols = ["customer_id", "churned", "signup_date"]
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    categorical_features = [
        col for col in feature_cols
        if df[col].dtype == "object" or col in ["mobile_app_user"]
    ]

    numerical_features = [
        col for col in feature_cols
        if col not in categorical_features
    ]

    logger.info(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    logger.info(f"Numerical features ({len(numerical_features)}): {numerical_features}")

    return categorical_features, numerical_features


def create_preprocessor(categorical_features: list, numerical_features: list) -> ColumnTransformer:
    """Create preprocessing pipeline with encoding and scaling."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_features),
        ],
        remainder="drop"
    )

    return preprocessor


def preprocess_data(
    df: pd.DataFrame,
    preprocessor: ColumnTransformer = None,
    fit: bool = True
) -> tuple:
    """Apply preprocessing transformations."""
    categorical_features, numerical_features = get_feature_types(df)

    if preprocessor is None:
        preprocessor = create_preprocessor(categorical_features, numerical_features)

    X = df.drop(["customer_id", "churned", "signup_date"], axis=1, errors="ignore")
    y = df["churned"] if "churned" in df.columns else None

    if fit:
        logger.info("Fitting preprocessor on data...")
        X_transformed = preprocessor.fit_transform(X)
    else:
        logger.info("Transforming data with existing preprocessor...")
        X_transformed = preprocessor.transform(X)

    # Get feature names after transformation
    feature_names = []
    feature_names.extend(numerical_features)

    # Add one-hot encoded feature names
    if hasattr(preprocessor.named_transformers_["cat"], "get_feature_names_out"):
        cat_features = preprocessor.named_transformers_["cat"].get_feature_names_out(
            categorical_features
        )
        feature_names.extend(cat_features)

    logger.info(f"Transformed shape: {X_transformed.shape}")

    return X_transformed, y, preprocessor, feature_names


def save_preprocessor(preprocessor: ColumnTransformer, output_path: str = None) -> None:
    """Save fitted preprocessor to disk."""
    if output_path is None:
        output_path = MODELS_DIR / PREPROCESSOR_FILE

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, output_path)
    logger.info(f"Preprocessor saved to {output_path}")


def load_preprocessor(input_path: str = None) -> ColumnTransformer:
    """Load fitted preprocessor from disk."""
    if input_path is None:
        input_path = MODELS_DIR / PREPROCESSOR_FILE

    preprocessor = joblib.load(input_path)
    logger.info(f"Preprocessor loaded from {input_path}")
    return preprocessor


if __name__ == "__main__":
    # Test preprocessing pipeline
    from config import CUSTOMERS_FILE

    df = pd.read_csv(DATA_RAW / CUSTOMERS_FILE)
    logger.info(f"Loaded {len(df)} customers")

    X_transformed, y, preprocessor, feature_names = preprocess_data(df, fit=True)
    logger.info(f"Features: {len(feature_names)}")

    save_preprocessor(preprocessor)
