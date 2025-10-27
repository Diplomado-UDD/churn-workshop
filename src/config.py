"""Configuration and constants for churn prediction pipeline."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PREDICTIONS_DIR = PROJECT_ROOT / "predictions"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"

# Data generation parameters
N_CUSTOMERS = 1000
TARGET_CHURN_RATE = 0.25
RANDOM_SEED = 42

# Chilean regions
CHILEAN_REGIONS = [
    "Región Metropolitana",
    "Región de Valparaíso",
    "Región del Biobío",
    "Región de la Araucanía",
    "Región de Los Lagos",
    "Región de O'Higgins",
    "Región del Maule",
    "Región de Antofagasta",
    "Región de Coquimbo",
    "Región de Tarapacá",
]

# Feature ranges
AGE_RANGE = (18, 70)
INCOME_RANGE = (500000, 8000000)  # CLP
MONTHLY_ACTIVE_DAYS_RANGE = (0, 30)
SESSIONS_RANGE = (0, 100)
SESSION_DURATION_RANGE = (1, 120)  # minutes
FEATURES_USED_RANGE = (0, 10)
TRANSACTIONS_RANGE = (0, 50)
SPENDING_RANGE = (0, 5000000)  # CLP
SUPPORT_TICKETS_RANGE = (0, 15)
LAST_LOGIN_RANGE = (0, 90)  # days ago
REFERRAL_RANGE = (0, 20)
SIGNUP_DAYS_RANGE = (30, 1095)  # 1 month to 3 years

# Churn rule thresholds (for simple rule-based detection)
# Note: Actual churn is determined by multiple factors, making it more complex
CHURN_RULE = {
    "monthly_active_days_threshold": 3,
    "last_login_days_ago_threshold": 30,
}

# Complex churn model factors (used in data generation):
# 1. Low engagement: active_days < 3 AND last_login > 30 (35% weight)
# 2. Low spending: total_spent < 50000 CLP (20% weight)
# 3. High support tickets: support_tickets > 5 (20% weight)
# 4. Low session duration: avg_duration < 20 min (15% weight)
# 5. Free + low features: account=free AND features_used < 3 (15% weight)
# 6. New + low engagement: days_since_signup < 60 AND sessions < 5 (15% weight)
# Total probability capped at 1.0, then applied probabilistically

# Model training parameters
TEST_SIZE = 0.2
STRATIFY = True

# XGBoost parameters
XGBOOST_PARAMS = {
    "max_depth": 6,
    "learning_rate": 0.1,
    "n_estimators": 100,
    "random_state": RANDOM_SEED,
    "eval_metric": "logloss",
    "tree_method": "hist",  # M3 compatible
}

# Random Forest parameters
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# LLM explanation parameters
TOP_N_CUSTOMERS = 5
TOP_N_FEATURES = 5

# File names
CUSTOMERS_FILE = "customers.csv"
PROCESSED_FILE = "processed_features.csv"
MODEL_FILE = "best_model.pkl"
PREPROCESSOR_FILE = "preprocessor.pkl"
TRAINING_LOG_FILE = "training_log.json"
