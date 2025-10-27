"""Utility functions for the churn prediction pipeline."""

import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def ensure_directories_exist(directories: list) -> None:
    """Create directories if they don't exist."""
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.debug(f"Ensured directory exists: {directory}")


def validate_dataframe_schema(
    df: pd.DataFrame,
    required_columns: list,
    data_name: str = "DataFrame"
) -> bool:
    """Validate that dataframe has required columns."""
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        logger.error(
            f"{data_name} is missing required columns: {missing_columns}"
        )
        return False

    logger.info(f"{data_name} schema validation passed")
    return True


def summarize_dataframe(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Print summary statistics for a dataframe."""
    logger.info(f"\n{name} Summary:")
    logger.info(f"  Shape: {df.shape}")
    logger.info(f"  Columns: {list(df.columns)}")
    logger.info(f"  Missing values:\n{df.isnull().sum()}")
    logger.info(f"  Data types:\n{df.dtypes}")


def check_class_balance(y: pd.Series, label_name: str = "target") -> None:
    """Check and report class balance."""
    value_counts = y.value_counts()
    proportions = y.value_counts(normalize=True)

    logger.info(f"\n{label_name} distribution:")
    for value in value_counts.index:
        count = value_counts[value]
        prop = proportions[value]
        logger.info(f"  Class {value}: {count} ({prop:.2%})")


def format_memory_size(size_bytes: int) -> str:
    """Format byte size to human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def get_file_size(file_path: str) -> str:
    """Get file size in human-readable format."""
    path = Path(file_path)
    if not path.exists():
        return "File not found"

    size_bytes = path.stat().st_size
    return format_memory_size(size_bytes)


def list_models_directory(models_dir: Path) -> None:
    """List all files in models directory."""
    if not models_dir.exists():
        logger.warning(f"Models directory not found: {models_dir}")
        return

    logger.info(f"\nModels directory contents ({models_dir}):")
    for file_path in models_dir.iterdir():
        if file_path.is_file():
            size = get_file_size(file_path)
            logger.info(f"  {file_path.name}: {size}")


def verify_pipeline_setup() -> bool:
    """Verify that pipeline directories and dependencies are set up."""
    from config import (
        DATA_RAW,
        LOGS_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        PROMPTS_DIR,
        RESULTS_DIR,
    )

    directories = [DATA_RAW, MODELS_DIR, PREDICTIONS_DIR, PROMPTS_DIR, LOGS_DIR, RESULTS_DIR]

    logger.info("Verifying pipeline setup...")

    ensure_directories_exist(directories)

    logger.info("Pipeline setup verified!")
    return True


if __name__ == "__main__":
    verify_pipeline_setup()
