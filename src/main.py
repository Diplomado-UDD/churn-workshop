"""Main orchestration script for churn prediction pipeline."""

import argparse
import logging
import sys
from pathlib import Path

from comparison_report import generate_comparison_report
from config import PREDICTIONS_DIR
from data_generator import generate_dataset
from llm_explainer import generate_explanations_pipeline
from predict import batch_predict_pipeline
from rules_engine import generate_rule_based_predictions
from train import train_pipeline
from utils import verify_pipeline_setup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def run_full_pipeline(skip_data_gen: bool = False) -> None:
    """Execute the complete end-to-end pipeline."""
    logger.info("="*80)
    logger.info("STARTING FULL CHURN PREDICTION PIPELINE")
    logger.info("="*80)

    # Verify setup
    verify_pipeline_setup()

    # Step 1: Generate synthetic data
    if not skip_data_gen:
        logger.info("\n[STEP 1/4] Generating synthetic customer data...")
        generate_dataset()
    else:
        logger.info("\n[STEP 1/4] Skipping data generation (using existing data)")

    # Step 2: Train models
    logger.info("\n[STEP 2/4] Training and evaluating models...")
    train_pipeline()

    # Step 3: Generate predictions
    logger.info("\n[STEP 3/4] Generating batch predictions...")
    predictions_df = batch_predict_pipeline()

    # Step 4: Generate LLM explanations
    logger.info("\n[STEP 4/4] Generating LLM explanation prompts...")
    prediction_files = sorted(PREDICTIONS_DIR.glob("churn_predictions_*.csv"))
    if prediction_files:
        latest_predictions = prediction_files[-1]
        generate_explanations_pipeline(
            str(latest_predictions),
            prompt_style="detailed",
            output_format="txt"
        )
    else:
        logger.error("No prediction files found!")

    logger.info("\n" + "="*80)
    logger.info("PIPELINE COMPLETE!")
    logger.info("="*80)
    logger.info("\nNext steps:")
    logger.info("  1. Review model performance in results/training_log.json")
    logger.info("  2. Check predictions in predictions/")
    logger.info("  3. Use LLM prompts from prompts/ with your preferred LLM")


def main():
    """Parse arguments and run pipeline."""
    parser = argparse.ArgumentParser(
        description="Customer Churn Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python main.py --all

  # Run individual steps
  python main.py --generate
  python main.py --train
  python main.py --predict
  python main.py --rules
  python main.py --report
  python main.py --explain

  # Run full pipeline without regenerating data
  python main.py --all --skip-data-gen

  # Compare rule-based vs ML predictions
  python main.py --rules --predict --report
        """
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run complete end-to-end pipeline"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate synthetic customer data"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train and evaluate models"
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Generate batch predictions"
    )
    parser.add_argument(
        "--rules",
        action="store_true",
        help="Run rule-based churn detection"
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate comparison report (rule vs ML)"
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Generate LLM explanation prompts"
    )
    parser.add_argument(
        "--skip-data-gen",
        action="store_true",
        help="Skip data generation when using --all"
    )
    parser.add_argument(
        "--predictions-file",
        type=str,
        help="Path to predictions file for explanation generation"
    )

    args = parser.parse_args()

    # If no arguments provided, show help
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    try:
        if args.all:
            run_full_pipeline(skip_data_gen=args.skip_data_gen)

        else:
            verify_pipeline_setup()

            if args.generate:
                logger.info("Generating synthetic customer data...")
                generate_dataset()

            if args.train:
                logger.info("Training models...")
                train_pipeline()

            if args.predict:
                logger.info("Generating predictions...")
                batch_predict_pipeline()

            if args.rules:
                logger.info("Running rule-based churn detection...")
                generate_rule_based_predictions()

            if args.report:
                logger.info("Generating comparison report...")
                generate_comparison_report()

            if args.explain:
                logger.info("Generating LLM explanations...")
                if args.predictions_file:
                    predictions_file = args.predictions_file
                else:
                    # Use latest predictions file
                    prediction_files = sorted(PREDICTIONS_DIR.glob("churn_predictions_*.csv"))
                    if not prediction_files:
                        logger.error("No prediction files found! Run --predict first.")
                        sys.exit(1)
                    predictions_file = prediction_files[-1]

                generate_explanations_pipeline(
                    str(predictions_file),
                    prompt_style="detailed",
                    output_format="txt"
                )

        logger.info("\nDone!")

    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
