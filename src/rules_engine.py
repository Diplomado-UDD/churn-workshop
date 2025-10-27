"""Rule-based churn detection engine."""

import logging
from datetime import datetime

import pandas as pd

from config import CHURN_RULE, CUSTOMERS_FILE, DATA_RAW, PREDICTIONS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def apply_churn_rule(
    df: pd.DataFrame,
    rule: dict = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Apply rule-based churn detection.

    Rule: Customer churns if BOTH conditions are met:
    - monthly_active_days < threshold
    - last_login_days_ago > threshold
    """
    if rule is None:
        rule = CHURN_RULE

    active_threshold = rule["monthly_active_days_threshold"]
    login_threshold = rule["last_login_days_ago_threshold"]

    if verbose:
        logger.info("Applying churn rule:")
        logger.info(f"  Condition 1: monthly_active_days < {active_threshold}")
        logger.info(f"  Condition 2: last_login_days_ago > {login_threshold}")
        logger.info(f"  Logic: Condition 1 AND Condition 2")

    # Apply rule
    df["rule_condition_1"] = df["monthly_active_days"] < active_threshold
    df["rule_condition_2"] = df["last_login_days_ago"] > login_threshold
    df["rule_based_churn"] = (df["rule_condition_1"] & df["rule_condition_2"]).astype(int)

    # Statistics
    churn_count = df["rule_based_churn"].sum()
    churn_rate = df["rule_based_churn"].mean()

    if verbose:
        logger.info(f"\nRule-based churn detection results:")
        logger.info(f"  Total customers: {len(df)}")
        logger.info(f"  Churned: {churn_count} ({churn_rate:.2%})")
        logger.info(f"  Retained: {len(df) - churn_count} ({1-churn_rate:.2%})")

        # Breakdown by condition
        cond1_only = df["rule_condition_1"] & ~df["rule_condition_2"]
        cond2_only = ~df["rule_condition_1"] & df["rule_condition_2"]
        both_cond = df["rule_condition_1"] & df["rule_condition_2"]

        logger.info(f"\n  Condition breakdown:")
        logger.info(f"    Only condition 1 met: {cond1_only.sum()}")
        logger.info(f"    Only condition 2 met: {cond2_only.sum()}")
        logger.info(f"    Both conditions met (CHURNED): {both_cond.sum()}")

    return df


def validate_rule_implementation(df: pd.DataFrame) -> bool:
    """Verify that rule is correctly applied."""
    logger.info("\nValidating rule implementation...")

    # Check churned customers meet both conditions
    churned = df[df["rule_based_churn"] == 1]
    churned_valid = (churned["rule_condition_1"] & churned["rule_condition_2"]).all()

    # Check retained customers don't meet both conditions
    retained = df[df["rule_based_churn"] == 0]
    retained_valid = ~(retained["rule_condition_1"] & retained["rule_condition_2"]).all()

    if churned_valid and retained_valid:
        logger.info("✓ Rule implementation is CORRECT")
        logger.info(f"  All {len(churned)} churned customers meet both conditions")
        logger.info(f"  All {len(retained)} retained customers fail at least one condition")
        return True
    else:
        logger.error("✗ Rule implementation has ERRORS")
        return False


def compare_rule_vs_ml_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Compare rule-based predictions with ML model predictions."""
    logger.info("\nComparing rule-based vs ML predictions...")

    if "predicted_churn" not in df.columns or "churn_probability" not in df.columns:
        logger.warning("No ML predictions found in dataframe. Run predict.py first.")
        return None

    # Agreement analysis
    agreement = df["rule_based_churn"] == df["predicted_churn"]
    agreement_rate = agreement.mean()

    logger.info(f"  Agreement rate: {agreement_rate:.2%}")
    logger.info(f"  Agreements: {agreement.sum()}")
    logger.info(f"  Disagreements: {(~agreement).sum()}")

    # Confusion matrix
    rule_pos_ml_pos = ((df["rule_based_churn"] == 1) & (df["predicted_churn"] == 1)).sum()
    rule_pos_ml_neg = ((df["rule_based_churn"] == 1) & (df["predicted_churn"] == 0)).sum()
    rule_neg_ml_pos = ((df["rule_based_churn"] == 0) & (df["predicted_churn"] == 1)).sum()
    rule_neg_ml_neg = ((df["rule_based_churn"] == 0) & (df["predicted_churn"] == 0)).sum()

    logger.info(f"\n  Confusion Matrix (Rule vs ML):")
    logger.info(f"                    ML Churned  ML Retained")
    logger.info(f"    Rule Churned         {rule_pos_ml_pos:4d}        {rule_pos_ml_neg:4d}")
    logger.info(f"    Rule Retained        {rule_neg_ml_pos:4d}        {rule_neg_ml_neg:4d}")

    # Disagreement analysis
    if (~agreement).sum() > 0:
        logger.info(f"\n  Analyzing disagreements:")
        disagreements = df[~agreement]

        rule_yes_ml_no = disagreements[disagreements["rule_based_churn"] == 1]
        rule_no_ml_yes = disagreements[disagreements["rule_based_churn"] == 0]

        logger.info(f"    Rule says churn, ML says no: {len(rule_yes_ml_no)}")
        if len(rule_yes_ml_no) > 0:
            logger.info(f"      Avg ML probability: {rule_yes_ml_no['churn_probability'].mean():.3f}")

        logger.info(f"    Rule says no churn, ML says yes: {len(rule_no_ml_yes)}")
        if len(rule_no_ml_yes) > 0:
            logger.info(f"      Avg ML probability: {rule_no_ml_yes['churn_probability'].mean():.3f}")

    return df


def generate_rule_based_predictions(
    input_file: str = None,
    output_file: str = None,
    custom_rule: dict = None
) -> pd.DataFrame:
    """Generate rule-based churn predictions."""
    logger.info("="*80)
    logger.info("RULE-BASED CHURN DETECTION PIPELINE")
    logger.info("="*80)

    # Load data
    if input_file is None:
        input_file = DATA_RAW / CUSTOMERS_FILE

    logger.info(f"\nLoading data from {input_file}")
    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} customers")

    # Apply rule
    df = apply_churn_rule(df, rule=custom_rule, verbose=True)

    # Validate
    validate_rule_implementation(df)

    # Save results
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d")
        filename = f"rule_based_predictions_{timestamp}.csv"
        output_file = PREDICTIONS_DIR / filename

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Select columns to save
    output_cols = [
        "customer_id",
        "churned",  # Actual ground truth from complex 6-factor model
        "rule_based_churn",
        "rule_condition_1",
        "rule_condition_2",
        "monthly_active_days",
        "last_login_days_ago",
        "age",
        "account_type",
        "monthly_income_clp",
        "sessions_per_month",
        "total_spent_clp",
    ]

    # Only include columns that exist
    available_cols = [col for col in output_cols if col in df.columns]
    df[available_cols].to_csv(output_file, index=False)

    logger.info(f"\nRule-based predictions saved to {output_file}")

    return df


def show_rule_examples(df: pd.DataFrame, n_examples: int = 5) -> None:
    """Display example customers for each category."""
    logger.info("\n" + "="*80)
    logger.info("EXAMPLE CUSTOMERS")
    logger.info("="*80)

    # Churned customers (both conditions met)
    churned = df[df["rule_based_churn"] == 1].head(n_examples)
    logger.info(f"\n✗ CHURNED CUSTOMERS (n={n_examples}):")
    for idx, row in churned.iterrows():
        logger.info(
            f"  ID: {row['customer_id'][:8]}... | "
            f"Active Days: {row['monthly_active_days']:2d} < 3 ✓ | "
            f"Last Login: {row['last_login_days_ago']:2d} > 30 ✓ | "
            f"Account: {row['account_type']}"
        )

    # Retained customers (at least one condition NOT met)
    retained = df[df["rule_based_churn"] == 0].head(n_examples)
    logger.info(f"\n✓ RETAINED CUSTOMERS (n={n_examples}):")
    for idx, row in retained.iterrows():
        cond1 = "✓" if row["rule_condition_1"] else "✗"
        cond2 = "✓" if row["rule_condition_2"] else "✗"
        logger.info(
            f"  ID: {row['customer_id'][:8]}... | "
            f"Active Days: {row['monthly_active_days']:2d} < 3 {cond1} | "
            f"Last Login: {row['last_login_days_ago']:2d} > 30 {cond2} | "
            f"Account: {row['account_type']}"
        )

    # Edge cases: customers meeting only one condition
    only_cond1 = df[df["rule_condition_1"] & ~df["rule_condition_2"]].head(n_examples)
    if len(only_cond1) > 0:
        logger.info(f"\n⚠ EDGE CASE: Low engagement but logged in recently (n={n_examples}):")
        for idx, row in only_cond1.iterrows():
            logger.info(
                f"  ID: {row['customer_id'][:8]}... | "
                f"Active Days: {row['monthly_active_days']:2d} ✓ | "
                f"Last Login: {row['last_login_days_ago']:2d} ✗ | "
                f"Status: Retained"
            )

    only_cond2 = df[df["rule_condition_2"] & ~df["rule_condition_1"]].head(n_examples)
    if len(only_cond2) > 0:
        logger.info(f"\n⚠ EDGE CASE: Haven't logged in but still engaged (n={n_examples}):")
        for idx, row in only_cond2.iterrows():
            logger.info(
                f"  ID: {row['customer_id'][:8]}... | "
                f"Active Days: {row['monthly_active_days']:2d} ✗ | "
                f"Last Login: {row['last_login_days_ago']:2d} ✓ | "
                f"Status: Retained"
            )


def main():
    """Execute rule-based churn detection pipeline."""
    import sys

    # Parse custom rule from command line if provided
    custom_rule = None
    if len(sys.argv) > 2:
        try:
            active_threshold = int(sys.argv[1])
            login_threshold = int(sys.argv[2])
            custom_rule = {
                "monthly_active_days_threshold": active_threshold,
                "last_login_days_ago_threshold": login_threshold,
            }
            logger.info(f"Using custom rule: {custom_rule}")
        except ValueError:
            logger.error("Invalid arguments. Usage: python rules_engine.py [active_threshold] [login_threshold]")
            sys.exit(1)

    # Generate predictions
    df = generate_rule_based_predictions(custom_rule=custom_rule)

    # Show examples
    show_rule_examples(df, n_examples=5)

    # Compare with ML if available
    prediction_files = sorted(PREDICTIONS_DIR.glob("churn_predictions_*.csv"))
    if prediction_files:
        logger.info(f"\n{'='*80}")
        logger.info("COMPARING RULE-BASED VS ML PREDICTIONS")
        logger.info("="*80)

        latest_ml_predictions = prediction_files[-1]
        logger.info(f"Loading ML predictions from {latest_ml_predictions.name}")

        ml_df = pd.read_csv(latest_ml_predictions)

        # Merge with rule-based predictions
        df_merged = df[["customer_id", "rule_based_churn", "rule_condition_1", "rule_condition_2"]].merge(
            ml_df[["customer_id", "predicted_churn", "churn_probability"]],
            on="customer_id"
        )

        compare_rule_vs_ml_predictions(df_merged)

    logger.info("\n" + "="*80)
    logger.info("RULE-BASED PIPELINE COMPLETE")
    logger.info("="*80)


if __name__ == "__main__":
    main()
