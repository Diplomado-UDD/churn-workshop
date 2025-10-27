"""Generate LLM prompts for churn explanation."""

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import PROMPTS_DIR, RESULTS_DIR, TOP_N_CUSTOMERS, TOP_N_FEATURES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_feature_importance(importance_file: str = None) -> pd.DataFrame:
    """Load feature importance from training results."""
    if importance_file is None:
        importance_file = RESULTS_DIR / "feature_importance.csv"

    if not Path(importance_file).exists():
        logger.warning(f"Feature importance file not found: {importance_file}")
        return None

    feature_importance = pd.read_csv(importance_file)
    logger.info(f"Loaded feature importance with {len(feature_importance)} features")

    return feature_importance


def get_top_features_for_customer(
    customer_data: dict,
    feature_importance: pd.DataFrame,
    top_n: int = TOP_N_FEATURES
) -> list:
    """Identify top contributing features for a customer."""
    if feature_importance is None:
        return []

    # Get top N most important features overall
    top_features = feature_importance.head(top_n)["feature"].tolist()

    # Filter to features that exist in customer data
    relevant_features = [
        f for f in top_features
        if any(f.startswith(col) or col in f for col in customer_data.keys())
    ]

    return relevant_features[:top_n]


def format_customer_profile(customer: pd.Series, top_features: list) -> str:
    """Format customer data into readable profile."""
    profile_lines = []

    # Key demographic info
    profile_lines.append(f"Age: {customer.get('age', 'N/A')}")
    profile_lines.append(f"Account Type: {customer.get('account_type', 'N/A')}")
    profile_lines.append(f"Monthly Income (CLP): {customer.get('monthly_income_clp', 'N/A'):,.0f}")
    profile_lines.append(f"Days Since Signup: {customer.get('days_since_signup', 'N/A')}")

    # Key behavioral metrics
    profile_lines.append(f"\nEngagement Metrics:")
    profile_lines.append(f"  - Monthly Active Days: {customer.get('monthly_active_days', 'N/A')}")
    profile_lines.append(f"  - Sessions Per Month: {customer.get('sessions_per_month', 'N/A')}")
    profile_lines.append(
        f"  - Avg Session Duration: {customer.get('avg_session_duration_minutes', 'N/A'):.1f} min"
    )
    profile_lines.append(f"  - Features Used: {customer.get('features_used_count', 'N/A')}")
    profile_lines.append(f"  - Last Login (days ago): {customer.get('last_login_days_ago', 'N/A')}")

    # Transaction behavior
    profile_lines.append(f"\nTransaction Behavior:")
    profile_lines.append(f"  - Total Transactions: {customer.get('transactions_count', 'N/A')}")
    profile_lines.append(f"  - Total Spent (CLP): {customer.get('total_spent_clp', 'N/A'):,.0f}")

    # Support interaction
    profile_lines.append(f"\nSupport:")
    profile_lines.append(f"  - Support Tickets: {customer.get('support_tickets', 'N/A')}")

    return "\n".join(profile_lines)


def create_llm_prompt(
    customer: pd.Series,
    feature_importance: pd.DataFrame = None,
    prompt_style: str = "detailed"
) -> str:
    """Generate LLM prompt for churn explanation."""
    customer_id = customer["customer_id"]
    churn_prob = customer["churn_probability"]
    risk_tier = customer["risk_tier"]

    # Get top features
    customer_dict = customer.to_dict()
    top_features = get_top_features_for_customer(
        customer_dict, feature_importance, TOP_N_FEATURES
    )

    # Format customer profile
    profile = format_customer_profile(customer, top_features)

    if prompt_style == "detailed":
        prompt = f"""# Customer Churn Risk Analysis

## Customer Overview
Customer ID: {customer_id}
Predicted Churn Probability: {churn_prob:.1%}
Risk Tier: {risk_tier.upper()}

## Customer Profile
{profile}

## Task
As a customer success analyst, analyze this customer's profile and explain:

1. **Why is this customer at risk of churning?**
   - Identify the main factors contributing to their churn risk
   - Reference specific metrics from their profile

2. **What patterns indicate disengagement?**
   - Point out concerning trends in their behavior
   - Compare to typical engaged customer patterns

3. **What retention strategies would you recommend?**
   - Suggest 2-3 specific actions to re-engage this customer
   - Tailor recommendations to their profile and behavior

Please provide a concise analysis (3-4 paragraphs) that can be used by the customer success team.
"""

    elif prompt_style == "concise":
        prompt = f"""Analyze this at-risk customer (ID: {customer_id}, {churn_prob:.1%} churn probability):

{profile}

Explain in 2-3 sentences: (1) Why are they likely to churn? (2) What action should we take?
"""

    else:
        raise ValueError(f"Unknown prompt style: {prompt_style}")

    return prompt


def generate_explanation_prompts(
    predictions_df: pd.DataFrame,
    feature_importance: pd.DataFrame = None,
    top_n: int = TOP_N_CUSTOMERS,
    prompt_style: str = "detailed"
) -> list:
    """Generate LLM prompts for top N at-risk customers."""
    logger.info(f"Generating explanation prompts for top {top_n} at-risk customers...")

    # Select top N highest-risk customers
    top_customers = predictions_df.nlargest(top_n, "churn_probability")

    prompts = []
    for idx, customer in top_customers.iterrows():
        prompt = create_llm_prompt(customer, feature_importance, prompt_style)
        prompts.append({
            "customer_id": customer["customer_id"],
            "churn_probability": float(customer["churn_probability"]),
            "risk_tier": customer["risk_tier"],
            "prompt": prompt,
        })

    logger.info(f"Generated {len(prompts)} explanation prompts")

    return prompts


def save_prompts(
    prompts: list,
    output_path: str = None,
    format: str = "txt"
) -> str:
    """Save prompts to file."""
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d")
        if format == "txt":
            filename = f"churn_explanations_{timestamp}.txt"
        else:
            filename = f"churn_explanations_{timestamp}.json"
        output_path = PROMPTS_DIR / filename

    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

    if format == "txt":
        with open(output_path, "w") as f:
            for i, prompt_data in enumerate(prompts, 1):
                f.write(f"{'=' * 80}\n")
                f.write(f"CUSTOMER {i}/{len(prompts)}\n")
                f.write(f"{'=' * 80}\n\n")
                f.write(prompt_data["prompt"])
                f.write(f"\n\n{'=' * 80}\n\n")
    elif format == "json":
        with open(output_path, "w") as f:
            json.dump(prompts, f, indent=2)
    else:
        raise ValueError(f"Unsupported format: {format}")

    logger.info(f"Prompts saved to {output_path}")
    return str(output_path)


def generate_explanations_pipeline(
    predictions_file: str,
    prompt_style: str = "detailed",
    output_format: str = "txt"
) -> str:
    """Execute complete LLM explanation generation pipeline."""
    logger.info("Starting LLM explanation generation pipeline...")

    # Load predictions
    predictions_df = pd.read_csv(predictions_file)
    logger.info(f"Loaded {len(predictions_df)} predictions")

    # Load feature importance
    feature_importance = load_feature_importance()

    # Generate prompts
    prompts = generate_explanation_prompts(
        predictions_df,
        feature_importance,
        top_n=TOP_N_CUSTOMERS,
        prompt_style=prompt_style
    )

    # Save prompts
    output_path = save_prompts(prompts, format=output_format)

    logger.info("Explanation generation complete!")
    logger.info(f"Prompts available at: {output_path}")
    logger.info("\nYou can now:")
    logger.info("  1. Copy prompts to your preferred LLM (Claude, GPT, etc.)")
    logger.info("  2. Use an API to programmatically get explanations")
    logger.info("  3. Review explanations with your customer success team")

    return output_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python llm_explainer.py <predictions_file>")
        print("Example: python llm_explainer.py predictions/churn_predictions_20241027.csv")
        sys.exit(1)

    predictions_file = sys.argv[1]
    generate_explanations_pipeline(predictions_file, prompt_style="detailed", output_format="txt")
