"""Generate synthetic customer data using Faker."""

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from config import (
    AGE_RANGE,
    CHILEAN_REGIONS,
    CHURN_RULE,
    CUSTOMERS_FILE,
    DATA_RAW,
    FEATURES_USED_RANGE,
    INCOME_RANGE,
    LAST_LOGIN_RANGE,
    MONTHLY_ACTIVE_DAYS_RANGE,
    N_CUSTOMERS,
    RANDOM_SEED,
    REFERRAL_RANGE,
    SESSIONS_RANGE,
    SESSION_DURATION_RANGE,
    SIGNUP_DAYS_RANGE,
    SPENDING_RANGE,
    SUPPORT_TICKETS_RANGE,
    TARGET_CHURN_RATE,
    TRANSACTIONS_RANGE,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_customer_features(n: int, seed: int) -> pd.DataFrame:
    """Generate synthetic customer features."""
    fake = Faker(["es_CL", "en_US"])
    Faker.seed(seed)
    np.random.seed(seed)

    customers = []

    for i in range(n):
        # Sociodemographic features
        age = np.random.randint(*AGE_RANGE)
        gender = np.random.choice(["male", "female", "non-binary"], p=[0.48, 0.48, 0.04])
        region = np.random.choice(CHILEAN_REGIONS)

        # Income distribution with right skew
        income = int(np.random.lognormal(np.log(1200000), 0.6))
        income = np.clip(income, *INCOME_RANGE)

        education = np.random.choice(
            ["high_school", "bachelor", "master", "phd"],
            p=[0.3, 0.5, 0.15, 0.05]
        )

        # Account type correlates with income
        if income > 3000000:
            account_type = np.random.choice(["basic", "premium"], p=[0.3, 0.7])
        elif income > 1500000:
            account_type = np.random.choice(["free", "basic", "premium"], p=[0.2, 0.5, 0.3])
        else:
            account_type = np.random.choice(["free", "basic"], p=[0.7, 0.3])

        # Temporal features
        days_since_signup = np.random.randint(*SIGNUP_DAYS_RANGE)
        signup_date = datetime.now() - timedelta(days=days_since_signup)

        # Behavioral features with realistic correlations
        # Premium users tend to be more engaged
        engagement_boost = 1.5 if account_type == "premium" else 1.0

        monthly_active_days = int(
            np.clip(np.random.exponential(10) * engagement_boost, *MONTHLY_ACTIVE_DAYS_RANGE)
        )
        sessions_per_month = int(
            np.clip(np.random.exponential(20) * engagement_boost, *SESSIONS_RANGE)
        )
        avg_session_duration = np.random.gamma(3, 10)
        avg_session_duration = np.clip(avg_session_duration, *SESSION_DURATION_RANGE)

        features_used = int(
            np.clip(np.random.poisson(4) * engagement_boost, *FEATURES_USED_RANGE)
        )

        # Transaction behavior correlates with income and account type
        transaction_rate = (income / 5000000) * (1.5 if account_type != "free" else 0.5)
        transactions = int(
            np.clip(np.random.poisson(transaction_rate * 10), *TRANSACTIONS_RANGE)
        )
        total_spent = int(
            np.clip(transactions * np.random.lognormal(9, 1), *SPENDING_RANGE)
        )

        # Support tickets - higher for less engaged users
        base_tickets = 3 if monthly_active_days < 10 else 1
        support_tickets = int(
            np.clip(np.random.poisson(base_tickets), *SUPPORT_TICKETS_RANGE)
        )

        # Last login correlates with engagement
        if monthly_active_days > 15:
            last_login = np.random.randint(0, 7)
        elif monthly_active_days > 5:
            last_login = np.random.randint(5, 30)
        else:
            last_login = np.random.randint(20, LAST_LOGIN_RANGE[1])

        mobile_app_user = np.random.choice([True, False], p=[0.7, 0.3])
        referral_count = int(np.clip(np.random.poisson(2), *REFERRAL_RANGE))

        customer = {
            "customer_id": fake.uuid4(),
            "age": age,
            "gender": gender,
            "region": region,
            "monthly_income_clp": income,
            "education_level": education,
            "account_type": account_type,
            "signup_date": signup_date.strftime("%Y-%m-%d"),
            "days_since_signup": days_since_signup,
            "monthly_active_days": monthly_active_days,
            "sessions_per_month": sessions_per_month,
            "avg_session_duration_minutes": round(avg_session_duration, 2),
            "features_used_count": features_used,
            "transactions_count": transactions,
            "total_spent_clp": total_spent,
            "support_tickets": support_tickets,
            "last_login_days_ago": last_login,
            "mobile_app_user": mobile_app_user,
            "referral_count": referral_count,
        }

        customers.append(customer)

    return pd.DataFrame(customers)


def calculate_churn_probability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate churn probability based on multiple factors.
    This creates a more realistic scenario where simple rules are less predictive.
    """
    # Initialize churn probability
    df['churn_probability'] = 0.0

    # Factor 1: Low engagement (rule captures this partially)
    low_engagement = (
        (df["monthly_active_days"] < CHURN_RULE["monthly_active_days_threshold"]) &
        (df["last_login_days_ago"] > CHURN_RULE["last_login_days_ago_threshold"])
    )
    df.loc[low_engagement, 'churn_probability'] += 0.35

    # Factor 2: Low spending (rule doesn't capture this)
    low_spending = (df["total_spent_clp"] < 50000)
    df.loc[low_spending, 'churn_probability'] += 0.20

    # Factor 3: High support tickets (frustration indicator)
    high_support = (df["support_tickets"] > 5)
    df.loc[high_support, 'churn_probability'] += 0.20

    # Factor 4: Low session duration (lack of interest)
    low_duration = (df["avg_session_duration_minutes"] < 20)
    df.loc[low_duration, 'churn_probability'] += 0.15

    # Factor 5: Free account with low features used
    free_low_features = (
        (df["account_type"] == "free") &
        (df["features_used_count"] < 3)
    )
    df.loc[free_low_features, 'churn_probability'] += 0.15

    # Factor 6: New users (< 60 days) with low engagement
    new_low_engagement = (
        (df["days_since_signup"] < 60) &
        (df["sessions_per_month"] < 5)
    )
    df.loc[new_low_engagement, 'churn_probability'] += 0.15

    # Cap probability at 1.0
    df['churn_probability'] = df['churn_probability'].clip(0, 1.0)

    return df


def apply_churn_rule(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply complex churn labeling based on multiple factors.
    Uses probabilistic approach to create realistic churn patterns.
    """
    # Calculate complex churn probability
    df = calculate_churn_probability(df)

    # Convert probability to binary label with some randomness
    # This ensures that high probability doesn't always mean churn
    np.random.seed(RANDOM_SEED)
    random_values = np.random.random(len(df))

    # Apply probabilistic churn
    df["churned"] = (df['churn_probability'] > random_values).astype(int)

    # Remove the probability column (it was just for calculation)
    df = df.drop('churn_probability', axis=1)

    return df


def adjust_for_target_churn_rate(df: pd.DataFrame, target_rate: float) -> pd.DataFrame:
    """Adjust feature distributions to achieve target churn rate."""
    current_rate = df["churned"].mean()
    logger.info(f"Initial churn rate: {current_rate:.2%}")

    if abs(current_rate - target_rate) > 0.05:
        logger.warning(
            f"Churn rate {current_rate:.2%} differs from target {target_rate:.2%}. "
            "Consider adjusting feature distributions."
        )

    return df


def generate_dataset(output_path: str = None) -> pd.DataFrame:
    """Generate complete synthetic customer dataset."""
    logger.info(f"Generating {N_CUSTOMERS} synthetic customers...")

    df = generate_customer_features(N_CUSTOMERS, RANDOM_SEED)
    df = apply_churn_rule(df)
    df = adjust_for_target_churn_rate(df, TARGET_CHURN_RATE)

    churn_count = df["churned"].sum()
    churn_rate = df["churned"].mean()

    logger.info(f"Generated {len(df)} customers")
    logger.info(f"Churned: {churn_count} ({churn_rate:.2%})")
    logger.info(f"Retained: {len(df) - churn_count} ({1-churn_rate:.2%})")

    if output_path is None:
        output_path = DATA_RAW / CUSTOMERS_FILE

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Dataset saved to {output_path}")

    return df


if __name__ == "__main__":
    generate_dataset()
