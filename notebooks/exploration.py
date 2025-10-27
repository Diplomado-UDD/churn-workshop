"""marimo notebook for exploring churn prediction data and results."""

import marimo

__generated_with = "0.9.14"
app = marimo.App()


@app.cell
def __():
    import marimo as mo
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    return Path, mo, pd, plt, sns


@app.cell
def __(Path):
    # Define paths
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DATA_PATH = PROJECT_ROOT / "data" / "raw" / "customers.csv"
    PREDICTIONS_PATH = PROJECT_ROOT / "predictions"
    return DATA_PATH, PREDICTIONS_PATH, PROJECT_ROOT


@app.cell
def __(DATA_PATH, mo, pd):
    # Load data
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        mo.md(f"""
        ## Dataset Overview
        - **Customers**: {len(df):,}
        - **Features**: {len(df.columns)}
        - **Churn Rate**: {df['churned'].mean():.2%}
        """)
    else:
        mo.md("⚠️ No data found. Run `python src/main.py --generate` first.")
        df = None
    return (df,)


@app.cell
def __(df, mo, pd):
    # Display sample data
    if df is not None:
        mo.md("### Sample Customers")
        mo.ui.table(df.head(10))
    return


@app.cell
def __(df, plt, sns):
    # Visualize churn distribution
    if df is not None:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Churn rate
        sns.countplot(data=df, x="churned", ax=axes[0, 0])
        axes[0, 0].set_title("Churn Distribution")
        axes[0, 0].set_xlabel("Churned (0=No, 1=Yes)")

        # Monthly active days by churn
        sns.boxplot(data=df, x="churned", y="monthly_active_days", ax=axes[0, 1])
        axes[0, 1].set_title("Monthly Active Days by Churn")

        # Last login by churn
        sns.boxplot(data=df, x="churned", y="last_login_days_ago", ax=axes[1, 0])
        axes[1, 0].set_title("Last Login Days by Churn")

        # Income distribution
        sns.histplot(data=df, x="monthly_income_clp", hue="churned", ax=axes[1, 1])
        axes[1, 1].set_title("Income Distribution by Churn")

        plt.tight_layout()
        fig
    return axes, fig


@app.cell
def __(df, mo):
    # Feature correlations
    if df is not None:
        numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
        correlations = df[numeric_cols].corr()["churned"].sort_values(ascending=False)

        mo.md(f"""
        ### Top Correlations with Churn
        {correlations.head(10).to_markdown()}
        """)
    return correlations, numeric_cols


@app.cell
def __(PREDICTIONS_PATH, mo, pd):
    # Load predictions if available
    prediction_files = sorted(PREDICTIONS_PATH.glob("churn_predictions_*.csv"))

    if prediction_files:
        latest_predictions = prediction_files[-1]
        predictions_df = pd.read_csv(latest_predictions)

        mo.md(f"""
        ## Predictions Overview
        - **File**: {latest_predictions.name}
        - **Customers**: {len(predictions_df):,}
        - **High Risk**: {(predictions_df['risk_tier'] == 'high').sum()}
        - **Medium Risk**: {(predictions_df['risk_tier'] == 'medium').sum()}
        - **Low Risk**: {(predictions_df['risk_tier'] == 'low').sum()}
        """)
    else:
        mo.md("⚠️ No predictions found. Run `python src/main.py --predict` first.")
        predictions_df = None
    return latest_predictions, prediction_files, predictions_df


@app.cell
def __(mo, predictions_df):
    # Display top at-risk customers
    if predictions_df is not None:
        mo.md("### Top 10 At-Risk Customers")
        top_risk = predictions_df.nlargest(10, "churn_probability")[
            ["customer_id", "churn_probability", "risk_tier",
             "monthly_active_days", "last_login_days_ago"]
        ]
        mo.ui.table(top_risk)
    return (top_risk,)


if __name__ == "__main__":
    app.run()
