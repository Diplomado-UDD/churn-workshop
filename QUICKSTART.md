# Quickstart Guide

Get your churn prediction pipeline running in 5 minutes.

## Prerequisites

- Python 3.12
- uv installed ([installation guide](https://docs.astral.sh/uv/))

## Step 1: Setup Environment

```bash
# Navigate to project
cd churn-workshop

# Install dependencies (creates .venv automatically)
uv sync

# Activate virtual environment
source .venv/bin/activate  # macOS/Linux
```

## Step 2: Run Complete Pipeline

```bash
# Execute all steps at once
cd src
python main.py --all
```

This will:
1. ✅ Generate 1000 synthetic customers (complex multi-factor churn)
2. ✅ Train XGBoost and Random Forest models
3. ✅ Generate churn predictions
4. ✅ Create LLM prompts for top 5 at-risk customers

**Expected results**:
- Actual churned: ~321 customers (32%)
- Rule predicts: ~201 customers (20%) - Simple rule insufficient
- ML predicts: ~308 customers (31%) - ML captures complexity
- Agreement: ~70% (realistic disagreements)

**Runtime**: ~30 seconds

## Step 3: Review Results

### Model Performance
```bash
cat ../results/training_log.json
```

Key metrics:
- **Recall**: How many churners were caught
- **Precision**: Accuracy of churn predictions
- **Best Model**: XGBoost or RandomForest

### Predictions
```bash
head -20 ../predictions/churn_predictions_*.csv
```

Columns:
- `churn_probability`: 0-1 score (higher = more likely to churn)
- `risk_tier`: high/medium/low
- Customer features for analysis

### Comparison Report (Spanish PDF)
```bash
# Generate visual comparison report
python main.py --report

# View text summary (Spanish)
cat ../results/comparison_report_*/00_resumen_reporte.txt

# Open PDF report (macOS)
open ../results/comparison_report_*/reporte_comparacion_churn.pdf
```

Report includes (in Chilean Spanish):
- **PDF Report**: 5-page professional document with all visualizations
- **Text Summary**: Detailed statistics and recommendations
- Agreement analysis (confusion matrix)
- Probability distributions
- Feature comparisons
- Condition analysis
- Performance metrics

### LLM Prompts
```bash
cat ../prompts/churn_explanations_*.txt
```

Copy prompts to your LLM (Claude, GPT, etc.) to get natural language explanations.

## Step 4: Explore Data (Optional)

### Interactive Analysis
```bash
# Install marimo (if not already)
uv pip install -e ".[dev]"

# Launch notebook
cd ../notebooks
marimo edit exploration.py
```

### Command-line Analysis
```bash
cd ../src

# View feature importance
cat ../results/feature_importance.csv | head -10

# Count high-risk customers
python -c "import pandas as pd; df=pd.read_csv('../predictions/churn_predictions_20251027.csv'); print(f'High risk: {(df.risk_tier==\"high\").sum()}')"
```

## Running Individual Steps

```bash
# Regenerate data only
python main.py --generate

# Run rule-based detection
python main.py --rules

# Retrain models only
python main.py --train

# Regenerate predictions only
python main.py --predict

# Generate comparison report
python main.py --report

# Regenerate LLM prompts only
python main.py --explain

# Complete comparison workflow
python main.py --rules --predict --report
```

## Common Workflows

### Rule-Based Baseline
```bash
# Run rule-based detection to understand baseline
python rules_engine.py

# Try custom thresholds
python rules_engine.py 5 60  # active_days < 5 AND last_login > 60
```

### Monthly Batch Scoring
```bash
# Use existing models to score new customers
python predict.py

# Generate explanations for latest predictions
python llm_explainer.py ../predictions/churn_predictions_*.csv
```

### Experimentation
```bash
# Edit config.py to change parameters
# Example: N_CUSTOMERS = 5000, TARGET_CHURN_RATE = 0.30

# Rerun full pipeline
python main.py --all
```

### Model Retraining
```bash
# After collecting new labeled data
python main.py --train --predict --explain
```

## File Locations

```
data/raw/customers.csv                    → Synthetic customer dataset
models/best_model.pkl                     → Trained model
predictions/churn_predictions_*.csv       → ML-based risk scores
predictions/rule_based_predictions_*.csv  → Rule-based predictions
prompts/churn_explanations_*.txt          → LLM prompts
results/training_log.json                 → Model metrics
```

## Troubleshooting

**Import errors?**
```bash
# Ensure you're in the virtual environment
source .venv/bin/activate

# Reinstall dependencies
uv sync --locked
```

**No predictions found?**
```bash
# Run full pipeline from start
python main.py --all
```

**Want to change churn rule?**
```python
# Edit src/config.py
CHURN_RULE = {
    "monthly_active_days_threshold": 5,  # Change from 3
    "last_login_days_ago_threshold": 60,  # Change from 30
}

# Regenerate everything
python main.py --all
```

## Next Steps

1. **Review** model performance in `results/training_log.json`
2. **Analyze** feature importance to understand churn drivers
3. **Copy** LLM prompts to get natural language explanations
4. **Iterate** on feature engineering or churn rule
5. **Extend** with real data when ready

## Getting Help

- 📖 Full documentation: `README.md`
- 🏗️ Architecture details: See blueprint document
- 💻 Code reference: All modules in `src/` are documented

Happy churning! 🎯
