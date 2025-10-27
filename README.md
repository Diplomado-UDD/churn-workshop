# Customer Churn Prediction Pipeline

Production-ready MLOps pipeline for predicting customer churn using synthetic data generation, model training (XGBoost & Random Forest), and LLM-powered explanations.

## Overview

This project demonstrates a complete machine learning pipeline for a churn prediction class exercise:

1. **Data Generation**: Create synthetic customer data (1000 customers) with realistic Chilean startup context
2. **Rule-Based Detection**: Apply transparent 2-factor churn rule with validation
3. **Model Training**: Train and compare XGBoost vs Random Forest models
4. **Batch Prediction**: Score customers monthly and identify high-risk churners
5. **LLM Explanations**: Generate natural language explanations for top at-risk customers

The pipeline includes both **rule-based** and **ML-based** approaches, allowing you to compare simple, explainable rules with sophisticated machine learning models.

## Features

- 🎲 Realistic synthetic data with Faker (sociodemographic + behavioral features)
- 📏 Rule-based churn detection engine with validation
- 🤖 Automated model selection based on recall metric
- 📊 Feature importance analysis
- 🔄 Rule vs ML prediction comparison
- 📈 Comprehensive comparison report with visualizations (Spanish PDF format)
- 🎯 Risk tier assignment (low/medium/high)
- 💬 Provider-agnostic LLM prompts for churn explanations
- 🔧 Modular, reproducible codebase with uv
- 📦 M3 Mac, Ubuntu >21, and GitHub Codespaces compatible

## Project Structure

```
churn-workshop/
├── src/
│   ├── config.py              # Configuration and constants
│   ├── data_generator.py      # Synthetic data generation with Faker
│   ├── preprocessing.py       # Feature engineering and transformations
│   ├── rules_engine.py        # Rule-based churn detection
│   ├── train.py               # Model training and evaluation
│   ├── predict.py             # Batch inference pipeline
│   ├── comparison_report.py   # Rule vs ML comparison report
│   ├── llm_explainer.py       # LLM prompt generation
│   ├── utils.py               # Helper functions
│   └── main.py                # Orchestration script
├── data/
│   ├── raw/                   # Generated customer data
│   └── processed/             # Preprocessed features
├── models/                    # Saved models and preprocessors
├── predictions/               # Batch scoring outputs
├── prompts/                   # LLM explanation prompts
├── results/                   # Training metrics and reports
├── logs/                      # Application logs
├── notebooks/                 # marimo notebooks for exploration
├── pyproject.toml             # uv project configuration
├── uv.lock                    # Locked dependencies
└── README.md                  # This file
```

## Requirements

- Python 3.12
- uv (for dependency management)
- macOS (M3 Mac) / Ubuntu >21 / GitHub Codespaces

## Installation

### 1. Install uv

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or via Homebrew (macOS)
brew install uv
```

### 2. Create Environment and Install Dependencies

```bash
# Clone/navigate to project
cd churn-workshop

# Create virtual environment and install dependencies
uv sync

# Activate virtual environment
source .venv/bin/activate  # macOS/Linux
```

## Quick Start

### Option 1: Run Full Pipeline

```bash
cd src
python main.py --all
```

This will:
1. Generate 1000 synthetic customers
2. Train XGBoost and Random Forest models
3. Generate predictions for all customers
4. Create LLM prompts for top 5 at-risk customers

### Option 2: Run Individual Steps

```bash
# 1. Generate synthetic data
python main.py --generate

# 2. Train models
python main.py --train

# 3. Generate predictions
python main.py --predict

# 4. Generate LLM explanations
python main.py --explain
```

## Usage Details

### Data Generation

Generate synthetic customer dataset with configurable parameters:

```bash
cd src
python data_generator.py
```

**Configuration** (in `config.py`):
- `N_CUSTOMERS`: Number of customers (default: 1000)
- `TARGET_CHURN_RATE`: Target churn percentage (default: 0.25)
- `RANDOM_SEED`: For reproducibility (default: 42)

**Features generated**:
- Sociodemographic: age, gender, region, income (CLP), education, account type
- Behavioral: engagement metrics, transactions, support tickets, login patterns

**Churn generation**: Customer churn is determined by **6 probabilistic factors** (not just the simple rule):
1. Low engagement: `monthly_active_days < 3 AND last_login_days_ago > 30` (35% weight)
2. Low spending: `total_spent_clp < 50,000` (20% weight)
3. High support tickets: `support_tickets > 5` (20% weight)
4. Low session duration: `avg_session_duration < 20 min` (15% weight)
5. Free + low features: `account=free AND features_used < 3` (15% weight)
6. New + low engagement: `days_since_signup < 60 AND sessions < 5` (15% weight)

**Simple rule** (for rule-based detection): `monthly_active_days < 3 AND last_login_days_ago > 30`

This creates **realistic complexity** where the simple rule only captures part of the churn signal, demonstrating the value of ML. See `COMPLEX_CHURN_MODEL.md` for details.

### Rule-Based Churn Detection

Apply rule-based churn detection to understand baseline behavior:

```bash
cd src
python rules_engine.py
```

**What it does**:
1. Applies the 2-factor churn rule to all customers
2. Validates rule implementation correctness
3. Shows example customers in each category
4. Compares rule-based vs ML predictions (if available)

**Outputs**: `predictions/rule_based_predictions_YYYYMMDD.csv` with:
- `rule_based_churn`: Binary prediction (0/1)
- `rule_condition_1`: Monthly active days < 3
- `rule_condition_2`: Last login > 30 days ago
- Customer features

**Custom rules**:
```bash
# Use different thresholds
python rules_engine.py 5 60
# (monthly_active_days < 5 AND last_login_days_ago > 60)
```

**Insights provided**:
- ✓ Total churned vs retained customers
- ✓ Breakdown by individual conditions
- ✓ Edge cases (customers meeting only one condition)
- ✓ Example customers with explanations
- ✓ Agreement rate with ML predictions

### Model Training

Train and compare XGBoost vs Random Forest:

```bash
cd src
python train.py
```

**Process**:
1. Load and preprocess data (one-hot encoding, scaling)
2. Split train/test (80/20, stratified)
3. Train both models with class imbalance handling
4. Evaluate on recall (primary), precision, F1, AUC-ROC
5. Select best model and save

**Outputs**:
- `models/best_model.pkl`: Best performing model
- `models/preprocessor.pkl`: Fitted preprocessing pipeline
- `results/training_log.json`: Metrics and metadata
- `results/feature_importance.csv`: Feature rankings

### Batch Prediction

Score all customers and generate risk assessments:

```bash
cd src
python predict.py
```

**Outputs**: `predictions/churn_predictions_YYYYMMDD.csv` with:
- `customer_id`
- `churn_probability` (0-1 score)
- `predicted_churn` (0/1 binary)
- `risk_tier` (low/medium/high)
- Original customer features

### Comparison Report

Generate comprehensive comparison report with visualizations (in Chilean Spanish):

```bash
cd src
python comparison_report.py

# Or via main pipeline
python main.py --report
```

**What it generates**:
1. **PDF Report** (`reporte_comparacion_churn.pdf`) - Complete PDF with all 5 visualizations
2. **Text Summary** (`00_resumen_reporte.txt`) - Detailed text analysis with statistics (Spanish)

**PDF includes 5 pages with**:
- **Page 1**: Agreement Analysis - Confusion matrix, agreement rates, disagreement breakdown
- **Page 2**: Probability Distribution - ML probability histograms, box plots, violin plots, CDF
- **Page 3**: Feature Analysis - Feature distributions by prediction agreement category
- **Page 4**: Condition Analysis - Rule condition scatter plots, condition breakdown, risk tiers
- **Page 5**: Performance Metrics - **Confusion matrices (rule & ML vs real churn)**, ROC curves, precision/recall/F1, prediction counts

**Language**: All text, labels, and titles in Chilean Spanish (Español Chileno)

**Output location**: `results/comparison_report_YYYYMMDD_HHMMSS/`

**Use for**:
- Understanding model behavior
- Identifying disagreement patterns
- Validating ML learning
- Class presentations (ready-to-present PDF format)
- Stakeholder reporting (professional Spanish documentation)

### LLM Explanations

Generate prompts for top at-risk customers:

```bash
cd src
python llm_explainer.py predictions/churn_predictions_20241027.csv
```

**Outputs**: `prompts/churn_explanations_YYYYMMDD.txt` with detailed prompts for top 5 customers.

**Usage**:
1. Copy prompts from output file
2. Paste into your preferred LLM (Claude, GPT, local model)
3. Get natural language explanations for churn risk
4. Share with customer success team

**Prompt includes**:
- Customer profile (demographics, behavior, transactions)
- Predicted churn probability
- Top contributing features
- Analysis questions for LLM

## Configuration

Edit `src/config.py` to customize:

```python
# Data generation
N_CUSTOMERS = 1000
TARGET_CHURN_RATE = 0.25

# Churn rule
CHURN_RULE = {
    "monthly_active_days_threshold": 3,
    "last_login_days_ago_threshold": 30,
}

# Model parameters
XGBOOST_PARAMS = {...}
RF_PARAMS = {...}

# LLM explanations
TOP_N_CUSTOMERS = 5
```

## Rule-Based vs ML Predictions

This pipeline includes both rule-based and ML-based churn detection approaches:

### Rule-Based Detection

**How it works**: Deterministic 2-factor rule
- Customer churns if `monthly_active_days < 3 AND last_login_days_ago > 30`

**Advantages**:
- ✅ Transparent and explainable
- ✅ No training data required
- ✅ Instant predictions
- ✅ Domain expert knowledge encoded
- ✅ Perfect for baseline/benchmark

**Limitations**:
- ❌ Cannot learn complex patterns
- ❌ Fixed thresholds may not be optimal
- ❌ Ignores other valuable features
- ❌ No probabilistic scores

**Use when**:
- Establishing baseline performance
- Need complete explainability
- Domain rules are well-understood
- Limited or no historical data

### ML-Based Detection

**How it works**: Trained XGBoost/Random Forest models
- Learns patterns from historical data
- Considers all 17+ features
- Outputs probability scores (0-1)

**Advantages**:
- ✅ Learns complex patterns
- ✅ Adapts to data
- ✅ Provides probability scores
- ✅ Uses all available features
- ✅ Can improve over time

**Limitations**:
- ❌ Requires training data
- ❌ Less transparent (black box)
- ❌ Needs periodic retraining
- ❌ Computational overhead

**Use when**:
- Have sufficient historical data
- Need probabilistic predictions
- Want to leverage all features
- Can tolerate some opacity

### Comparison Results

Run both approaches to compare:
```bash
python main.py --rules --predict
```

In this synthetic dataset, rule-based and ML predictions have **~70% agreement** because:
1. Data is generated using **6 churn factors**, not just the simple rule
2. The simple rule only captures Factor 1 (low engagement)
3. ML learns all 6 factors from the data
4. This creates **realistic disagreements** (199 customers ML catches that rule misses)

**Current results**:
- Actual churned: 321 customers (32.1%)
- Rule predicts: 201 churned (20.1%) - **Misses 120 churners**
- ML predicts: 308 churned (30.8%) - **Much closer to reality**
- Agreement rate: **70.9%** (291 disagreements)

This demonstrates **real-world scenarios** where:
- Simple rules are insufficient (only capture one churn pattern)
- ML leverages multiple features to outperform rules
- Disagreements reveal valuable insights
- Hybrid approaches work best (rule for transparency + ML for accuracy)

## Model Performance

Expected performance (synthetic data):
- **Recall**: 0.70-0.90 (primary metric - catch churners)
- **Precision**: 0.60-0.80
- **F1-Score**: 0.65-0.85
- **AUC-ROC**: 0.80-0.95

Actual results logged in `results/training_log.json`.

## Development

### Adding New Features

1. Update feature generation in `data_generator.py`
2. Regenerate data: `python main.py --generate`
3. Retrain models: `python main.py --train`

### Using marimo Notebooks

For interactive exploration:

```bash
uv pip install -e ".[dev]"
marimo edit notebooks/exploration.py
```

### Code Quality

```bash
# Format code
uv run ruff format src/

# Lint code
uv run ruff check src/
```

## Deployment (Future)

For production deployment:

1. **Dockerization**:
   ```dockerfile
   FROM python:3.12-slim
   COPY . /app
   WORKDIR /app
   RUN pip install uv && uv sync --locked
   CMD ["python", "src/main.py", "--all"]
   ```

2. **AWS EC2**:
   - Deploy Docker container on Ubuntu >21 instance
   - Schedule monthly runs via cron
   - Store predictions in S3

3. **Monitoring**:
   - Integrate Prometheus + Grafana
   - Track prediction distributions
   - Alert on data drift

## Troubleshooting

### M3 Mac Compatibility

All libraries are M3-compatible. If you encounter issues:
```bash
# Ensure Rosetta is not interfering
arch -arm64 uv sync
```

### Missing Dependencies

```bash
# Reinstall with locked versions
uv sync --locked
```

### Data Generation Issues

If churn rate deviates from target:
1. Check feature distributions in `data_generator.py`
2. Adjust correlation parameters
3. Regenerate: `python main.py --generate`

## References

- [Faker Documentation](https://faker.readthedocs.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [uv Documentation](https://docs.astral.sh/uv/)

## License

MIT License - Educational/Class Exercise

## Author

ML Class Workshop Project
