# Rule-Based Churn Detection Engine

Complete documentation for the rule-based churn detection system.

## Overview

The rules engine provides a transparent, deterministic approach to churn prediction based on simple business logic. It serves as a baseline for comparison with ML models and offers complete explainability.

## The Churn Rule

**Definition**: A customer is considered churned if BOTH conditions are met:

```python
Condition 1: monthly_active_days < 3
Condition 2: last_login_days_ago > 30
```

**Logic**: `Condition 1 AND Condition 2 = Churned`

### Rationale

- **Low engagement** (`monthly_active_days < 3`): Customer is barely using the app
- **Long absence** (`last_login_days_ago > 30`): Customer hasn't logged in recently
- **Combined signal**: Both factors together indicate strong disengagement

## Usage

### Basic Usage

```bash
cd src
python rules_engine.py
```

**Output**:
- Rule-based predictions for all customers
- Validation of rule implementation
- Example customers in each category
- Breakdown by condition
- Comparison with ML predictions (if available)

### Custom Thresholds

Apply different thresholds to experiment:

```bash
# Syntax: python rules_engine.py [active_days_threshold] [login_days_threshold]

# More strict (fewer churners)
python rules_engine.py 2 45

# More lenient (more churners)
python rules_engine.py 5 20

# Very conservative
python rules_engine.py 1 60
```

### Integration with Pipeline

```bash
# Via main orchestration script
python main.py --rules

# Compare with ML predictions
python main.py --rules --predict
```

## Output Format

**File**: `predictions/rule_based_predictions_YYYYMMDD.csv`

**Columns**:
- `customer_id`: Unique identifier
- `rule_based_churn`: Binary prediction (0=retained, 1=churned)
- `rule_condition_1`: Boolean - meets engagement threshold
- `rule_condition_2`: Boolean - meets login threshold
- `monthly_active_days`: Actual value
- `last_login_days_ago`: Actual value
- Additional customer features for analysis

## Example Output

```
================================================================================
RULE-BASED CHURN DETECTION PIPELINE
================================================================================

Applying churn rule:
  Condition 1: monthly_active_days < 3
  Condition 2: last_login_days_ago > 30
  Logic: Condition 1 AND Condition 2

Rule-based churn detection results:
  Total customers: 1000
  Churned: 201 (20.10%)
  Retained: 799 (79.90%)

  Condition breakdown:
    Only condition 1 met: 36
    Only condition 2 met: 187
    Both conditions met (CHURNED): 201

Validating rule implementation...
✓ Rule implementation is CORRECT
  All 201 churned customers meet both conditions
  All 799 retained customers fail at least one condition
```

## Customer Categories

### 1. Churned (Both Conditions Met)

**Characteristics**:
- Very low engagement (0-2 active days)
- Haven't logged in for 30+ days
- High churn risk

**Example**:
```
ID: ad3c2d6d... | Active Days: 0 < 3 ✓ | Last Login: 81 > 30 ✓ | Account: basic
```

**Action**: Immediate intervention required

### 2. Retained (At Least One Condition Failed)

**Characteristics**:
- Either engaged OR logged in recently
- Lower churn risk

**Example**:
```
ID: 9a1de644... | Active Days: 12 < 3 ✗ | Last Login: 8 > 30 ✗ | Account: premium
```

**Action**: Maintain engagement

### 3. Edge Case: Low Engagement, Recent Login

**Characteristics**:
- Few active days but logged in recently (<30 days)
- Potentially exploring or evaluating

**Example**:
```
ID: 371ecd7b... | Active Days: 0 ✓ | Last Login: 26 ✗ | Status: Retained
```

**Action**: Engagement campaign to increase usage

### 4. Edge Case: High Engagement, No Recent Login

**Characteristics**:
- Many active days but haven't logged in recently
- Possibly taking a break

**Example**:
```
ID: 3eb13b90... | Active Days: 4 ✗ | Last Login: 79 ✓ | Status: Retained
```

**Action**: Re-engagement email/notification

## Rule Validation

The engine automatically validates rule correctness:

**Checks**:
1. All churned customers meet BOTH conditions
2. All retained customers fail AT LEAST ONE condition
3. No logical inconsistencies

**Output**:
```
✓ Rule implementation is CORRECT
  All 201 churned customers meet both conditions
  All 799 retained customers fail at least one condition
```

## Comparison with ML Predictions

When both rule-based and ML predictions exist:

```bash
python rules_engine.py
```

**Comparison Metrics**:
- Agreement rate (% of matching predictions)
- Confusion matrix (Rule vs ML)
- Disagreement analysis with probabilities

**Example Output**:
```
Comparing rule-based vs ML predictions...
  Agreement rate: 70.90%
  Agreements: 709
  Disagreements: 291

  Confusion Matrix (Rule vs ML):
                    ML Churned  ML Retained
    Rule Churned          109          92
    Rule Retained         199         600

  Analyzing disagreements:
    Rule says churn, ML says no: 92
      Avg ML probability: 0.156
    Rule says no churn, ML says yes: 199
      Avg ML probability: 0.854
```

**Why 70.9% agreement (not 100%)**:
- Data uses complex 6-factor churn model, not just simple rule
- Simple rule (2 factors) only captures Factor 1 (low engagement)
- ML learns all 6 factors → detects 199 churners rule misses
- This demonstrates ML value over simple rules

### Interpreting Disagreements

**Rule says churn, ML says no**:
- ML may have learned additional retention signals
- Consider feature importance to understand why
- Possibly false positive from rule

**Rule says no churn, ML says yes**:
- ML detected subtle churn patterns
- Features beyond the rule are predictive
- Check ML probability score

## Configuration

Edit `src/config.py` to change default thresholds:

```python
CHURN_RULE = {
    "monthly_active_days_threshold": 3,    # Change this
    "last_login_days_ago_threshold": 30,   # Change this
}
```

Then regenerate data:
```bash
python main.py --generate --rules
```

## Advantages

✅ **Transparent**: Every prediction is explainable
✅ **Fast**: Instant predictions, no training required
✅ **Baseline**: Perfect benchmark for ML models
✅ **Domain-driven**: Encodes business knowledge
✅ **Debuggable**: Easy to trace why customers are flagged

## Limitations

❌ **Rigid**: Fixed thresholds don't adapt
❌ **Simple**: Can't capture complex patterns
❌ **Binary**: No probability scores
❌ **Limited features**: Only uses 2 of 17+ features
❌ **Manual tuning**: Requires expert judgment

## Best Practices

### 1. Start with Rules
Always establish rule-based baseline before ML:
```bash
python main.py --generate --rules
```

### 2. Iterate on Thresholds
Experiment to find optimal balance:
```bash
# Try different thresholds
python rules_engine.py 2 20
python rules_engine.py 3 30
python rules_engine.py 5 45
```

### 3. Compare with ML
Use rules to validate ML predictions:
```bash
python main.py --rules --predict
```

### 4. Analyze Edge Cases
Focus on customers meeting only one condition:
- Targeted interventions
- Feature engineering ideas
- Rule refinement opportunities

### 5. Document Assumptions
Record why thresholds were chosen:
- Business requirements
- Historical data analysis
- Stakeholder input

## Integration with ML Pipeline

### Workflow

```
1. Generate data → Apply rule labels
2. Train ML models → Learn from rule labels
3. Compare predictions → Validate ML learning
4. Production → Use ML, monitor against rules
```

### Hybrid Approach

Combine both methods:
```python
# High-confidence churn: Both rule and ML agree
high_risk = (rule_based_churn == 1) & (ml_probability > 0.7)

# Monitor: ML disagrees with rule
monitor = (rule_based_churn != ml_prediction)
```

## Real-World Considerations

### Adjusting for Your Domain

**SaaS Product**:
- Shorter thresholds (e.g., 7 days inactive)
- Consider feature usage

**E-commerce**:
- Longer thresholds (e.g., 90 days)
- Include purchase recency

**Subscription Service**:
- Add payment status
- Consider support interactions

### Multi-Factor Rules

Extend beyond 2 factors:
```python
# 3-factor rule
churned = (
    (monthly_active_days < 3) &
    (last_login_days_ago > 30) &
    (support_tickets > 5)
)
```

### Weighted Rules

Different importance:
```python
# Score-based approach
churn_score = (
    (monthly_active_days < 3) * 2 +    # Weight: 2
    (last_login_days_ago > 30) * 1 +   # Weight: 1
    (total_spent < 1000) * 1           # Weight: 1
)
churned = churn_score >= 3
```

## Troubleshooting

**Q: Churn rate too high/low?**
A: Adjust thresholds in `config.py` or via command line

**Q: Rule doesn't match business logic?**
A: Modify `apply_churn_rule()` in `data_generator.py`

**Q: Want more factors?**
A: Edit `rules_engine.py` to add conditions

**Q: ML and rule agree ~70%, not 100%?**
A: Correct! Data uses complex 6-factor model. Simple rule (2 factors) can't capture all patterns. ML learns all factors → detects more churners. 70.9% agreement is realistic.

## Summary

The rule-based engine provides:
- ✅ Transparent baseline for churn prediction
- ✅ Validation framework for ML models
- ✅ Educational tool for understanding churn factors
- ✅ Practical tool for threshold experimentation

Use it to establish expectations before building complex ML systems.
