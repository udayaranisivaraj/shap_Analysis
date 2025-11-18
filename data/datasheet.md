# Datasheet for dataset.csv

## Overview
- Small synthetic dataset created for demonstration & reproducibility.
- Rows: 10 (example). Replace with full dataset when available.

## Columns
- `loan_id` : Identifier for loan record
- `age` : Borrower age (years)
- `income` : Annual income (USD)
- `loan_amount` : Loan principal amount (USD)
- `loan_term` : Term in months
- `credit_score` : Credit bureau score (FICO-like)
- `num_past_defaults` : Number of past loan defaults
- `purpose_home_improvement` : 1 if purpose is home improvement else 0
- `purpose_debt_consolidation` : 1 if purpose is debt consolidation else 0
- `past_due_days` : Days past due on last account (0 if none)
- `default` : Target variable; 1 = default (bad), 0 = paid (good)

## Intended use
- Predict `default` based on borrower and loan features.
- This small dataset is only for code demonstration. Use the provided real dataset to report final results.

## Privacy & compliance
- This synthetic dataset contains no PII. For real datasets, ensure compliance with legal/regulatory privacy requirements.
