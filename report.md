# Project Report — Interpretable AI in Credit Risk Modeling (Template)

## 1. Title and Team
- Project title: Interpretable AI in Credit Risk Modeling: SHAP Analysis of Gradient Boosting Machines
- Team: <Your name(s)>
- Date: <Submission date>

## 2. Executive Summary
- Short summary of objective, dataset, model, key results (ROC-AUC, accuracy), and main SHAP findings.

## 3. Dataset
- Source, description, preprocessing steps, train/validation/test splits.
- Include datasheet.md as appendix.

## 4. Problem Statement & Performance Metrics
- Define the prediction target (default vs non-default).
- Define metrics used: ROC-AUC (primary), accuracy, precision, recall, confusion matrix.
- Business context: cost of false negatives vs false positives.

## 5. Feature Engineering
- List engineered features, imputations, scaling, encoding.
- Explain domain decisions (e.g., bucketing age, treatment of missing credit-score).

## 6. Model Selection & Training
- Model used: Gradient Boosting (e.g., HistGradientBoosting / XGBoost / LightGBM).
- Hyperparameters and tuning strategy (grid search / random search / CV).
- Final hyperparameters and training time.

## 7. Evaluation
- Present metrics on test set and cross-validation.
- Present confusion matrix and ROC curve plot.

## 8. Interpretability (SHAP)
- Explain SHAP technique briefly.
- Show SHAP summary plot (global) and top dependence plots for 2–3 key features.
- Provide actionable insights: which features increase default probability and by how much.
- Include model risk notes and suggested mitigations.

## 9. Robustness & Fairness Checks
- Stability across seeds, feature importance consistency.
- Basic fairness checks across protected groups (if data available).

## 10. Deployment Considerations
- Model latency, monitoring, data drift, retraining plan.
- Compliance/regulatory notes for finance.

## 11. Conclusion & Future Work
- Summarize findings and propose improvements.

## Appendix
- Code snippets, hardware used, full metrics JSON, datasheet.

