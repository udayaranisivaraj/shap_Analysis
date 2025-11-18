# Interpretable AI in Credit Risk Modeling: SHAP Analysis of Gradient Boosting Machines

**Project goal (Tamil):**
இந்த project-இன் நோக்கம்: Gradient Boosting Machine (GBM) (e.g., XGBoost/LightGBM) பயன்படுத்தி credit default prediction model உருவாக்கி, SHAP (SHapley Additive exPlanations) மூலம் அந்த model-இன் முடிவுகளை விளக்கமாக (interpretable) அறியவைக்க வேண்டும். இதில் data preparation, model training, evaluation, மற்றும் SHAP interpretability analysis (summary plots, dependence plots, force plots) அடங்கும்.

**Project goal (English):**
Build a high-performance credit default prediction model using a Gradient Boosting Machine and provide deep model explainability using SHAP. Produce reproducible code, a clear report, a datasheet, and deliverable files so this project can be evaluated and reproduced.

---

## Contents of this ZIP
- `README.md` (this file)
- `data/dataset.csv` - example synthetic dataset (small) to run the pipeline quickly
- `data/datasheet.md` - dataset description
- `src/model_script.py` - runnable script: train model, save model, compute SHAP summary plot
- `requirements.txt` - Python packages needed
- `report.md` - project report template and recommended contents to get >90%
- `rubric_and_checklist.md` - checklist of deliverables and grading tips
- `run_and_generate_results.sh` - bash runner to reproduce results
- `results/` - (empty) output folder where model and plots will be saved

---

## How to run (example)
1. Create virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   bash run_and_generate_results.sh
   ```
3. Outputs (in `results/`):
   - `gbm_model.joblib` - trained model
   - `shap_summary.png` - SHAP summary plot
   - `metrics.json` - evaluation metrics (accuracy, roc_auc, precision, recall)
   - `feature_importance.png` - model feature importance chart

---

## Notes to evaluator / student
- Replace the synthetic dataset with the real dataset provided by the instructor.
- Tune hyperparameters (use cross-validation) and document hyperparameters and training seed in `report.md`.
- For regulated environments (finance), include fairness checks, stability checks, and a short compliance note in report.

