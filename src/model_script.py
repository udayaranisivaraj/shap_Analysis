"""
Train a Gradient Boosting classifier and run SHAP explainability.
Usage: python src/model_script.py
Outputs saved to ../results/
"""
import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import shap
import matplotlib.pyplot as plt

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

def preprocess(df):
    df = df.copy()
    # basic preprocessing: drop id, fill missing if any
    if "loan_id" in df.columns:
        df = df.drop(columns=["loan_id"])
    df = df.fillna(0)
    X = df.drop(columns=["default"])
    y = df["default"]
    return X, y

def train_and_explain(X_train, y_train, X_test, y_test):
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)
    # predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if len(np.unique(y_test))>1 else None,
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0))
    }
    # save model and metrics
    joblib.dump(model, os.path.join(RESULTS_DIR, "gbm_model.joblib"))
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    # SHAP explainability
    explainer = shap.Explainer(model.predict, X_train)  # model-agnostic wrapper for tree models
    shap_values = explainer(X_test)
    # summary plot
    plt.figure(figsize=(8,6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_summary.png"))
    plt.close()
    # feature importance (model's)
    importances = getattr(model, "feature_importances_", None)
    if importances is not None:
        feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)
        plt.figure(figsize=(6,4))
        feat_imp.plot.bar()
        plt.xlabel("Feature")
        plt.ylabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"))
        plt.close()
    return metrics

def main():
    df = load_data()
    X, y = preprocess(df)
    # simple split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y if len(np.unique(y))>1 else None)
    metrics = train_and_explain(X_train, y_train, X_test, y_test)
    print("Metrics:", metrics)
    print("Results saved to:", RESULTS_DIR)

if __name__ == "__main__":
    main()
