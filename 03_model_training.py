"""
Step 3 & 4: Model Development + Model Evaluation
Machine Learning-Based Employee Attrition Prediction and Risk Scoring System
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs('models', exist_ok=True)
os.makedirs('eda_plots', exist_ok=True)

# Load preprocessed data
X_train = pd.read_csv('artifacts/X_train_resampled.csv')
y_train = pd.read_csv('artifacts/y_train_resampled.csv').squeeze()
X_test = pd.read_csv('artifacts/X_test_scaled.csv')
y_test = pd.read_csv('artifacts/y_test.csv').squeeze()

results = {}

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_proba)
    }
    results[name] = metrics
    print(f"\n{'='*50}\n{name}\n{'='*50}")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return y_pred, y_proba

# ============================================================
# 1. BASELINE: Logistic Regression (interpretability baseline)
# ============================================================
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)
lr_pred, lr_proba = evaluate_model('Logistic Regression', log_reg, X_test, y_test)
joblib.dump(log_reg, 'models/logistic_regression.pkl')

# ============================================================
# 2. ADVANCED: Random Forest Classifier
# ============================================================
rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
rf_pred, rf_proba = evaluate_model('Random Forest', rf, X_test, y_test)
joblib.dump(rf, 'models/random_forest.pkl')

# ============================================================
# 3. ADVANCED: XGBoost
# ============================================================
xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                     eval_metric='logloss', random_state=42)
xgb.fit(X_train, y_train)
xgb_pred, xgb_proba = evaluate_model('XGBoost', xgb, X_test, y_test)
joblib.dump(xgb, 'models/xgboost.pkl')

# ============================================================
# COMPARISON TABLE
# ============================================================
results_df = pd.DataFrame(results).T
results_df = results_df.round(4)
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)
print(results_df)
results_df.to_csv('artifacts/model_comparison.csv')

# Best model by ROC-AUC (attrition detection is priority, F1 also matters)
best_model_name = results_df['ROC-AUC'].idxmax()
print(f"\nBest model (by ROC-AUC): {best_model_name}")

# ============================================================
# ROC Curve comparison plot
# ============================================================
plt.figure(figsize=(7,6))
for name, model, proba in [('Logistic Regression', log_reg, lr_proba),
                             ('Random Forest', rf, rf_proba),
                             ('XGBoost', xgb, xgb_proba)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = results[name]['ROC-AUC']
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
plt.plot([0,1],[0,1],'k--', alpha=0.3)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('eda_plots/09_roc_comparison.png', dpi=150)
plt.close()

# Model comparison bar chart
plt.figure(figsize=(10,6))
results_df[['Accuracy','Precision','Recall','F1-Score','ROC-AUC']].plot(kind='bar', figsize=(10,6))
plt.title('Model Performance Comparison')
plt.ylabel('Score')
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('eda_plots/10_model_comparison.png', dpi=150)
plt.close()

print("\nAll models saved to models/ folder. Comparison plots saved.")
