"""
Step 5 & 6: Risk Scoring Framework + Model Explainability
"""
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

os.makedirs('eda_plots', exist_ok=True)

# Load data and best model (XGBoost - best precision & accuracy, production choice)
X_train = pd.read_csv('artifacts/X_train_resampled.csv')
X_test = pd.read_csv('artifacts/X_test_scaled.csv')
X_test_raw = pd.read_csv('artifacts/X_test_raw.csv')
y_test = pd.read_csv('artifacts/y_test.csv').squeeze()

model = joblib.load('models/xgboost.pkl')

# ============================================================
# RISK SCORING FRAMEWORK
# ============================================================
probs = model.predict_proba(X_test)[:, 1]

def risk_category(p):
    if p < 0.30:
        return 'Low Risk'
    elif p < 0.60:
        return 'Medium Risk'
    else:
        return 'High Risk'

risk_df = X_test_raw.copy()
risk_df['AttritionProbability'] = probs
risk_df['RiskCategory'] = risk_df['AttritionProbability'].apply(risk_category)
risk_df['ActualAttrition'] = y_test.values

print("="*60)
print("RISK SCORING SUMMARY")
print("="*60)
print(risk_df['RiskCategory'].value_counts())
print(f"\nHigh-risk employees: {(risk_df['RiskCategory']=='High Risk').sum()} "
      f"({(risk_df['RiskCategory']=='High Risk').mean()*100:.1f}%)")

risk_df.to_csv('artifacts/employee_risk_scores.csv', index=False)

# Risk distribution plot
plt.figure(figsize=(6,5))
risk_df['RiskCategory'].value_counts().reindex(['Low Risk','Medium Risk','High Risk']).plot(
    kind='bar', color=['#2A9D8F','#F4A261','#E63946'])
plt.title('Employee Risk Category Distribution')
plt.ylabel('Number of Employees')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_plots/11_risk_distribution.png', dpi=150)
plt.close()

# ============================================================
# MODEL EXPLAINABILITY
# ============================================================

# 1. Feature Importance (built-in)
importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nTop 10 Important Features:")
print(importances.head(10))

plt.figure(figsize=(9,7))
importances.head(15).sort_values().plot(kind='barh', color='#264653')
plt.title('Top 15 Feature Importances (XGBoost)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('eda_plots/12_feature_importance.png', dpi=150)
plt.close()

# 2. SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

plt.figure()
shap.summary_plot(shap_values, X_test, show=False, max_display=15)
plt.tight_layout()
plt.savefig('eda_plots/13_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. Individual-level reason codes for top 5 high-risk employees
top_risk = risk_df.sort_values('AttritionProbability', ascending=False).head(5)
print("\n" + "="*60)
print("TOP 5 HIGH-RISK EMPLOYEES - REASON CODES")
print("="*60)

reason_codes = []
for idx in top_risk.index:
    row_pos = X_test_raw.index.get_loc(idx)
    shap_row = shap_values[row_pos]
    top_factors = pd.Series(shap_row, index=X_train.columns).sort_values(ascending=False).head(3)
    reasons = ", ".join([f"{feat} (impact: {val:+.3f})" for feat, val in top_factors.items()])
    reason_codes.append(reasons)
    print(f"Employee idx {idx} | Prob: {top_risk.loc[idx,'AttritionProbability']:.2f} | Top drivers: {reasons}")

top_risk = top_risk.copy()
top_risk['ReasonCodes'] = reason_codes
top_risk.to_csv('artifacts/top_high_risk_employees.csv', index=False)

importances.to_csv('artifacts/feature_importance.csv')

print("\nRisk scoring + explainability artifacts saved.")
