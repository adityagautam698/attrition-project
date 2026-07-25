# Employee Attrition Prediction & Risk Scoring System — Palo Alto Networks

## Run order
1. `python3 01_eda.py` - Exploratory analysis, generates plots in eda_plots/
2. `python3 02_preprocessing.py` - Feature engineering, encoding, scaling, SMOTE
3. `python3 03_model_training.py` - Trains Logistic Regression, Random Forest, XGBoost
4. `python3 04_risk_scoring_explainability.py` - Risk scores + SHAP explainability
5. `streamlit run app.py` - Launch the interactive dashboard

## Deliverables
- `Research_Paper_Attrition_PaloAlto.docx` - Full research paper (EDA, methodology, results, recommendations)
- `Executive_Summary_Attrition_PaloAlto.docx` - Short summary for leadership/stakeholders
- `app.py` - Streamlit dashboard (4 modules: Risk Dashboard, Employee Profile, Department View, Explainability)
- `models/` - Trained model files (.pkl)
- `artifacts/` - Preprocessed data, encoders, scaler, risk scores, feature importances

## Best model
XGBoost selected as primary scoring model (87.4% accuracy, 70.8% precision).
Logistic Regression kept as interpretable baseline (best Recall: 76.6%, ROC-AUC: 0.811).
