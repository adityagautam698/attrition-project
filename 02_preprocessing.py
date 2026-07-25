"""
Step 2: Feature Engineering + Data Preprocessing
Machine Learning-Based Employee Attrition Prediction and Risk Scoring System
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import os

os.makedirs('artifacts', exist_ok=True)

df = pd.read_csv('Palo_Alto_Networks.csv')

# ============================================================
# FEATURE ENGINEERING (as per project spec)
# ============================================================

# 1. Income-to-experience ratio
df['IncomeToExperienceRatio'] = df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)

# 2. Promotion delay indicator (years since last promotion relative to tenure)
df['PromotionDelayRatio'] = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)

# 3. Engagement composite score (avg of satisfaction-related fields)
df['EngagementScore'] = df[['JobSatisfaction', 'EnvironmentSatisfaction',
                             'RelationshipSatisfaction', 'JobInvolvement']].mean(axis=1)

# 4. Workload stress flag (OverTime=Yes AND WorkLifeBalance low)
df['WorkloadStressFlag'] = ((df['OverTime'] == 'Yes') & (df['WorkLifeBalance'] <= 2)).astype(int)

print("New engineered features added:")
print(df[['IncomeToExperienceRatio', 'PromotionDelayRatio',
          'EngagementScore', 'WorkloadStressFlag']].describe())

# ============================================================
# ENCODING CATEGORICAL VARIABLES
# ============================================================
cat_cols = ['BusinessTravel', 'Department', 'EducationField',
            'Gender', 'JobRole', 'MaritalStatus', 'OverTime']

label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

joblib.dump(label_encoders, 'artifacts/label_encoders.pkl')

# ============================================================
# TRAIN-TEST SPLIT (stratified, BEFORE scaling/SMOTE to avoid leakage)
# ============================================================
X = df.drop('Attrition', axis=1)
y = df['Attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")
print(f"Train attrition rate: {y_train.mean()*100:.1f}%")
print(f"Test attrition rate: {y_test.mean()*100:.1f}%")

# ============================================================
# SCALE NUMERICAL FEATURES
# ============================================================
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

joblib.dump(scaler, 'artifacts/scaler.pkl')

# ============================================================
# HANDLE CLASS IMBALANCE (SMOTE on training data only)
# ============================================================
print(f"\nBefore SMOTE - class distribution: {y_train.value_counts().to_dict()}")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
print(f"After SMOTE - class distribution: {y_train_res.value_counts().to_dict()}")

# Save all processed splits
X_train_res.to_csv('artifacts/X_train_resampled.csv', index=False)
y_train_res.to_csv('artifacts/y_train_resampled.csv', index=False)
X_test_scaled.to_csv('artifacts/X_test_scaled.csv', index=False)
y_test.to_csv('artifacts/y_test.csv', index=False)

# Also save unscaled versions (for tree models that don't need scaling, and for reference)
X_train.to_csv('artifacts/X_train_raw.csv', index=False)
X_test.to_csv('artifacts/X_test_raw.csv', index=False)

# Save the full engineered dataframe (for EDA/reference)
df.to_csv('artifacts/engineered_dataset.csv', index=False)

print("\nPreprocessing complete. Artifacts saved to artifacts/ folder:")
print(os.listdir('artifacts'))
