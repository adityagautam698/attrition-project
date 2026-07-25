"""
Step 1: Exploratory Data Analysis (EDA)
Machine Learning-Based Employee Attrition Prediction and Risk Scoring System
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('eda_plots', exist_ok=True)
sns.set_style('whitegrid')

df = pd.read_csv('Palo_Alto_Networks.csv')

print("="*60)
print("DATASET OVERVIEW")
print("="*60)
print(f"Shape: {df.shape}")
print(f"\nAttrition distribution:\n{df['Attrition'].value_counts()}")
print(f"\nAttrition rate: {df['Attrition'].mean()*100:.2f}%")

# ---- 1. Overall Attrition Distribution ----
plt.figure(figsize=(6,5))
df['Attrition'].map({0:'Stayed', 1:'Left'}).value_counts().plot(
    kind='bar', color=['#2E86AB', '#E63946'])
plt.title('Overall Attrition Distribution')
plt.xlabel('Status')
plt.ylabel('Number of Employees')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_plots/01_attrition_distribution.png', dpi=150)
plt.close()

# ---- 2. Attrition by Department ----
plt.figure(figsize=(8,5))
dept_attr = df.groupby('Department')['Attrition'].mean().sort_values(ascending=False)*100
dept_attr.plot(kind='bar', color='#F4A261')
plt.title('Attrition Rate by Department')
plt.ylabel('Attrition Rate (%)')
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig('eda_plots/02_attrition_by_department.png', dpi=150)
plt.close()

# ---- 3. Attrition by OverTime ----
plt.figure(figsize=(6,5))
ot_attr = df.groupby('OverTime')['Attrition'].mean().sort_values(ascending=False)*100
ot_attr.plot(kind='bar', color='#E76F51')
plt.title('Attrition Rate by OverTime')
plt.ylabel('Attrition Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_plots/03_attrition_by_overtime.png', dpi=150)
plt.close()

# ---- 4. Attrition by Job Satisfaction ----
plt.figure(figsize=(6,5))
js_attr = df.groupby('JobSatisfaction')['Attrition'].mean()*100
js_attr.plot(kind='bar', color='#2A9D8F')
plt.title('Attrition Rate by Job Satisfaction (1=Low, 4=High)')
plt.ylabel('Attrition Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('eda_plots/04_attrition_by_jobsatisfaction.png', dpi=150)
plt.close()

# ---- 5. Age Distribution by Attrition ----
plt.figure(figsize=(7,5))
sns.histplot(data=df, x='Age', hue='Attrition', multiple='stack',
             palette=['#2E86AB','#E63946'], bins=20)
plt.title('Age Distribution by Attrition Status')
plt.tight_layout()
plt.savefig('eda_plots/05_age_distribution.png', dpi=150)
plt.close()

# ---- 6. Monthly Income by Attrition ----
plt.figure(figsize=(6,5))
sns.boxplot(data=df, x='Attrition', y='MonthlyIncome', palette=['#2E86AB','#E63946'])
plt.xticks([0,1], ['Stayed','Left'])
plt.title('Monthly Income vs Attrition')
plt.tight_layout()
plt.savefig('eda_plots/06_income_vs_attrition.png', dpi=150)
plt.close()

# ---- 7. YearsAtCompany by Attrition ----
plt.figure(figsize=(6,5))
sns.boxplot(data=df, x='Attrition', y='YearsAtCompany', palette=['#2E86AB','#E63946'])
plt.xticks([0,1], ['Stayed','Left'])
plt.title('Years at Company vs Attrition')
plt.tight_layout()
plt.savefig('eda_plots/07_yearsatcompany_vs_attrition.png', dpi=150)
plt.close()

# ---- 8. Correlation heatmap (numeric features) ----
plt.figure(figsize=(14,12))
num_df = df.select_dtypes(include=['int64','float64'])
corr = num_df.corr()
sns.heatmap(corr, cmap='coolwarm', center=0, annot=False)
plt.title('Correlation Heatmap - Numeric Features')
plt.tight_layout()
plt.savefig('eda_plots/08_correlation_heatmap.png', dpi=150)
plt.close()

# ---- Key insights summary ----
print("\n" + "="*60)
print("KEY EDA INSIGHTS")
print("="*60)
print(f"1. Department attrition rates:\n{dept_attr.round(1)}")
print(f"\n2. OverTime attrition rates:\n{ot_attr.round(1)}")
print(f"\n3. Job Satisfaction attrition rates:\n{js_attr.round(1)}")
print(f"\n4. Avg income - Stayed: {df[df.Attrition==0].MonthlyIncome.mean():.0f}, "
      f"Left: {df[df.Attrition==1].MonthlyIncome.mean():.0f}")
print(f"\n5. Avg tenure - Stayed: {df[df.Attrition==0].YearsAtCompany.mean():.1f} yrs, "
      f"Left: {df[df.Attrition==1].YearsAtCompany.mean():.1f} yrs")

print("\nAll plots saved to eda_plots/ folder.")
