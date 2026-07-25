"""
Streamlit Web Application
Machine Learning-Based Employee Attrition Prediction and Risk Scoring System
Palo Alto Networks
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import shap

st.set_page_config(page_title="Attrition Risk Intelligence | Palo Alto Networks",
                    layout="wide", page_icon="🛡️")

# ---------------- Theme / CSS ----------------
st.markdown("""
<style>
    .main { background-color: #0F1116; }
    .stMetric { background-color: #1A1D24; padding: 15px; border-radius: 8px; border: 1px solid #2A2D35; }
    h1, h2, h3 { color: #E8E8E8; }
    .risk-high { color: #E63946; font-weight: bold; }
    .risk-medium { color: #F4A261; font-weight: bold; }
    .risk-low { color: #2A9D8F; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ---------------- Load data & model ----------------
@st.cache_data
def load_data():
    risk_df = pd.read_csv('artifacts/employee_risk_scores.csv')
    importances = pd.read_csv('artifacts/feature_importance.csv', index_col=0).squeeze()
    return risk_df, importances

@st.cache_resource
def load_model():
    model = joblib.load('models/xgboost.pkl')
    label_encoders = joblib.load('artifacts/label_encoders.pkl')
    scaler = joblib.load('artifacts/scaler.pkl')
    return model, label_encoders, scaler

risk_df, importances = load_data()
model, label_encoders, scaler = load_model()

dept_map = {0: 'Human Resources', 1: 'Research & Development', 2: 'Sales'}
jobrole_map = {0: 'Healthcare Representative', 1: 'Human Resources', 2: 'Laboratory Technician',
               3: 'Manager', 4: 'Manufacturing Director', 5: 'Research Director',
               6: 'Research Scientist', 7: 'Sales Executive', 8: 'Sales Representative'}
overtime_map = {0: 'No', 1: 'Yes'}

risk_df['DepartmentName'] = risk_df['Department'].map(dept_map)
if 'JobRole' in risk_df.columns:
    risk_df['JobRole'] = risk_df['JobRole'].map(jobrole_map)
if 'OverTime' in risk_df.columns:
    risk_df['OverTime'] = risk_df['OverTime'].map(overtime_map)

# ---------------- Sidebar filters ----------------
st.sidebar.title("🛡️ Filters")
st.sidebar.markdown("---")

dept_options = ['All'] + sorted(risk_df['DepartmentName'].dropna().unique().tolist())
selected_dept = st.sidebar.selectbox("Department", dept_options)

risk_threshold = st.sidebar.slider("Minimum Attrition Probability", 0.0, 1.0, 0.0, 0.05)

emp_ids = ['All'] + risk_df.index.astype(str).tolist()
selected_emp = st.sidebar.selectbox("Employee ID selector", emp_ids)

# Apply filters
filtered = risk_df.copy()
if selected_dept != 'All':
    filtered = filtered[filtered['DepartmentName'] == selected_dept]
filtered = filtered[filtered['AttritionProbability'] >= risk_threshold]

# ---------------- Header ----------------
st.title("🛡️ Employee Attrition Risk Intelligence Dashboard")
st.caption("Machine Learning-Based Employee Attrition Prediction and Risk Scoring System — Palo Alto Networks")
st.markdown("---")

# ============================================================
# TAB LAYOUT
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Attrition Risk Dashboard", "👤 Employee Risk Profile",
    "🏢 Department-Level Risk View", "🔍 Explainability Panel"
])

# ---------------- TAB 1: Overview Dashboard ----------------
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    total = len(filtered)
    high_risk = (filtered['RiskCategory'] == 'High Risk').sum()
    med_risk = (filtered['RiskCategory'] == 'Medium Risk').sum()
    low_risk = (filtered['RiskCategory'] == 'Low Risk').sum()

    col1.metric("Total Employees (filtered)", total)
    col2.metric("🔴 High Risk", high_risk, f"{high_risk/total*100:.1f}%" if total else "0%")
    col3.metric("🟠 Medium Risk", med_risk, f"{med_risk/total*100:.1f}%" if total else "0%")
    col4.metric("🟢 Low Risk", low_risk, f"{low_risk/total*100:.1f}%" if total else "0%")

    st.markdown("### Overall Risk Distribution")
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.pie(filtered, names='RiskCategory', hole=0.5,
                      color='RiskCategory',
                      color_discrete_map={'Low Risk': '#2A9D8F', 'Medium Risk': '#F4A261', 'High Risk': '#E63946'})
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white')
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = px.histogram(filtered, x='AttritionProbability', nbins=25,
                             color_discrete_sequence=['#457B9D'])
        fig2.update_layout(title="Attrition Probability Distribution",
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### High-Risk Employee Counts by Department")
    dept_risk = filtered[filtered['RiskCategory']=='High Risk'].groupby('DepartmentName').size().reset_index(name='Count')
    if not dept_risk.empty:
        fig3 = px.bar(dept_risk, x='DepartmentName', y='Count', color='Count', color_continuous_scale='Reds')
        fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No high-risk employees in current filter selection.")

# ---------------- TAB 2: Employee Risk Profile ----------------
with tab2:
    st.markdown("### Individual Employee Risk Profile")
    if selected_emp != 'All':
        emp_row = risk_df.loc[int(selected_emp)]
        c1, c2, c3 = st.columns(3)
        c1.metric("Attrition Probability", f"{emp_row['AttritionProbability']*100:.1f}%")
        risk_class = {'High Risk':'risk-high','Medium Risk':'risk-medium','Low Risk':'risk-low'}[emp_row['RiskCategory']]
        c2.markdown(f"**Risk Category:** <span class='{risk_class}'>{emp_row['RiskCategory']}</span>", unsafe_allow_html=True)
        c3.metric("Department", emp_row.get('DepartmentName', 'N/A'))

        st.markdown("#### Key Contributing Factors (Feature Importance based)")
        top_feats = importances.head(8)
        fig4 = px.bar(x=top_feats.values, y=top_feats.index, orientation='h', color=top_feats.values,
                       color_continuous_scale='Oranges')
        fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white',
                            yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig4, use_container_width=True)

        st.markdown("#### Employee Data")
        st.dataframe(emp_row.to_frame().T, use_container_width=True)
    else:
        st.info("👈 Select an Employee ID from the sidebar to view their detailed risk profile.")
        st.dataframe(filtered[['DepartmentName','AttritionProbability','RiskCategory']].sort_values(
            'AttritionProbability', ascending=False).head(20), use_container_width=True)

# ---------------- TAB 3: Department-Level Risk ----------------
with tab3:
    st.markdown("### Aggregated Risk by Department & Role")
    dept_summary = risk_df.groupby('DepartmentName').agg(
        AvgAttritionProb=('AttritionProbability', 'mean'),
        HighRiskCount=('RiskCategory', lambda x: (x=='High Risk').sum()),
        TotalEmployees=('AttritionProbability', 'count')
    ).reset_index()
    dept_summary['AvgAttritionProb'] = (dept_summary['AvgAttritionProb']*100).round(1)

    fig5 = px.bar(dept_summary, x='DepartmentName', y='AvgAttritionProb',
                   color='AvgAttritionProb', color_continuous_scale='Reds',
                   labels={'AvgAttritionProb':'Avg Attrition Probability (%)'})
    fig5.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
    st.plotly_chart(fig5, use_container_width=True)

    st.dataframe(dept_summary, use_container_width=True)

    if 'JobRole' in risk_df.columns:
        st.markdown("### Risk by Job Role")
        role_summary = risk_df.groupby('JobRole').agg(
            AvgAttritionProb=('AttritionProbability','mean'),
            Count=('AttritionProbability','count')
        ).reset_index().sort_values('AvgAttritionProb', ascending=False)
        role_summary['AvgAttritionProb'] = (role_summary['AvgAttritionProb']*100).round(1)
        st.dataframe(role_summary, use_container_width=True)

# ---------------- TAB 4: Explainability Panel ----------------
with tab4:
    st.markdown("### Global Feature Importance")
    top15 = importances.head(15)
    fig6 = px.bar(x=top15.values, y=top15.index, orientation='h', color=top15.values,
                   color_continuous_scale='Blues')
    fig6.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white',
                        yaxis={'categoryorder':'total ascending'}, height=500)
    st.plotly_chart(fig6, use_container_width=True)

    st.markdown("### What-If Scenario Exploration")
    st.caption("Adjust key factors to see how attrition risk probability changes for a hypothetical employee.")

    colA, colB, colC = st.columns(3)
    with colA:
        overtime_input = st.selectbox("OverTime", ['No', 'Yes'])
        joblevel_input = st.slider("Job Level", 1, 5, 2)
    with colB:
        satisfaction_input = st.slider("Job Satisfaction (1-4)", 1, 4, 2)
        worklife_input = st.slider("Work-Life Balance (1-4)", 1, 4, 2)
    with colC:
        income_input = st.slider("Monthly Income (₹)", 1000, 20000, 5000, step=500)
        years_input = st.slider("Years at Company", 0, 40, 3)

    st.info("💡 This is an illustrative simulation using the top model drivers (OverTime, JobLevel, "
            "JobSatisfaction, WorkLifeBalance, Income, Tenure) — a simplified proxy since full feature "
            "reconstruction requires all 34 model inputs.")

    # Simple illustrative risk proxy based on known top drivers (not the literal model call,
    # since the full model needs all encoded features — this gives directional intuition)
    base_risk = 0.16
    risk_adj = base_risk
    risk_adj += 0.15 if overtime_input == 'Yes' else -0.05
    risk_adj += (2 - satisfaction_input) * 0.05
    risk_adj += (2 - worklife_input) * 0.04
    risk_adj += max(0, (3 - joblevel_input)) * 0.03
    risk_adj -= min(years_input, 10) * 0.01
    risk_adj -= max(0, (income_input - 5000)/5000) * 0.05
    risk_adj = float(np.clip(risk_adj, 0.02, 0.98))

    st.metric("Estimated Attrition Risk", f"{risk_adj*100:.1f}%",
              delta=f"{(risk_adj-base_risk)*100:+.1f}% vs baseline")

st.markdown("---")
st.caption("Built for Palo Alto Networks HR Analytics | Model: XGBoost | Data Science Fellowship Project")
