"""
MediMind AI - Professional Medical Dashboard
- Modern, clean UI with improved aesthetics
- Displays patient clinical data and mortality prediction
- Uses SHAP for explainable AI (showing only positive impact values)
- Professional medical-grade design
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.graph_objects as go

# =======================
# PAGE CONFIG
# =======================
st.set_page_config(
    page_title="MediMind AI",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Enhanced Professional Medical Theme CSS
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        /* Clean professional background */
        .main {
            background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
            color: #0f172a;
            font-family: 'Inter', sans-serif;
        }
        
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
            max-width: 1400px;
        }
        
        /* Modern containers with better shadows */
        div[data-testid="stContainer"] {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.8);
            border-radius: 20px;
            box-shadow: 
                0 8px 32px rgba(0, 0, 0, 0.08),
                0 4px 16px rgba(0, 0, 0, 0.04),
                inset 0 1px 0 rgba(255, 255, 255, 0.8);
            padding: 28px;
            margin-bottom: 24px;
        }
        
        /* Improved metric cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.9) 0%, rgba(248, 250, 252, 0.9) 100%);
            padding: 20px;
            border-radius: 16px;
            border: 1px solid rgba(226, 232, 240, 0.6);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter: blur(8px);
        }
        
        div[data-testid="stMetric"]:hover {
            transform: translateY(-4px);
            box-shadow: 
                0 12px 24px rgba(14, 165, 233, 0.15),
                0 6px 12px rgba(14, 165, 233, 0.1);
            border-color: rgba(14, 165, 233, 0.3);
        }
        
        div[data-testid="stMetricValue"] {
            font-size: 28px;
            font-weight: 800;
            color: #0c4a6e;
            font-family: 'Inter', sans-serif;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
        }
        
        div[data-testid="stMetricLabel"] {
            color: #64748b;
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1.2px;
            margin-bottom: 6px;
        }
        
        div[data-testid="stMetricDelta"] {
            font-size: 12px;
            font-weight: 700;
        }
        
        /* Beautiful headers */
        h1 {
            color: #0f172a !important;
            font-size: 2.8rem !important;
            font-weight: 800 !important;
            margin-bottom: 0.5rem !important;
            letter-spacing: -0.5px !important;
            font-family: 'Inter', sans-serif !important;
            text-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        }
        
        h2 {
            color: #1e40af !important;
            font-weight: 700 !important;
            font-size: 1.6rem !important;
            font-family: 'Inter', sans-serif !important;
            margin-bottom: 1rem !important;
        }
        
        h3 {
            color: #1e293b !important;
            font-weight: 700 !important;
            font-size: 1.3rem !important;
            font-family: 'Inter', sans-serif !important;
        }
        
        /* Modern selectbox */
        div[data-baseweb="select"] {
            background: rgba(255, 255, 255, 0.9);
            border-radius: 12px;
            border: 2px solid #e2e8f0;
            font-family: 'Inter', sans-serif;
            transition: all 0.3s ease;
        }
        
        div[data-baseweb="select"]:hover {
            border-color: #0ea5e9;
            box-shadow: 0 0 0 3px rgba(14, 165, 233, 0.1);
        }
        
        /* Professional buttons */
        .stButton > button {
            background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 14px 36px;
            font-weight: 700;
            font-size: 14px;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 
                0 4px 12px rgba(14, 165, 233, 0.3),
                0 2px 6px rgba(14, 165, 233, 0.2);
            font-family: 'Inter', sans-serif;
            position: relative;
            overflow: hidden;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 
                0 8px 24px rgba(14, 165, 233, 0.4),
                0 4px 12px rgba(14, 165, 233, 0.3);
        }
        
        .stButton > button:active {
            transform: translateY(0);
        }
        
        /* Enhanced status badges */
        .status-badge {
            display: inline-block;
            padding: 10px 20px;
            border-radius: 10px;
            font-weight: 700;
            font-size: 12px;
            margin: 4px 6px;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            font-family: 'Inter', sans-serif;
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        }
        
        .badge-yes {
            background: linear-gradient(135deg, rgba(254, 226, 226, 0.9) 0%, rgba(254, 202, 202, 0.9) 100%);
            color: #991b1b;
            border: 1px solid rgba(252, 165, 165, 0.5);
        }
        
        .badge-no {
            background: linear-gradient(135deg, rgba(220, 252, 231, 0.9) 0%, rgba(187, 247, 208, 0.9) 100%);
            color: #14532d;
            border: 1px solid rgba(134, 239, 172, 0.5);
        }
        
        /* Modern info cards */
        .info-card {
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.95) 0%, rgba(248, 250, 252, 0.95) 100%);
            padding: 28px;
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.8);
            box-shadow: 
                0 8px 32px rgba(0, 0, 0, 0.08),
                0 4px 16px rgba(0, 0, 0, 0.04);
            backdrop-filter: blur(12px);
        }
        
        .risk-card-low {
            background: linear-gradient(135deg, rgba(240, 253, 244, 0.95) 0%, rgba(220, 252, 231, 0.95) 100%);
            border-left: 6px solid #22c55e;
        }
        
        .risk-card-moderate {
            background: linear-gradient(135deg, rgba(255, 251, 235, 0.95) 0%, rgba(254, 243, 199, 0.95) 100%);
            border-left: 6px solid #f59e0b;
        }
        
        .risk-card-high {
            background: linear-gradient(135deg, rgba(254, 242, 242, 0.95) 0%, rgba(254, 226, 226, 0.95) 100%);
            border-left: 6px solid #ef4444;
        }
        
        /* Expander styling */
        div[data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid rgba(226, 232, 240, 0.6);
            border-radius: 16px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
            backdrop-filter: blur(8px);
        }
        
        /* Improved divider */
        hr {
            border: none;
            height: 2px;
            background: linear-gradient(90deg, transparent, rgba(203, 213, 225, 0.6), transparent);
            margin: 32px 0;
        }
        
        /* Beautiful tagline box */
        .tagline-box {
            background: linear-gradient(135deg, rgba(219, 234, 254, 0.8) 0%, rgba(191, 219, 254, 0.8) 100%);
            padding: 20px 28px;
            border-radius: 16px;
            border-left: 6px solid #2563eb;
            margin-bottom: 24px;
            box-shadow: 0 4px 16px rgba(37, 99, 235, 0.12);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.6);
        }
        
        /* Clean scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: rgba(241, 245, 249, 0.8);
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #cbd5e1 0%, #94a3b8 100%);
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #94a3b8 0%, #64748b 100%);
        }
        
        /* Info box styling */
        .info-box {
            background: linear-gradient(135deg, rgba(239, 246, 255, 0.9) 0%, rgba(219, 234, 254, 0.9) 100%);
            padding: 16px 20px;
            border-radius: 12px;
            border-left: 4px solid #3b82f6;
            margin-top: 8px;
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.6);
        }
        
        /* Custom container borders */
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 20px;
        }
        
        /* Enhanced dataframes */
        .dataframe {
            border-radius: 12px !important;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06) !important;
        }
        
        /* Loading spinner enhancement */
        .stSpinner > div {
            border-color: #0ea5e9 transparent transparent transparent !important;
        }
        
        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.7);
            border-radius: 12px 12px 0 0;
            padding: 12px 24px;
            font-weight: 600;
            border: 1px solid rgba(226, 232, 240, 0.6);
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%) !important;
            color: white !important;
        }
    </style>
""", unsafe_allow_html=True)

# =======================
# LOAD MODEL AND DATA
# =======================
@st.cache_resource
def load_model_and_data():
    """Load the classification model and the raw test data."""
    clf = joblib.load("models/model.joblib")
    raw_df = pd.read_csv("data/raw_test.csv")
    if "patient_id" not in raw_df.columns:
        raw_df["patient_id"] = range(1, len(raw_df) + 1)
    return clf, raw_df

clf, raw_df = load_model_and_data()

# =======================
# PAGE HEADER
# =======================
col_header1, col_header2, col_header3 = st.columns([2, 3, 1])
with col_header2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.title("🧠 MediMind AI")
    st.markdown("""
        <div class='tagline-box' style='text-align: center;'>
            <p style='margin: 0; color: #1e40af; font-size: 18px; font-weight: 700; font-family: Inter; letter-spacing: -0.2px;'>
                🎯 Predict • 🛡️ Prevent • 💫 Personalize
            </p>
        </div>
    """, unsafe_allow_html=True)

# Patient selection with improved layout
with st.container():
    col_select, col_info = st.columns([2, 1])
    with col_select:
        patient_ids = raw_df["patient_id"].astype(str).unique().tolist()
        selected_id = st.selectbox("🔍 **Select Patient ID:**", patient_ids, help="Choose a patient to analyze")
        patient_row = raw_df[raw_df["patient_id"].astype(str) == selected_id]

    with col_info:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
            <div class='info-box'>
                <p style='margin: 0; color: #1e40af; font-size: 14px; font-weight: 700;'>
                    📊 Clinical Decision Support
                </p>
                <p style='margin: 4px 0 0 0; color: #64748b; font-size: 12px; font-weight: 500;'>
                    AI-powered mortality risk assessment
                </p>
            </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =======================
# DISPLAY PATIENT DATA
# =======================
with st.container():
    st.markdown("### 🩺 Patient Clinical Profile")
    
    # Main metrics in a beautiful grid
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        age_val = int(patient_row['age'].iloc[0])
        st.metric("Age", f"{age_val} years", 
                 delta="Senior" if age_val > 65 else "Adult" if age_val > 18 else "Youth")
    
    with col2:
        bmi_val = patient_row['bmi'].iloc[0]
        bmi_status = "Normal" if 18.5 <= bmi_val <= 24.9 else "High" if bmi_val > 24.9 else "Low"
        bmi_color = "#22c55e" if 18.5 <= bmi_val <= 24.9 else "#f59e0b" if bmi_val > 24.9 else "#ef4444"
        st.metric("BMI", f"{bmi_val:.1f}", delta=bmi_status, 
                 delta_color="normal" if 18.5 <= bmi_val <= 24.9 else "inverse")
    
    with col3:
        bp_sys = int(patient_row['systolic_bp'].iloc[0])
        bp_dia = int(patient_row['diastolic_bp'].iloc[0])
        bp_status = "Normal" if 90 <= bp_sys <= 120 and 60 <= bp_dia <= 80 else "Elevated"
        st.metric("Blood Pressure", f"{bp_sys}/{bp_dia}", delta=bp_status)
    
    with col4:
        glucose_val = patient_row['glucose'].iloc[0]
        glucose_status = "Normal" if glucose_val < 140 else "High"
        st.metric("Glucose", f"{glucose_val:.1f} mg/dL", delta=glucose_status,
                 delta_color="normal" if glucose_val < 140 else "inverse")

    # Second row of metrics
    col5, col6, col7, col8 = st.columns(4)
    
    with col5:
        chol_val = patient_row['cholesterol'].iloc[0]
        chol_status = "Normal" if chol_val < 200 else "High"
        st.metric("Cholesterol", f"{chol_val:.1f} mg/dL", delta=chol_status,
                 delta_color="normal" if chol_val < 200 else "inverse")
    
    with col6:
        creat_val = patient_row['creatinine'].iloc[0]
        creat_status = "Normal" if creat_val < 1.2 else "Elevated"
        st.metric("Creatinine", f"{creat_val:.2f} mg/dL", delta=creat_status,
                 delta_color="normal" if creat_val < 1.2 else "inverse")
    
    with col7:
        sex_val = "Male" if patient_row['sex'].iloc[0] == 1 else "Female"
        st.metric("Sex", sex_val)
    
    with col8:
        diag_code = patient_row['diagnosis_code'].iloc[0] if 'diagnosis_code' in patient_row.columns else "N/A"
        st.metric("Diagnosis Code", str(diag_code))
    
    # Enhanced condition badges with better styling
    st.markdown("<br>", unsafe_allow_html=True)
    diabetes_status = "Yes" if patient_row["diabetes"].iloc[0] == 1 else "No"
    hypertension_status = "Yes" if patient_row["hypertension"].iloc[0] == 1 else "No"
    
    diabetes_class = "badge-yes" if diabetes_status == "Yes" else "badge-no"
    hypertension_class = "badge-yes" if hypertension_status == "Yes" else "badge-no"
    
    st.markdown(f"""
    <div style='text-align: center; padding: 20px; background: rgba(248, 250, 252, 0.8); border-radius: 16px; border: 1px solid rgba(226, 232, 240, 0.6); backdrop-filter: blur(8px);'>
        <span style='color: #475569; font-weight: 700; margin-right: 16px; font-size: 14px;'>Medical Conditions:</span>
        <span class='status-badge {diabetes_class}'>🩸 Diabetes: {diabetes_status}</span>
        <span class='status-badge {hypertension_class}'>💓 Hypertension: {hypertension_status}</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =======================
# PREDICTION & RISK VISUALIZATION
# =======================
# ALL features for model prediction
ALL_FEATURES = [
    "age", "sex", "bmi", "systolic_bp", "diastolic_bp",
    "glucose", "cholesterol", "creatinine",
    "diabetes", "hypertension", "diagnosis_code"
]

# Clinical features for SHAP visualization
CLINICAL_FEATURES = [
    "age", "bmi", "systolic_bp", "diastolic_bp",
    "glucose", "cholesterol", "creatinine",
    "diabetes", "hypertension"
]

# Get patient data with ALL features for prediction
X_patient_full = patient_row[ALL_FEATURES].values
pred_proba = clf.predict_proba(X_patient_full)[0][1] * 100
pred_class = clf.predict(X_patient_full)[0]

risk_color = "#22c55e" if pred_proba < 30 else "#f59e0b" if pred_proba < 60 else "#ef4444"
risk_label = "Low Risk" if pred_proba < 30 else "Moderate Risk" if pred_proba < 60 else "High Risk"
risk_icon = "✅" if pred_proba < 30 else "⚠️" if pred_proba < 60 else "🚨"
risk_card_class = "risk-card-low" if pred_proba < 30 else "risk-card-moderate" if pred_proba < 60 else "risk-card-high"

with st.container():
    st.markdown("### 🎯 Mortality Risk Assessment")
    
    colA, colB = st.columns([1.2, 1])

    with colA:
        # Enhanced gauge chart with gradient
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pred_proba,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={
                'text': "<b>MORTALITY RISK SCORE</b>", 
                'font': {'size': 20, 'color': '#0f172a', 'family': 'Inter', 'weight': 'bold'}
            },
            number={
                'suffix': "%", 
                'font': {'size': 48, 'color': risk_color, 'family': 'Inter', 'weight': 'bold'},
                'valueformat': '.1f'
            },
            delta={
                'reference': 50, 
                'increasing': {'color': risk_color},
                'decreasing': {'color': "#22c55e"},
                'font': {'size': 14, 'family': 'Inter'}
            },
            gauge={
                'axis': {
                    'range': [0, 100], 
                    'tickwidth': 2, 
                    'tickcolor': "#64748b",
                    'tickfont': {'size': 12, 'family': 'Inter', 'color': '#64748b'},
                    'tickformat': '.0f'
                },
                'bar': {'color': risk_color, 'thickness': 0.75},
                'bgcolor': "rgba(255, 255, 255, 0.8)",
                'borderwidth': 2,
                'bordercolor': "rgba(226, 232, 240, 0.8)",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(34, 197, 94, 0.3)'},
                    {'range': [30, 60], 'color': 'rgba(245, 158, 11, 0.3)'},
                    {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.3)'}
                ],
                'threshold': {
                    'line': {'color': risk_color, 'width': 4},
                    'thickness': 0.8,
                    'value': pred_proba
                }
            }
        ))
        
        fig.update_layout(
            height=340,
            margin=dict(l=40, r=40, t=80, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#0f172a", 'family': "Inter"}
        )
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='info-card {risk_card_class}' style='height: 320px; display: flex; flex-direction: column; justify-content: center;'>
            <div style='text-align: center; margin-bottom: 8px;'>
                <span style='font-size: 24px; margin-right: 8px;'>{risk_icon}</span>
                <span style='font-size: 24px; font-weight: 800; color: {risk_color}; font-family: Inter;'>{risk_label}</span>
            </div>
            <div style='text-align: center; margin: 20px 0;'>
                <div style='font-size: 42px; font-weight: 900; color: {risk_color}; font-family: Inter; line-height: 1;'>
                    {pred_proba:.1f}%
                </div>
                <div style='color: #64748b; font-size: 14px; margin-top: 8px; font-weight: 600; font-family: Inter;'>
                    Predicted Mortality Probability
                </div>
            </div>
            <div style='padding: 16px; background: rgba(255, 255, 255, 0.6); border-radius: 12px; margin-top: 16px; border: 1px solid rgba(255, 255, 255, 0.4);'>
                <div style='color: #64748b; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 1.2px;'>Clinical Classification</div>
                <div style='font-size: 16px; font-weight: 800; color: {risk_color}; margin-top: 6px; font-family: Inter;'>
                    {'🚨 High Risk Patient' if pred_class == 1 else '✅ Standard Risk Patient'}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =======================
# EXPLAINABILITY (SHAP) - Only Positive Values
# =======================
with st.container():
    st.markdown("### 📊 Clinical Risk Factor Analysis")
    st.markdown("""
        <div style='color: #64748b; font-size: 14px; margin-bottom: 20px; font-weight: 500;'>
            Key clinical factors contributing to increased mortality risk (Positive Impact Values Only)
        </div>
    """, unsafe_allow_html=True)
    
    with st.spinner("🔄 Analyzing clinical factors..."):
        try:
            # Use ALL features for SHAP explainer
            explainer = shap.TreeExplainer(clf, feature_names=ALL_FEATURES)
            explanation = explainer(X_patient_full)

            # For binary classification
            if len(explanation.values.shape) == 3:
                shap_values_full = explanation.values[0, :, 1]
                base_value = explanation.base_values[0, 1]
            else:
                shap_values_full = explanation.values[0, :]
                base_value = explanation.base_values[0]

            # Extract only clinical feature indices
            clinical_indices = [ALL_FEATURES.index(feat) for feat in CLINICAL_FEATURES]
            shap_clinical = shap_values_full[clinical_indices]
            X_clinical = X_patient_full[0, clinical_indices]

            if len(CLINICAL_FEATURES) == len(shap_clinical):
                # Create DataFrame - ONLY POSITIVE VALUES
                shap_df = pd.DataFrame({
                    "Feature": CLINICAL_FEATURES,
                    "SHAP Value": shap_clinical,
                    "Impact": np.abs(shap_clinical),
                    "Feature Value": X_clinical
                })
                
                # Filter only positive SHAP values (risk factors)
                positive_df = shap_df[shap_df["SHAP Value"] > 0].sort_values(by="SHAP Value", ascending=True)
                
                if len(positive_df) > 0:
                    # Take top risk factors
                    top_risk_factors = positive_df.tail(8)
                    
                    # Create beautiful bar chart - only risk factors
                    fig_bar = go.Figure()
                    
                    # Create color gradient based on impact
                    colors = ['#fef2f2', '#fecaca', '#fca5a5', '#f87171', '#ef4444', '#dc2626', '#b91c1c', '#991b1b']
                    
                    fig_bar.add_trace(go.Bar(
                        y=top_risk_factors["Feature"],
                        x=top_risk_factors["SHAP Value"],
                        orientation='h',
                        marker=dict(
                            color=colors[:len(top_risk_factors)],
                            line=dict(color='#dc2626', width=1),
                        ),
                        text=[f"+{val:.3f}" for val in top_risk_factors["SHAP Value"]],
                        textposition='outside',
                        textfont=dict(size=12, color='#0f172a', family='Inter', weight=600),
                        hovertemplate='<b>%{y}</b><br>Risk Impact: +%{x:.4f}<br>Patient Value: %{customdata:.2f}<extra></extra>',
                        customdata=top_risk_factors["Feature Value"]
                    ))
                    
                    fig_bar.update_layout(
                        title={
                            'text': "🔴 Risk Factors Contributing to Higher Mortality",
                            'font': {'size': 18, 'color': '#0f172a', 'family': 'Inter', 'weight': 700},
                            'x': 0.5,
                            'xanchor': 'center',
                            'y': 0.95
                        },
                        xaxis_title="Risk Impact (SHAP Value)",
                        yaxis_title="",
                        height=400,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(255, 255, 255, 0.8)",
                        font=dict(family="Inter", size=12, color="#0f172a"),
                        xaxis=dict(
                            showgrid=True,
                            gridcolor='rgba(226, 232, 240, 0.6)',
                            zeroline=False,
                            title_font=dict(size=13, weight=600)
                        ),
                        yaxis=dict(
                            showgrid=False,
                            tickfont=dict(size=13, weight=600),
                            categoryorder='total ascending'
                        ),
                        margin=dict(l=20, r=20, t=80, b=60),
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig_bar, use_container_width=True)
                    
                    # Professional interpretation guide
                    st.markdown("""
                    <div style='background: rgba(254, 242, 242, 0.8); padding: 20px; border-radius: 16px; border-left: 6px solid #ef4444; margin-top: 20px; border: 1px solid rgba(254, 202, 202, 0.5);'>
                        <b style='color: #991b1b; font-size: 15px; font-family: Inter;'>📖 Clinical Interpretation Guide:</b><br>
                        <div style='margin-top: 12px; color: #7f1d1d; line-height: 1.6; font-weight: 500; font-size: 13px;'>
                            • <b>All factors shown increase mortality risk</b> - longer bars = greater impact<br>
                            • Values represent the magnitude of risk contribution (SHAP values)<br>
                            • Focus clinical interventions on the highest-impact factors<br>
                            • Consider lifestyle modifications and targeted treatments
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Top risk factor highlight
                    st.markdown("<br>", unsafe_allow_html=True)
                    top_risk = positive_df.nlargest(1, "SHAP Value").iloc[0]
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, rgba(254, 242, 242, 0.9) 0%, rgba(254, 226, 226, 0.9) 100%); padding: 24px; border-radius: 20px; border: 2px solid rgba(252, 165, 165, 0.6); box-shadow: 0 8px 24px rgba(239, 68, 68, 0.15); backdrop-filter: blur(8px);'>
                        <div style='color: #991b1b; font-weight: 700; margin-bottom: 12px; font-size: 13px; text-transform: uppercase; letter-spacing: 1.2px; font-family: Inter;'>🚨 Primary Risk Factor</div>
                        <div style='font-size: 24px; font-weight: 900; color: #7f1d1d; font-family: Inter; margin-bottom: 8px;'>{top_risk['Feature'].replace('_', ' ').title()}</div>
                        <div style='color: #991b1b; font-size: 13px; margin-top: 8px; font-weight: 600; font-family: Inter;'>
                            📊 Patient Value: <b>{top_risk['Feature Value']:.2f}</b> | ⚠️ Risk Impact: <b>+{top_risk['SHAP Value']:.3f}</b>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.info("""
                    <div style='background: rgba(240, 253, 244, 0.8); padding: 30px; border-radius: 16px; border-left: 6px solid #22c55e; text-align: center; border: 1px solid rgba(134, 239, 172, 0.5);'>
                        <span style='font-size: 48px;'>✅</span><br>
                        <div style='font-size: 18px; font-weight: 700; color: #14532d; margin: 12px 0;'>No Significant Risk Factors Detected</div>
                        <div style='color: #166534; font-size: 14px;'>This patient shows no clinical factors that significantly increase mortality risk.</div>
                    </div>
                    """, unsafe_allow_html=True)
                
            else:
                st.error("⚠️ Feature configuration mismatch. Please verify model setup.")
        except Exception as e:
            st.error(f"❌ Error in clinical analysis: {str(e)}")

st.markdown("<br>", unsafe_allow_html=True)

# =======================
# RAW DATA & GLOBAL INSIGHTS
# =======================
with st.expander("📋 **View Complete Patient Record**", expanded=False):
    styled_df = patient_row.style.background_gradient(
        cmap='Blues', 
        subset=patient_row.select_dtypes(include=[np.number]).columns
    ).format(precision=2)
    
    st.dataframe(
        styled_df,
        use_container_width=True,
        height=300
    )

st.markdown("<br>", unsafe_allow_html=True)

# Population insights
with st.container():
    st.markdown("### 📈 Population Health Statistics")
    
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    
    mean_mortality = raw_df["mortality"].mean() * 100 if "mortality" in raw_df else 0
    avg_age = raw_df["age"].mean()
    avg_bmi = raw_df["bmi"].mean()
    diabetes_rate = (raw_df["diabetes"].sum() / len(raw_df)) * 100 if "diabetes" in raw_df else 0
    
    with col_stat1:
        st.metric("Overall Mortality Rate", f"{mean_mortality:.1f}%", 
                 delta=f"{(pred_proba - mean_mortality):+.1f}% vs avg", 
                 help="Compared to population average")
    with col_stat2:
        st.metric("Average Patient Age", f"{avg_age:.0f} years", 
                 delta=f"{(age_val - avg_age):+.0f} yrs", 
                 help="Compared to population average")
    with col_stat3:
        st.metric("Average BMI", f"{avg_bmi:.1f}", 
                 delta=f"{(bmi_val - avg_bmi):+.1f}", 
                 help="Compared to population average")
    with col_stat4:
        st.metric("Diabetes Prevalence", f"{diabetes_rate:.1f}%", 
                 help="Population diabetes rate")

# Professional footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
    <div style='text-align: center; color: #94a3b8; font-size: 12px; padding: 24px; border-top: 2px solid rgba(226, 232, 240, 0.6); font-family: Inter; background: rgba(255, 255, 255, 0.6); border-radius: 0 0 20px 20px; margin-top: 20px;'>
        <b style='color: #475569; font-size: 13px;'>MediMind AI</b> | Clinical Decision Support System<br>
        <span style='font-size: 11px;'>Powered by Explainable AI • Built with Streamlit & SHAP • For Research & Clinical Use</span><br>
        <span style='font-size: 10px; opacity: 0.8;'>© 2025 MediMind AI. All rights reserved.</span>
    </div>
""", unsafe_allow_html=True)