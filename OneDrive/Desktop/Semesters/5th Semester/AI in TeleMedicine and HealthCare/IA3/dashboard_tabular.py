"""
VitalSense - Premium Medical Dashboard
Stunning modern UI with gradient effects, glassmorphism, and smooth animations
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.graph_objects as go
import plotly.express as px
import os

# =======================
# CLINICAL HELPER FUNCTIONS
# =======================
def get_feature_group(feature_name):
    """Map raw features to clinical categories"""
    mapping = {
        "Creatinine": "Renal Function",
        "Bmi": "Nutritional Status",
        "Age": "Demographics",
        "Systolic Bp": "Cardiovascular",
        "Diastolic Bp": "Cardiovascular",
        "Glucose": "Metabolic",
        "Cholesterol": "Metabolic",
        "Diabetes": "Chronic Conditions",
        "Hypertension": "Chronic Conditions"
    }
    return mapping.get(feature_name, "Other")

def get_reference_range(feature_name):
    """Return normal clinical reference ranges"""
    ranges = {
        "Creatinine": "0.6–1.2 mg/dL (adults)",
        "Bmi": "18.5–24.9 (Normal)",
        "Systolic Bp": "<120 mmHg (Normal)",
        "Diastolic Bp": "<80 mmHg (Normal)",
        "Glucose": "70–99 mg/dL (Fasting)",
        "Cholesterol": "<200 mg/dL (Desirable)",
        "Age": "N/A",
        "Diabetes": "0 = No, 1 = Yes",
        "Hypertension": "0 = No, 1 = Yes"
    }
    return ranges.get(feature_name, "No standard range")

def calculate_percentile(value, feature_col, df):
    """Calculate patient's percentile in the cohort"""
    if feature_col not in df.columns or df[feature_col].isnull().all():
        return None
    clean_vals = df[feature_col].dropna()
    if len(clean_vals) == 0:
        return None
    percentile = (clean_vals < value).mean() * 100
    return min(99.9, max(0.1, round(percentile, 1)))  # clamp to [0.1, 99.9]

# =======================
# PAGE CONFIG
# =======================
st.set_page_config(
    page_title="VitalSense - Clinical Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =======================
# PREMIUM STYLING
# =======================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Poppins:wght@600;700;800;900&display=swap');
        
        /* Global Styles */
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            font-family: 'Inter', sans-serif;
            color: #e2e8f0;
        }
        
        .main {
            background: transparent;
        }
        
        /* Remove default padding */
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
            max-width: 1400px;
            margin: 0 auto;
        }
        
        /* Glassmorphism Cards */
        .glass-card {
            background: rgba(15, 23, 42, 0.7);
            backdrop-filter: blur(12px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 1.8rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            transition: all 0.3s ease;
        }
        
        .glass-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 12px 48px rgba(0, 0, 0, 0.4);
            border-color: rgba(124, 58, 237, 0.3);
        }
        
        /* Header Styling */
        .hero-header {
            text-align: center;
            padding: 2.5rem 0 1.5rem 0;
            background: rgba(15, 23, 42, 0.6);
            border-radius: 24px;
            margin-bottom: 2rem;
            border: 1px solid rgba(124, 58, 237, 0.2);
            backdrop-filter: blur(10px);
        }
        
        .hero-title {
            font-family: 'Poppins', sans-serif;
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #818cf8 0%, #c084fc 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            letter-spacing: -1px;
        }
        
        .hero-subtitle {
            font-size: 1.3rem;
            color: rgba(226, 232, 240, 0.85);
            font-weight: 500;
            margin-top: 0.5rem;
            max-width: 700px;
            margin-left: auto;
            margin-right: auto;
            line-height: 1.6;
        }
        
        .hero-badges {
            display: flex;
            justify-content: center;
            gap: 1rem;
            margin-top: 1.5rem;
            flex-wrap: wrap;
        }
        
        .hero-badge {
            background: rgba(124, 58, 237, 0.15);
            padding: 0.6rem 1.4rem;
            border-radius: 50px;
            font-weight: 600;
            font-size: 0.95rem;
            border: 1px solid rgba(124, 58, 237, 0.3);
            backdrop-filter: blur(8px);
            color: #c7d2fe;
        }
        
        /* Metric Cards */
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.6);
            padding: 1.4rem;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(8px);
            transition: all 0.3s ease;
        }
        
        div[data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            border-color: rgba(124, 58, 237, 0.4);
            box-shadow: 0 8px 24px rgba(124, 58, 237, 0.2);
        }
        
        div[data-testid="stMetricValue"] {
            font-size: 2.2rem !important;
            font-weight: 800 !important;
            color: #e0e7ff !important;
        }
        
        div[data-testid="stMetricLabel"] {
            color: rgba(226, 232, 240, 0.7) !important;
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        div[data-testid="stMetricDelta"] {
            font-weight: 600 !important;
            color: #c7d2fe !important;
        }
        
        /* Section Headers */
        h3 {
            font-family: 'Poppins', sans-serif;
            color: #e2e8f0 !important;
            font-weight: 700 !important;
            font-size: 1.6rem !important;
            margin: 1.8rem 0 1rem 0 !important;
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        
        h3::before {
            font-size: 1.6rem;
            margin-right: 0.5rem;
        }
        
        /* Select Box */
        .stSelectbox {
            background: rgba(15, 23, 42, 0.6);
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .stSelectbox > div > div {
            background: rgba(15, 23, 42, 0.6) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            color: #e2e8f0 !important;
            font-size: 1.05rem !important;
            font-weight: 600 !important;
        }
        
        .stSelectbox > div > div:hover {
            border-color: rgba(124, 58, 237, 0.5) !important;
        }
        
        /* Condition Badges */
        .condition-container {
            display: flex;
            justify-content: center;
            gap: 1.2rem;
            margin: 1.5rem 0;
            flex-wrap: wrap;
        }
        
        .condition-badge {
            padding: 0.9rem 1.8rem;
            border-radius: 16px;
            font-weight: 600;
            font-size: 1.05rem;
            backdrop-filter: blur(8px);
            border: 2px solid;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }
        
        .condition-badge:hover {
            transform: scale(1.03);
        }
        
        .badge-positive {
            background: rgba(239, 68, 68, 0.15);
            border-color: rgba(239, 68, 68, 0.4);
            color: #fecaca;
        }
        
        .badge-negative {
            background: rgba(34, 197, 94, 0.15);
            border-color: rgba(34, 197, 94, 0.4);
            color: #bbf7d0;
        }
        
        /* Risk Assessment Card */
        .risk-assessment {
            background: rgba(15, 23, 42, 0.7);
            border-radius: 24px;
            padding: 2rem;
            border: 1px solid rgba(124, 58, 237, 0.3);
            backdrop-filter: blur(12px);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
        }
        
        .risk-score {
            font-size: 4.5rem;
            font-weight: 800;
            text-align: center;
            margin: 1rem 0;
            background: linear-gradient(135deg, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .risk-label {
            text-align: center;
            font-size: 1.6rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 1rem;
            color: #e2e8f0;
        }
        
        /* Expander */
        div[data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.6);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(8px);
        }
        
        div[data-testid="stExpander"] > div > div {
            color: #e2e8f0 !important;
        }
        
        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #7e22ce 0%, #a855f7 100%);
            color: white;
            border: none;
            border-radius: 14px;
            padding: 0.9rem 2.2rem;
            font-weight: 600;
            font-size: 1.05rem;
            transition: all 0.3s ease;
            box-shadow: 0 4px 12px rgba(124, 58, 237, 0.3);
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(124, 58, 237, 0.4);
            background: linear-gradient(135deg, #8b2cff 0%, #b666ff 100%);
        }
        
        /* Info Box */
        .info-box {
            background: rgba(30, 41, 59, 0.6);
            border-left: 3px solid #818cf8;
            padding: 1.4rem;
            border-radius: 14px;
            margin: 1rem 0;
            backdrop-filter: blur(8px);
        }
        
        /* Stats Grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1.2rem;
            margin: 2rem 0;
        }
        
        /* Footer */
        .footer {
            text-align: center;
            padding: 2.5rem 0 1.5rem 0;
            color: rgba(226, 232, 240, 0.6);
            font-size: 0.95rem;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
            margin-top: 3rem;
        }
        
        .footer-brand {
            font-size: 1.3rem;
            font-weight: 800;
            background: linear-gradient(135deg, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        
        /* Animations */
        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(124, 58, 237, 0.4); }
            70% { box-shadow: 0 0 0 10px rgba(124, 58, 237, 0); }
            100% { box-shadow: 0 0 0 0 rgba(124, 58, 237, 0); }
        }
        
        .pulse {
            animation: pulse 2s infinite;
        }
        
        /* Plotly Charts */
        .js-plotly-plot {
            border-radius: 16px;
            overflow: hidden;
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        
        /* Dataframe */
        .dataframe {
            background: rgba(15, 23, 42, 0.6) !important;
            border-radius: 14px !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
        }
        
        /* Text Colors */
        .text-gradient {
            background: linear-gradient(135deg, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
        }
        
        /* Custom Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: rgba(15, 23, 42, 0.5);
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: rgba(124, 58, 237, 0.5);
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(124, 58, 237, 0.7);
        }
        
        /* Responsive adjustments */
        @media (max-width: 768px) {
            .hero-title {
                font-size: 2.5rem;
            }
            
            .hero-subtitle {
                font-size: 1.1rem;
            }
            
            h3 {
                font-size: 1.4rem !important;
            }
            
            .risk-score {
                font-size: 3.5rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True
)

# =======================
# MODEL + DATA LOAD
# =======================
@st.cache_resource
def load_model_and_data(model_path="models/model.joblib", data_path="data/raw_test.csv", lifespan_model_path="models/rf_lifespan.joblib"):
    # Load mortality model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at: {data_path}")
    
    clf = joblib.load(model_path)
    
    try:
        raw_df = pd.read_csv(data_path)
    except Exception:
        raw_df = pd.read_csv(data_path, encoding="utf-8-sig", engine="python")
    
    if "patient_id" not in raw_df.columns:
        raw_df = raw_df.reset_index().rename(columns={"index": "patient_id"})
        raw_df["patient_id"] = raw_df["patient_id"].astype(str)
    
    # Load lifespan model if available
    lifespan_model = None
    if os.path.exists(lifespan_model_path):
        lifespan_model = joblib.load(lifespan_model_path)
    
    return clf, raw_df, lifespan_model

try:
    clf, raw_df, lifespan_model = load_model_and_data()
except Exception as e:
    st.error(f"❌ Failed to load model or data: {e}")
    st.stop()

# =======================
# HERO HEADER
# =======================
st.markdown(
    """
    <div class="hero-header">
        <div class="hero-title">VitalSense</div>
        <div class="hero-subtitle">Advanced Clinical Intelligence Platform for Mortality Risk Assessment and Lifespan Prediction</div>
        <div class="hero-badges">
            <div class="hero-badge">🎯 AI-Powered Predictions</div>
            <div class="hero-badge">⏳ Lifespan Forecasting</div>
            <div class="hero-badge">🔬 SHAP Explainability</div>
            <div class="hero-badge">⚡ Real-time Analysis</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# =======================
# PATIENT SELECTION
# =======================
st.markdown("<br>", unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    patient_ids = raw_df["patient_id"].astype(str).unique().tolist()
    
    st.markdown(
        "<span style='font-size:1.1rem; font-weight:600; color:#c7d2fe;'>🔍 Select Patient ID</span>",
        unsafe_allow_html=True
    )
    
    selected_id = st.selectbox(
        "",
        patient_ids,
        index=0,
        key="patient_select"
    )
    
    patient_row = raw_df[raw_df["patient_id"].astype(str) == selected_id]
    if patient_row.empty:
        st.warning("⚠️ No patient found for selected ID.")
        st.stop()

st.markdown("<br>", unsafe_allow_html=True)

# =======================
# PATIENT CLINICAL PROFILE
# =======================
def get_val(col, default=np.nan):
    if col in patient_row.columns:
        return patient_row[col].iloc[0]
    return default

st.markdown("### 🩺 Patient Clinical Profile")
st.markdown("<br>", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    age_val = int(get_val("age", 0))
    st.metric("Age", f"{age_val} yrs", delta="Senior" if age_val > 65 else "Adult")

with col2:
    bmi_val = float(get_val("bmi", np.nan))
    bmi_status = "Normal" if 18.5 <= bmi_val <= 24.9 else "High" if bmi_val > 24.9 else "Low"
    st.metric("BMI", f"{bmi_val:.1f}" if not np.isnan(bmi_val) else "N/A", delta=bmi_status)

with col3:
    bp_sys = int(get_val("systolic_bp", 0))
    bp_dia = int(get_val("diastolic_bp", 0))
    st.metric("Blood Pressure", f"{bp_sys}/{bp_dia}", delta="mmHg")

with col4:
    glucose_val = float(get_val("glucose", np.nan))
    st.metric("Glucose", f"{glucose_val:.0f}" if not np.isnan(glucose_val) else "N/A", delta="mg/dL")

st.markdown("<br>", unsafe_allow_html=True)

col5, col6, col7, col8 = st.columns(4)

with col5:
    chol_val = float(get_val("cholesterol", np.nan))
    st.metric("Cholesterol", f"{chol_val:.0f}" if not np.isnan(chol_val) else "N/A", delta="mg/dL")

with col6:
    creat_val = float(get_val("creatinine", np.nan))
    st.metric("Creatinine", f"{creat_val:.2f}" if not np.isnan(creat_val) else "N/A", delta="mg/dL")

with col7:
    sex_val = get_val("sex", np.nan)
    try:
        sex_label = "Male" if int(sex_val) == 1 else "Female"
    except:
        sex_label = str(sex_val)
    st.metric("Sex", sex_label)

with col8:
    diag_code = get_val("diagnosis_code", "N/A")
    st.metric("Diagnosis", str(diag_code))

# Condition Badges
diabetes_status = "Yes" if int(get_val("diabetes", 0)) == 1 else "No"
hypertension_status = "Yes" if int(get_val("hypertension", 0)) == 1 else "No"

diabetes_class = "badge-positive" if diabetes_status == "Yes" else "badge-negative"
hypertension_class = "badge-positive" if hypertension_status == "Yes" else "badge-negative"

st.markdown(
    f"""
    <div class="condition-container">
        <div class="condition-badge {diabetes_class}">
            🩸 Diabetes: {diabetes_status}
        </div>
        <div class="condition-badge {hypertension_class}">
            💓 Hypertension: {hypertension_status}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<br><br>", unsafe_allow_html=True)

# =======================
# LIFESPAN PREDICTION (VISUAL)
# =======================
# Calculate lifespan prediction if model is available
lifespan_pred = None
if lifespan_model is not None:
    try:
        # Prepare features for lifespan model
        LIFESPAN_FEATURES = [
            "age", "bmi", "systolic_bp", "diastolic_bp",
            "glucose", "cholesterol", "creatinine",
            "diabetes", "hypertension"
        ]
        
        X_lifespan = patient_row.reindex(columns=LIFESPAN_FEATURES).fillna(0).values
        if X_lifespan.ndim == 1:
            X_lifespan = X_lifespan.reshape(1, -1)
        
        lifespan_pred = float(lifespan_model.predict(X_lifespan)[0])
        # Ensure positive value
        lifespan_pred = max(1, round(lifespan_pred, 1))
    except Exception as e:
        st.warning(f"Lifespan prediction unavailable: {e}")

# Display lifespan prediction
st.markdown("### ⏳ Lifespan Prediction")
st.markdown("<br>", unsafe_allow_html=True)

if lifespan_pred is not None:
    # Create a circular progress chart for lifespan
    fig_lifespan = go.Figure(go.Indicator(
        mode="gauge+number",
        value=lifespan_pred,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "<b>PREDICTED LIFESPAN</b>", 'font': {'size': 22, 'color': '#e2e8f0', 'family': 'Poppins'}},
        number={'suffix': " yrs", 'font': {'size': 50, 'color': '#818cf8', 'family': 'Poppins'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "rgba(226, 232, 240, 0.3)"},
            'bar': {'color': "#818cf8", 'thickness': 0.8},
            'bgcolor': "rgba(255,255,255,0.05)",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(239, 68, 68, 0.2)'},
                {'range': [30, 70], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [70, 100], 'color': 'rgba(34, 197, 94, 0.2)'}
            ],
            'threshold': {
                'line': {'color': "#818cf8", 'width': 4},
                'thickness': 0.85,
                'value': lifespan_pred
            }
        }
    ))
    
    fig_lifespan.update_layout(
        height=350,
        margin=dict(l=20, r=20, t=80, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "#e2e8f0", 'family': "Inter"}
    )
    
    st.plotly_chart(fig_lifespan, use_container_width=True)
    
    # Add interpretation
    if lifespan_pred < 10:
        lifespan_interpretation = "Critically low predicted lifespan. Immediate intervention recommended."
        lifespan_color = "#ef4444"
    elif lifespan_pred < 20:
        lifespan_interpretation = "Below average predicted lifespan. Enhanced monitoring advised."
        lifespan_color = "#f59e0b"
    else:
        lifespan_interpretation = "Within expected range for patient profile."
        lifespan_color = "#22c55e"
    
    st.markdown(
        f"""
        <div style="background: rgba(30, 41, 59, 0.6); padding: 1.2rem; border-radius: 14px; margin-top: 1rem; border-left: 3px solid {lifespan_color};">
            <div style="font-weight: 600; color: {lifespan_color}; margin-bottom: 0.5rem; font-size: 1.1rem;">Lifespan Interpretation</div>
            <div style="font-size: 1.1rem;">{lifespan_interpretation}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    st.info("Lifespan prediction model not available. Please ensure the model file is in the correct location.")

st.markdown("<br><br>", unsafe_allow_html=True)

# =======================
# RISK PREDICTION
# =======================
ALL_FEATURES = [
    "age", "sex", "bmi", "systolic_bp", "diastolic_bp",
    "glucose", "cholesterol", "creatinine",
    "diabetes", "hypertension", "diagnosis_code"
]

CLINICAL_FEATURES = [
    "age", "bmi", "systolic_bp", "diastolic_bp",
    "glucose", "cholesterol", "creatinine",
    "diabetes", "hypertension"
]

X_patient_full = patient_row.reindex(columns=ALL_FEATURES).fillna(0).values
if X_patient_full.ndim == 1:
    X_patient_full = X_patient_full.reshape(1, -1)

try:
    pred_proba = float(clf.predict_proba(X_patient_full)[0][1] * 100)
    pred_class = int(clf.predict(X_patient_full)[0])
except Exception as e:
    st.error(f"❌ Prediction error: {e}")
    pred_proba = 0.0
    pred_class = 0

risk_color = "#22c55e" if pred_proba < 30 else "#f59e0b" if pred_proba < 60 else "#ef4444"
risk_label = "Low Risk" if pred_proba < 30 else "Moderate Risk" if pred_proba < 60 else "High Risk"
risk_icon = "✅" if pred_proba < 30 else "⚠️" if pred_proba < 60 else "🚨"

st.markdown("### 🎯 Mortality Risk Assessment")
st.markdown("<br>", unsafe_allow_html=True)

colA, colB = st.columns([1.3, 1])

with colA:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pred_proba,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "<b>MORTALITY RISK SCORE</b>", 'font': {'size': 24, 'color': '#e2e8f0', 'family': 'Poppins'}},
        number={'suffix': "%", 'font': {'size': 56, 'color': risk_color, 'family': 'Poppins'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 2, 'tickcolor': "rgba(226, 232, 240, 0.3)"},
            'bar': {'color': risk_color, 'thickness': 0.8},
            'bgcolor': "rgba(255,255,255,0.05)",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(34, 197, 94, 0.2)'},
                {'range': [30, 60], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
            ],
            'threshold': {
                'line': {'color': risk_color, 'width': 5},
                'thickness': 0.85,
                'value': pred_proba
            }
        }
    ))
    
    fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=80, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "#e2e8f0", 'family': "Inter"}
    )
    
    st.plotly_chart(fig, use_container_width=True)

with colB:
    st.markdown(
        f"""
        <div class="risk-assessment">
            <div style="text-align: center; font-size: 3.5rem; margin-bottom: 1rem;">{risk_icon}</div>
            <div class="risk-label" style="color: {risk_color};">{risk_label}</div>
            <div class="risk-score" style="color: {risk_color};">{pred_proba:.1f}%</div>
            <div style="text-align: center; color: rgba(226, 232, 240, 0.7); font-size: 1rem; margin-bottom: 1.5rem;">
                Predicted Mortality Probability
            </div>
            <div style="background: rgba(30, 41, 59, 0.6); padding: 1.4rem; border-radius: 14px; text-align: center;">
                <div style="color: rgba(226, 232, 240, 0.6); font-size: 0.9rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;">
                    Clinical Classification
                </div>
                <div style="font-size: 1.3rem; font-weight: 700; color: {risk_color}; margin-top: 0.5rem;">
                    {'🚨 High Risk Patient' if pred_class == 1 else '✅ Standard Risk Patient'}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("<br><br>", unsafe_allow_html=True)

# =======================# =======================
# HUMAN-CENTERED CLINICAL INSIGHTS WITH SEVERITY BADGES
# =======================
st.markdown(
    """
    <div style='margin-bottom: 1.5rem;'>
        <div style='display: flex; align-items: center; gap: 0.7rem; margin-bottom: 1rem;'>
            <div style='font-size: 1.8rem;'>🧠</div>
            <div style='font-family: Poppins, sans-serif; font-size: 1.8rem; font-weight: 700; color: #e2e8f0;'>
                Key Clinical Insights
            </div>
        </div>
        <div class="info-box">
            <div style='font-size: 1.05rem; font-weight: 600; color: #e2e8f0; margin-bottom: 0.3rem;'>
                What's driving this patient's risk prediction?
            </div>
            <span style="color: rgba(226, 232, 240, 0.6); font-size: 0.95rem;">
                Generated from AI analysis of similar patients. 
                <strong>Not a diagnosis</strong> — use to guide clinical review.
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

with st.spinner("🔄 Generating clinical insights..."):
    try:
        # Compute SHAP as before
        try:
            explainer = shap.TreeExplainer(clf, feature_names=ALL_FEATURES)
            explanation = explainer(X_patient_full)
        except:
            explainer = shap.Explainer(clf, feature_names=ALL_FEATURES)
            explanation = explainer(X_patient_full)
        
        if hasattr(explanation, "values"):
            vals = explanation.values
        else:
            vals = np.array(explanation)
        
        if vals.ndim == 3:
            shap_values_full = vals[0, :, 1]
        elif vals.ndim == 2:
            shap_values_full = vals[0, :]
        else:
            shap_values_full = np.ravel(vals)
        
        clinical_indices = [ALL_FEATURES.index(feat) for feat in CLINICAL_FEATURES if feat in ALL_FEATURES]
        shap_clinical = shap_values_full[clinical_indices]
        X_clinical = X_patient_full[0, clinical_indices]
        
        original_features = [f for f in CLINICAL_FEATURES if f in ALL_FEATURES]
        shap_df = pd.DataFrame({
            "Feature": [f.replace('_', ' ').title() for f in original_features],
            "Original Feature": original_features,
            "SHAP Value": shap_clinical,
            "Abs Impact": np.abs(shap_clinical),
            "Feature Value": X_clinical
        })
        
        # Filter noise
        SHAP_NOISE_THRESHOLD = 0.01
        significant_df = shap_df[shap_df["Abs Impact"] >= SHAP_NOISE_THRESHOLD].copy()
        
        # Generate human-readable insights with severity
        insights_with_severity = []
        if not significant_df.empty:
            significant_df = significant_df.sort_values("Abs Impact", ascending=False)
            for _, row in significant_df.iterrows():
                feat = row["Feature"]
                val = row["Feature Value"]
                shap_val = row["SHAP Value"]
                orig = row["Original Feature"]
                abs_impact = row["Abs Impact"]
                
                # Get percentile
                perc = calculate_percentile(val, orig, raw_df)
                perc_str = f" (higher than {perc:.0f}% of patients)" if perc and perc > 50 else \
                          f" (lower than {100-perc:.0f}% of patients)" if perc else ""
                
                # Determine severity based on absolute SHAP impact
                if abs_impact >= 0.04:
                    severity = "high"
                    badge = "🔴"
                elif abs_impact >= 0.02:
                    severity = "moderate"
                    badge = "🟡"
                else:
                    severity = "low"
                    badge = "🟢"
                
                # Human interpretation
                if feat == "Systolic Bp":
                    if val > 140:
                        insight = f"{badge} High systolic BP ({val:.0f} mmHg{perc_str}) is increasing risk — consider BP optimization."
                    else:
                        insight = f"{badge} Systolic BP ({val:.0f} mmHg) is contributing to risk."
                elif feat == "Diastolic Bp":
                    if val > 90:
                        insight = f"{badge} Elevated diastolic BP ({val:.0f} mmHg{perc_str}) is a risk factor."
                    else:
                        insight = f"{badge} Diastolic BP ({val:.0f} mmHg) is influencing risk prediction."
                elif feat == "Glucose":
                    if val > 125:
                        insight = f"{badge} High glucose ({val:.0f} mg/dL{perc_str}) suggests poor glycemic control — a key risk driver."
                    else:
                        insight = f"{badge} Glucose level ({val:.0f} mg/dL) is affecting risk."
                elif feat == "Age":
                    insight = f"{badge} Advanced age ({int(val)} years{perc_str}) is a major non-modifiable risk factor."
                elif feat == "Bmi":
                    if val >= 30:
                        insight = f"{badge} BMI of {val:.1f}{perc_str} may reflect the 'obesity paradox' seen in chronic illness cohorts."
                    elif val < 18.5:
                        insight = f"{badge} Low BMI ({val:.1f}{perc_str}) may indicate frailty or malnutrition."
                    else:
                        insight = f"{badge} BMI ({val:.1f}) is within expected range."
                elif feat == "Creatinine":
                    if val > 1.3:
                        insight = f"{badge} Elevated creatinine ({val:.2f} mg/dL{perc_str}) suggests reduced kidney function."
                    elif val < 0.6:
                        insight = f"{badge} Low creatinine ({val:.2f} mg/dL{perc_str}) may reflect good kidney function or low muscle mass."
                    else:
                        insight = f"{badge} Creatinine ({val:.2f} mg/dL) is stable."
                elif feat == "Diabetes":
                    if val == 1:
                        insight = f"{badge} Diabetes diagnosis is a significant chronic risk factor."
                    else:
                        insight = f"{badge} No diabetes reported."
                elif feat == "Hypertension":
                    if val == 1:
                        insight = f"{badge} Hypertension diagnosis contributes to cardiovascular risk."
                    else:
                        insight = f"{badge} No hypertension reported."
                else:
                    direction = "increasing" if shap_val > 0 else "decreasing"
                    insight = f"{badge} {feat} ({val:.2f}) is {direction} predicted risk."
                
                insights_with_severity.append((insight, severity))
        else:
            insights_with_severity = [("🟢 No strong clinical drivers detected — risk may be baseline for this profile.", "low")]
        
        # Display insights in styled cards
        st.markdown(
            """
            <div style='background: rgba(15, 23, 42, 0.6); border-radius: 12px; padding: 1.2rem; margin-top: 1rem;'>
                <div style='font-size: 1.1rem; font-weight: 600; color: #c7d2fe; margin-bottom: 0.8rem;'>
                    🧠 What's Driving This Patient's Risk?
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        for insight, severity in insights_with_severity:
            # Clean any stray formatting
            cleaned_insight = insight.strip()
            
            # Color based on severity
            if severity == "high":
                border_color = "#ef4444"  # red
            elif severity == "moderate":
                border_color = "#f59e0b"  # amber
            else:
                border_color = "#22c55e"  # green
            
            st.markdown(
                f"""
                <div style='background: rgba(30, 41, 59, 0.6); 
                           border-left: 4px solid {border_color}; 
                           padding: 0.8rem 1rem; 
                           border-radius: 8px; 
                           margin: 0.5rem 0;
                           font-size: 1.05rem;'>
                    <div style='color: #e2e8f0; line-height: 1.6;'>
                        {cleaned_insight}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # Disclaimer
        st.markdown(
            """
            <div style='background: rgba(30, 41, 59, 0.6); padding: 1rem; border-radius: 12px; margin-top: 1.2rem; border-left: 3px solid #fbbf24;'>
                <div style='font-size: 0.95rem; color: rgba(226, 232, 240, 0.85); line-height: 1.6;'>
                    <strong>Note:</strong> These insights reflect statistical patterns in historical data. 
                    They do not replace clinical judgment, physical examination, or diagnostic testing.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Prepare clean HTML for PDF (without severity emojis for print)
        pdf_insights = []
        for insight, _ in insights_with_severity:
            # Remove emoji for cleaner PDF
            clean_for_pdf = insight.split(" ", 1)[1] if " " in insight else insight
            pdf_insights.append(clean_for_pdf)
        
        patient_summary_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>VitalSense Clinical Summary - Patient {selected_id}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; color: #1e293b; line-height: 1.6; }}
                .header {{ text-align: center; border-bottom: 2px solid #4f46e5; padding-bottom: 20px; margin-bottom: 30px; }}
                .header h1 {{ color: #4f46e5; margin: 0; font-size: 28px; }}
                .section {{ margin: 25px 0; }}
                .section h2 {{ color: #4f46e5; border-left: 4px solid #818cf8; padding-left: 12px; font-size: 20px; }}
                .insight {{ margin: 12px 0; font-size: 16px; }}
                .metric {{ display: inline-block; background: #f1f5f9; padding: 8px 16px; border-radius: 8px; margin: 5px; }}
                .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #e2e8f0; color: #64748b; font-size: 14px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>VitalSense Clinical Summary</h1>
                <p>Patient ID: {selected_id} | Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}</p>
            </div>
            
            <div class="section">
                <h2>🎯 Risk Assessment</h2>
                <div class="metric"><strong>Risk:</strong> {pred_proba:.1f}% ({risk_label})</div>
                <div class="metric"><strong>Classification:</strong> {'High Risk' if pred_class == 1 else 'Standard Risk'}</div>
            </div>
            
            <div class="section">
                <h2>🧠 Key Clinical Insights</h2>
                {''.join([f'<div class="insight">• {insight}</div>' for insight in pdf_insights])}
            </div>
            
            <div class="section">
                <h2>ℹ️ Patient Profile</h2>
                <p><strong>Demographics:</strong> {age_val} years, {sex_label}</p>
                <p><strong>Vitals:</strong> BP {bp_sys}/{bp_dia} mmHg, BMI {bmi_val:.1f}, Glucose {glucose_val:.0f} mg/dL</p>
                <p><strong>Conditions:</strong> Diabetes ({diabetes_status}), Hypertension ({hypertension_status})</p>
            </div>
            
            <div class="footer">
                <p><em>This AI-generated summary supports — but does not replace — clinical judgment. 
                Always correlate with full patient history and examination.</em></p>
                <p>VitalSense v1.0 • {pd.Timestamp.now().strftime('%Y')}</p>
            </div>
        </body>
        </html>
        """
        
        # Store in session state for PDF export
        st.session_state.patient_summary_html = patient_summary_html
        
    except Exception as e:
        st.error(f"❌ Error generating insights: {e}")

# =======================
# PDF EXPORT BUTTON (WINDOWS-FRIENDLY)
# =======================
st.markdown("<br>", unsafe_allow_html=True)

try:
    import pdfkit
    pdf_ready = True
except ImportError:
    pdf_ready = False
    st.info("ℹ️ Install `pdfkit` for PDF export: `pip install pdfkit`")

if pdf_ready and 'patient_summary_html' in st.session_state:
    try:
        # Configure wkhtmltopdf path for Windows
        config = None
        if os.name == 'nt':  # Windows
            wkhtmltopdf_path = r"C:\Program Files\wkhtmltopdf\bin\wkhtmltopdf.exe"
            if os.path.exists(wkhtmltopdf_path):
                config = pdfkit.configuration(wkhtmltopdf=wkhtmltopdf_path)
            else:
                st.warning("⚠️ wkhtmltopdf not found. Please install from https://wkhtmltopdf.org/downloads.html")
        
        pdf_bytes = pdfkit.from_string(
            st.session_state.patient_summary_html,
            False,
            configuration=config,
            options={"enable-local-file-access": None}
        )
        
        st.download_button(
            label="📄 Download Clinical Summary as PDF",
            data=pdf_bytes,
            file_name=f"VitalSense_Summary_{selected_id}_{pd.Timestamp.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf"
        )
    except Exception as e:
        st.error(f"PDF generation failed: {e}")
        # Fallback to text
        fallback_text = "\n".join([insight.split(" ", 1)[1] if " " in insight else insight for insight, _ in insights_with_severity])
        st.download_button("💾 Download as Text", fallback_text, "summary.txt", "text/plain")

# =======================
# POPULATION STATISTICS
# =======================
st.markdown("### 📈 Population Health Statistics")
st.markdown("<br>", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

mean_mortality = raw_df["mortality"].mean() * 100 if "mortality" in raw_df.columns else 0.0
avg_age = raw_df["age"].mean() if "age" in raw_df.columns else 0.0
avg_bmi = raw_df["bmi"].mean() if "bmi" in raw_df.columns else 0.0
diabetes_rate = (raw_df["diabetes"].sum() / len(raw_df)) * 100 if "diabetes" in raw_df.columns else 0.0

with col1:
    st.metric("Population Mortality Rate", f"{mean_mortality:.1f}%", 
              delta=f"{(pred_proba - mean_mortality):+.1f}% vs patient")

with col2:
    st.metric("Average Patient Age", f"{avg_age:.0f} yrs", 
              delta=f"{(age_val - avg_age):+.0f} yrs vs patient")

with col3:
    st.metric("Average BMI", f"{avg_bmi:.1f}", 
              delta=f"{(bmi_val - avg_bmi):+.1f} vs patient")

with col4:
    st.metric("Diabetes Prevalence", f"{diabetes_rate:.1f}%", 
              help="Percentage of population with diabetes")

st.markdown("<br><br>", unsafe_allow_html=True)

# =======================
# PATIENT RECORD
# =======================
with st.expander("📋 View Complete Patient Record", expanded=False):
    st.dataframe(patient_row.fillna("N/A").astype(str), use_container_width=True, height=300)

st.markdown("<br>", unsafe_allow_html=True)

# =======================
# CLINICAL INSIGHTS
# =======================
st.markdown(
    """
    <div style='margin-bottom: 1.5rem;'>
        <div style='display: flex; align-items: center; gap: 0.7rem;'>
            <div style='font-size: 1.8rem;'>💡</div>
            <div style='font-family: Poppins, sans-serif; font-size: 1.8rem; font-weight: 700; color: #e2e8f0;'>
                Clinical Insights & Recommendations
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

insight_col1, insight_col2 = st.columns(2)

with insight_col1:
    st.markdown(
        """
        <div class="info-box" style="border-left: 3px solid #818cf8; height: 100%;">
            <div style="font-size: 1.2rem; font-weight: 700; color: #c7d2fe; margin-bottom: 1rem;">
                📖 How to Interpret Results
            </div>
            <ul style="color: rgba(226, 232, 240, 0.85); line-height: 1.8; font-size: 1.05rem; margin: 0; padding-left: 1.3rem;">
                <li style="margin-bottom: 0.6rem;"><strong style="color: #93c5fd;">Risk Score:</strong> Higher percentages indicate greater mortality risk</li>
                <li style="margin-bottom: 0.6rem;"><strong style="color: #93c5fd;">Lifespan Prediction:</strong> Estimated remaining years of life</li>
                <li style="margin-bottom: 0.6rem;"><strong style="color: #93c5fd;">SHAP Values:</strong> Show how each factor contributes to the prediction</li>
                <li style="margin-bottom: 0.6rem;"><strong style="color: #93c5fd;">Positive Impact:</strong> Factors that increase risk</li>
                <li><strong style="color: #93c5fd;">Negative Impact:</strong> Protective factors that decrease risk</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

with insight_col2:
    recommendations = []
    if pred_proba >= 60:
        recommendations.append("🚨 <strong>High Priority:</strong> Immediate clinical intervention recommended")
        recommendations.append("👨‍⚕️ Schedule comprehensive evaluation with specialist")
    elif pred_proba >= 30:
        recommendations.append("⚠️ <strong>Moderate Risk:</strong> Enhanced monitoring advised")
        recommendations.append("📅 Schedule follow-up within 2-4 weeks")
    else:
        recommendations.append("✅ <strong>Low Risk:</strong> Continue standard care protocol")
        recommendations.append("📋 Routine check-ups as scheduled")
    
    if diabetes_status == "Yes" or hypertension_status == "Yes":
        recommendations.append("💊 Optimize management of chronic conditions")
    
    if lifespan_pred is not None:
        if lifespan_pred < 10:
            recommendations.append("⏳ <strong>Critical Lifespan:</strong> Consider palliative care consultation")
        elif lifespan_pred < 20:
            recommendations.append("⏳ <strong>Reduced Lifespan:</strong> Focus on quality of life interventions")
    
    recommendations.append("🔬 Consider additional diagnostic tests if clinically indicated")
    
    rec_html = "<br>".join([f"<div style='padding: 0.5rem 0; font-size: 1.05rem;'>{rec}</div>" for rec in recommendations])
    
    st.markdown(
        f"""
        <div class="info-box" style="border-left: 3px solid #c084fc; height: 100%;">
            <div style="font-size: 1.2rem; font-weight: 700; color: #e9d5ff; margin-bottom: 1rem;">
                🎯 Clinical Recommendations
            </div>
            <div style="color: rgba(226, 232, 240, 0.85); line-height: 1.8; font-size: 1.05rem;">
                {rec_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# =======================
# DISCLAIMER
# =======================
st.markdown(
    """
    <div style='background: rgba(30, 41, 59, 0.6);
                border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 16px; padding: 1.8rem;
                backdrop-filter: blur(8px); margin-top: 2rem;'>
        <div style='font-size: 1.2rem; font-weight: 700; color: #fbbf24; margin-bottom: 1rem; display: flex; align-items: center; gap: 0.5rem;'>
            ⚠️ Clinical Disclaimer
        </div>
        <div style='color: rgba(226, 232, 240, 0.85); line-height: 1.8; font-size: 1.05rem;'>
            This AI-powered tool is designed to <strong style='color: #fbbf24;'>support</strong> clinical decision-making, not replace it. 
            All predictions should be validated by qualified healthcare professionals. Treatment decisions must be 
            based on comprehensive clinical evaluation, patient history, and professional medical judgment.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# =======================
# FOOTER
# =======================
st.markdown(
    """
    <div class="footer">
        <div class="footer-brand">VitalSense</div>
        <div>Advanced Clinical Intelligence Platform • v1.0</div>
        <div style="margin-top: 0.5rem; font-size: 0.9rem; color: rgba(226, 232, 240, 0.5);">
            © 2023 VitalSense Medical Analytics. For research and educational purposes only.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)