"""
MediMind AI - Premium Medical Dashboard
Stunning modern UI with gradient effects, glassmorphism, and smooth animations
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.graph_objects as go
import os

# =======================
# PAGE CONFIG
# =======================
st.set_page_config(
    page_title="MediMind AI - Clinical Intelligence",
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
            background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
            font-family: 'Inter', sans-serif;
        }
        
        .main {
            background: transparent;
        }
        
        /* Remove default padding */
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
        }
        
        /* Glassmorphism Cards */
        .glass-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(20px);
            border-radius: 24px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 2rem;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            transition: all 0.3s ease;
        }
        
        .glass-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 48px 0 rgba(31, 38, 135, 0.5);
        }
        
        /* Header Styling */
        .hero-header {
            text-align: center;
            padding: 3rem 0 2rem 0;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(168, 85, 247, 0.1) 100%);
            border-radius: 32px;
            margin-bottom: 2rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .hero-title {
            font-family: 'Poppins', sans-serif;
            font-size: 4rem;
            font-weight: 900;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            letter-spacing: -2px;
            text-shadow: 0 0 80px rgba(168, 85, 247, 0.5);
        }
        
        .hero-subtitle {
            font-size: 1.4rem;
            color: rgba(255, 255, 255, 0.8);
            font-weight: 600;
            margin-top: 0.5rem;
        }
        
        .hero-badges {
            display: flex;
            justify-content: center;
            gap: 1rem;
            margin-top: 1.5rem;
            flex-wrap: wrap;
        }
        
        .hero-badge {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(168, 85, 247, 0.2));
            padding: 0.7rem 1.5rem;
            border-radius: 50px;
            font-weight: 700;
            font-size: 1rem;
            border: 1px solid rgba(255, 255, 255, 0.2);
            backdrop-filter: blur(10px);
        }
        
        /* Metric Cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(168, 85, 247, 0.05));
            padding: 1.5rem;
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            transition: all 0.3s ease;
        }
        
        div[data-testid="stMetric"]:hover {
            transform: translateY(-5px);
            border-color: rgba(168, 85, 247, 0.5);
            box-shadow: 0 10px 40px rgba(168, 85, 247, 0.3);
        }
        
        div[data-testid="stMetricValue"] {
            font-size: 2.5rem !important;
            font-weight: 900 !important;
            background: linear-gradient(135deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        div[data-testid="stMetricLabel"] {
            color: rgba(255, 255, 255, 0.7) !important;
            font-size: 0.9rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        div[data-testid="stMetricDelta"] {
            font-weight: 700 !important;
        }
        
        /* Section Headers */
        h3 {
            font-family: 'Poppins', sans-serif;
            color: #fff !important;
            font-weight: 700 !important;
            font-size: 1.8rem !important;
            margin: 2rem 0 1rem 0 !important;
        }
        
        h3::before {
            font-size: 1.8rem;
            margin-right: 0.5rem;
        }
        
        /* Select Box */
        .stSelectbox {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .stSelectbox > div > div {
            background: rgba(255, 255, 255, 0.05) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            color: white !important;
            font-size: 1.1rem !important;
            font-weight: 600 !important;
        }
        
        /* Condition Badges */
        .condition-container {
            display: flex;
            justify-content: center;
            gap: 1rem;
            margin: 1.5rem 0;
            flex-wrap: wrap;
        }
        
        .condition-badge {
            padding: 1rem 2rem;
            border-radius: 50px;
            font-weight: 700;
            font-size: 1.1rem;
            backdrop-filter: blur(10px);
            border: 2px solid;
            transition: all 0.3s ease;
        }
        
        .condition-badge:hover {
            transform: scale(1.05);
        }
        
        .badge-positive {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(220, 38, 38, 0.3));
            border-color: rgba(239, 68, 68, 0.5);
            color: #fecaca;
        }
        
        .badge-negative {
            background: linear-gradient(135deg, rgba(34, 197, 94, 0.2), rgba(22, 163, 74, 0.3));
            border-color: rgba(34, 197, 94, 0.5);
            color: #bbf7d0;
        }
        
        /* Risk Assessment Card */
        .risk-assessment {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(168, 85, 247, 0.15));
            border-radius: 28px;
            padding: 2.5rem;
            border: 2px solid rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(20px);
            box-shadow: 0 20px 60px rgba(168, 85, 247, 0.3);
        }
        
        .risk-score {
            font-size: 5rem;
            font-weight: 900;
            text-align: center;
            margin: 1rem 0;
            text-shadow: 0 0 40px currentColor;
        }
        
        .risk-label {
            text-align: center;
            font-size: 1.8rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 2px;
            margin-bottom: 1rem;
        }
        
        /* Expander */
        div[data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
        }
        
        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 50px;
            padding: 1rem 2.5rem;
            font-weight: 700;
            font-size: 1.1rem;
            transition: all 0.3s ease;
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        }
        
        .stButton > button:hover {
            transform: translateY(-3px);
            box-shadow: 0 15px 40px rgba(102, 126, 234, 0.6);
        }
        
        /* Info Box */
        .info-box {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(37, 99, 235, 0.15));
            border-left: 4px solid #3b82f6;
            padding: 1.5rem;
            border-radius: 16px;
            margin: 1rem 0;
            backdrop-filter: blur(10px);
        }
        
        /* Stats Grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin: 2rem 0;
        }
        
        /* Footer */
        .footer {
            text-align: center;
            padding: 3rem 0 2rem 0;
            color: rgba(255, 255, 255, 0.6);
            font-size: 0.95rem;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            margin-top: 4rem;
        }
        
        .footer-brand {
            font-size: 1.3rem;
            font-weight: 800;
            background: linear-gradient(135deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        
        /* Animations */
        @keyframes glow {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.7; }
        }
        
        .glow-effect {
            animation: glow 3s ease-in-out infinite;
        }
        
        /* Plotly Charts */
        .js-plotly-plot {
            border-radius: 20px;
            overflow: hidden;
        }
        
        /* Dataframe */
        .dataframe {
            background: rgba(255, 255, 255, 0.03) !important;
            border-radius: 16px !important;
        }
        
        /* Text Colors */
        .text-gradient {
            background: linear-gradient(135deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# =======================
# MODEL + DATA LOAD
# =======================
@st.cache_resource
def load_model_and_data(model_path="models/model.joblib", data_path="data/raw_test.csv"):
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
    
    return clf, raw_df

try:
    clf, raw_df = load_model_and_data()
except Exception as e:
    st.error(f"❌ Failed to load model or data: {e}")
    st.stop()

# =======================
# HERO HEADER
# =======================
st.markdown(
    """
    <div class="hero-header">
        <div style="font-size: 5rem; margin-bottom: 1rem;">🧠</div>
        <div class="hero-title">MediMind AI</div>
        <div class="hero-subtitle">Advanced Clinical Intelligence & Mortality Risk Assessment</div>
        <div class="hero-badges">
            <div class="hero-badge">🎯 AI-Powered Predictions</div>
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
        "<span style='font-size:1rem; font-weight:700; color:#f472b6;'>🔍 Select Patient ID</span>",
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
        title={'text': "<b>MORTALITY RISK SCORE</b>", 'font': {'size': 24, 'color': '#ffffff', 'family': 'Poppins'}},
        number={'suffix': "%", 'font': {'size': 56, 'color': risk_color, 'family': 'Poppins'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 2, 'tickcolor': "rgba(255,255,255,0.3)"},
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
        font={'color': "#ffffff", 'family': "Inter"}
    )
    
    st.plotly_chart(fig, use_container_width=True)

with colB:
    st.markdown(
        f"""
        <div class="risk-assessment">
            <div style="text-align: center; font-size: 3.5rem; margin-bottom: 1rem;">{risk_icon}</div>
            <div class="risk-label" style="color: {risk_color};">{risk_label}</div>
            <div class="risk-score" style="color: {risk_color};">{pred_proba:.1f}%</div>
            <div style="text-align: center; color: rgba(255,255,255,0.7); font-size: 1rem; margin-bottom: 1.5rem;">
                Predicted Mortality Probability
            </div>
            <div style="background: rgba(255,255,255,0.1); padding: 1.5rem; border-radius: 16px; text-align: center;">
                <div style="color: rgba(255,255,255,0.6); font-size: 0.9rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px;">
                    Clinical Classification
                </div>
                <div style="font-size: 1.3rem; font-weight: 800; color: {risk_color}; margin-top: 0.5rem;">
                    {'🚨 High Risk Patient' if pred_class == 1 else '✅ Standard Risk Patient'}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("<br><br>", unsafe_allow_html=True)

# =======================
# SHAP ANALYSIS
# =======================
st.markdown(
    """
    <div style='margin-bottom: 1.5rem;'>
        <div style='display: flex; align-items: center; gap: 0.7rem; margin-bottom: 1rem;'>
            <div style='font-size: 2rem;'>📊</div>
            <div style='font-family: Poppins, sans-serif; font-size: 1.8rem; font-weight: 700; color: #fff;'>
                Clinical Risk Factor Analysis
            </div>
        </div>
        <div class="info-box">
            <div style='font-size: 1.05rem; font-weight: 600; color: #fff; margin-bottom: 0.3rem;'>
                Key factors contributing to increased mortality risk
            </div>
            <span style="color: rgba(255,255,255,0.6); font-size: 0.95rem;">Powered by SHAP (SHapley Additive exPlanations)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

with st.spinner("🔄 Analyzing clinical factors..."):
    try:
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
        
        shap_df = pd.DataFrame({
            "Feature": [f.replace('_', ' ').title() for f in CLINICAL_FEATURES],
            "SHAP Value": shap_clinical,
            "Impact": np.abs(shap_clinical),
            "Feature Value": X_clinical
        })
        
        positive_df = shap_df[shap_df["SHAP Value"] > 0].sort_values(by="SHAP Value", ascending=True)
        
        if positive_df.shape[0] > 0:
            top_risk_factors = positive_df.tail(8)
            
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                y=top_risk_factors["Feature"],
                x=top_risk_factors["SHAP Value"],
                orientation='h',
                marker=dict(
                    color=top_risk_factors["SHAP Value"],
                    colorscale='Reds',
                    line=dict(color='rgba(255,255,255,0.2)', width=1)
                ),
                text=[f"+{val:.3f}" for val in top_risk_factors["SHAP Value"]],
                textposition='outside',
                textfont=dict(size=13, color='#ffffff', family='Inter', weight='bold'),
                hovertemplate='<b>%{y}</b><br>Risk Impact: +%{x:.4f}<br>Patient Value: %{customdata:.2f}<extra></extra>',
                customdata=top_risk_factors["Feature Value"]
            ))
            
            fig_bar.update_layout(
                title={
                    'text': "🔴 Risk Factors Contributing to Higher Mortality",
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': {'size': 18, 'color': '#ffffff', 'family': 'Poppins', 'weight': 'bold'}
                },
                xaxis_title="Risk Impact (SHAP Value)",
                height=450,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.02)",
                font=dict(family="Inter", size=13, color="#ffffff"),
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)', zeroline=False),
                yaxis=dict(showgrid=False, tickfont=dict(size=14), categoryorder='total ascending'),
                margin=dict(l=20, r=20, t=80, b=60),
                showlegend=False
            )
            
            st.plotly_chart(fig_bar, use_container_width=True)
            
            # Top Risk Factor Highlight
            top_risk = positive_df.nlargest(1, "SHAP Value").iloc[0]
            st.markdown(
                f"""
                <div style='background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(220, 38, 38, 0.15));
                            padding: 2rem; border-radius: 20px; border: 2px solid rgba(239, 68, 68, 0.4);
                            backdrop-filter: blur(10px); margin-top: 1.5rem;'>
                    <div style='color: rgba(255,255,255,0.7); font-weight: 700; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px;'>
                        🚨 Primary Risk Factor
                    </div>
                    <div style='font-size: 1.8rem; font-weight: 800; color: #bbf7d0; margin-bottom: 0.5rem;'>
                        No Significant Risk Factors Detected
                    </div>
                    <div style='color: rgba(255,255,255,0.7); font-size: 1.1rem;'>
                        This patient shows no clinical features with positive SHAP contributions to mortality risk.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
    
    except Exception as e:
        st.error(f"❌ Error computing SHAP values: {e}")

st.markdown("<br><br>", unsafe_allow_html=True)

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
            <div style='font-size: 2rem;'>💡</div>
            <div style='font-family: Poppins, sans-serif; font-size: 1.8rem; font-weight: 700; color: #fff;'>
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
        <div class="info-box" style="border-left: 4px solid #3b82f6; height: 100%;">
            <div style="font-size: 1.2rem; font-weight: 700; color: #60a5fa; margin-bottom: 1rem;">
                📖 How to Interpret Results
            </div>
            <ul style="color: rgba(255,255,255,0.8); line-height: 1.9; font-size: 0.98rem; margin: 0; padding-left: 1.3rem;">
                <li style="margin-bottom: 0.6rem;"><strong style="color: #93c5fd;">Risk Score:</strong> Higher percentages indicate greater mortality risk</li>
                <li style="margin-bottom: 0.6rem;"><strong style="color: #93c5fd;">SHAP Values:</strong> Show how each factor contributes to the prediction</li>
                <li style="margin-bottom: 0.6rem;"><strong style="color: #93c5fd;">Positive Impact:</strong> Factors that increase risk</li>
                <li><strong style="color: #93c5fd;">Population Comparison:</strong> Compare patient to overall population</li>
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
    
    recommendations.append("🔬 Consider additional diagnostic tests if clinically indicated")
    
    rec_html = "<br>".join([f"<div style='padding: 0.5rem 0; font-size: 0.98rem;'>{rec}</div>" for rec in recommendations])
    
    st.markdown(
        f"""
        <div class="info-box" style="border-left: 4px solid #a855f7; height: 100%;">
            <div style="font-size: 1.2rem; font-weight: 700; color: #c084fc; margin-bottom: 1rem;">
                🎯 Clinical Recommendations
            </div>
            <div style="color: rgba(255,255,255,0.8); line-height: 1.9;">
                {rec_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

#st.markdown("<br><br>", unsafe_allow_html=True)

# =======================
# DISCLAIMER
# =======================
st.markdown(
    """
    <div style='background: linear-gradient(135deg, rgba(245, 158, 11, 0.15), rgba(217, 119, 6, 0.1));
                border: 2px solid rgba(245, 158, 11, 0.3); border-radius: 20px; padding: 2rem;
                backdrop-filter: blur(10px);'>
        <div style='font-size: 1.2rem; font-weight: 700; color: #fbbf24; margin-bottom: 1rem;'>
            ⚠️ Clinical Disclaimer
        </div>
        <div style='color: rgba(255,255,255,0.85); line-height: 1.8; font-size: 0.98rem;'>
            This AI-powered tool is designed to <strong style='color: #fbbf24;'>support</strong> clinical decision-making, not replace it. 
            All predictions should be validated by qualified healthcare professionals. Treatment decisions must be 
            based on comprehensive clinical evaluation, patient history, and professional medical judgment.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
