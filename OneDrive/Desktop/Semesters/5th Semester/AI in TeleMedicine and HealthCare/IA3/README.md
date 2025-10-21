# VitalSense - Advanced Clinical Intelligence Platform

A modern, interactive dashboard for clinical decision support, mortality risk assessment, and lifespan prediction using tabular data and machine learning.

## Features
- Predicts patient mortality risk using clinical data
- Forecasts remaining lifespan in years using regression models
- SHAP explainability for model transparency
- Interactive patient selection and clinical profile view
- Population health statistics and comparison
- Clinical recommendations and insights
- Beautiful, responsive UI with dark mode and large, readable text

## Technologies Used
- Python 3.10+
- Streamlit (dashboard UI)
- scikit-learn (machine learning)
- SHAP (explainability)
- Plotly (visualizations)
- Pandas, NumPy (data processing)

## Setup Instructions
1. **Clone the repository:**
   ```sh
   git clone https://github.com/TrinaLynus011/VitalSense.git
   cd IA3
   ```
2. **Create and activate a virtual environment:**
   ```sh
   python -m venv AIteleMed
   AIteleMed\Scripts\activate  # Windows
   # or
   source AIteleMed/bin/activate  # Linux/Mac
   ```
3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```
4. **Run preprocessing and train the models:**
   ```sh
   python preprocess.py
   python train_tabular.py
   python train_lifespan.py
   ```
5. **Generate SHAP explanations:**
   ```sh
   python explain_tabular.py
   ```
6. **Launch the dashboard:**
   ```sh
   streamlit run dashboard_tabular.py
   ```

## File Structure
- `dashboard_tabular.py` — Main Streamlit dashboard
- `preprocess.py` — Data preprocessing script
- `train_tabular.py` — Model training script for mortality risk
- `train_lifespan.py` — Model training script for lifespan prediction
- `explain_tabular.py` — SHAP explainability script
- `requirements.txt` — Python dependencies
- `data/clinical_dataset.csv` — Example clinical dataset
- `models/model.joblib` — Trained mortality risk model
- `models/rf_lifespan.joblib` — Trained lifespan prediction model
- `models/scaler_lifespan.joblib` — Scaler for lifespan model

## How to Interpret Results
- **Risk Score:** Higher percentages indicate greater mortality risk
- **Lifespan Prediction:** Estimated remaining years of life based on patient profile
- **SHAP Values:** Show how each factor contributes to the prediction
- **Positive Impact:** Factors that increase risk
- **Population Comparison:** Compare patient to overall population

## Disclaimer
This tool is for research and clinical support only. All predictions should be validated by qualified healthcare professionals. Treatment decisions must be based on comprehensive clinical evaluation, patient history, and professional medical judgment.
