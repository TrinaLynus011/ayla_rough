# MediMind AI - Clinical Intelligence Dashboard

A modern, interactive dashboard for clinical decision support and patient risk assessment using tabular data and machine learning.

## Features
- Predicts patient mortality risk using clinical data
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
   git clone <your-repo-url>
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
4. **Run preprocessing and train the model:**
   ```sh
   python preprocess.py
   python train_tabular.py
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
- `train_tabular.py` — Model training script
- `explain_tabular.py` — SHAP explainability script
- `requirements.txt` — Python dependencies
- `data/clinical_dataset.csv` — Example clinical dataset

## How to Interpret Results
- **Risk Score:** Higher percentages indicate greater mortality risk
- **SHAP Values:** Show how each factor contributes to the prediction
- **Positive Impact:** Factors that increase risk
- **Population Comparison:** Compare patient to overall population

## Disclaimer
This tool is for research and clinical support only. All predictions should be validated by qualified healthcare professionals. Treatment decisions must be based on comprehensive clinical evaluation, patient history, and professional medical judgment.

---

For questions or contributions, please open an issue or pull request on GitHub.
