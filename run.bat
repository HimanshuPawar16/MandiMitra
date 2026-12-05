@echo off
if not exist ".venv" (
  python -m venv .venv
  .venv\Scripts\pip install -r requirements.txt
)
if not exist "models\saved_models\rf_price_forecaster.joblib" (
  .venv\Scripts\python -m src.models.forecasting
)
.venv\Scripts\streamlit run app.py
pause
