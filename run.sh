#!/usr/bin/env bash
set -e
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
if [ ! -f "models/saved_models/rf_price_forecaster.joblib" ]; then
  .venv/bin/python -m src.models.forecasting
fi
.venv/bin/streamlit run app.py
