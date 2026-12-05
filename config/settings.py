from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_NOISY_DIR = BASE_DIR / "data" / "noisy"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models" / "saved_models"
REPORTS_DIR = BASE_DIR / "reports"

# Raw dataset paths
MARKETS_FILE = DATA_RAW_DIR / "markets.csv"
COMMODITIES_FILE = DATA_RAW_DIR / "commodities.csv"
COVERAGE_FILE = DATA_RAW_DIR / "market_commodity_coverage.csv"
OBSERVATIONS_FILE = DATA_RAW_DIR / "daily_market_observations.csv"
NOISY_OBSERVATIONS_FILE = DATA_NOISY_DIR / "daily_market_observations_noisy.csv"
ORIGINS_FILE = DATA_RAW_DIR / "origins.csv"
ROUTES_FILE = DATA_RAW_DIR / "market_routes.csv"
CALENDAR_FILE = DATA_RAW_DIR / "market_operating_calendar.csv"
WEATHER_FILE = DATA_RAW_DIR / "daily_weather_data.csv"
MSP_FILE = DATA_RAW_DIR / "msp_reference.csv"
EVENTS_GROUND_TRUTH_FILE = DATA_RAW_DIR / "synthetic_event_ground_truth.csv"

# Processed dataset paths
CLEANED_OBSERVATIONS_FILE = DATA_PROCESSED_DIR / "cleaned_market_observations.csv"

# Business & analytical thresholds
SUPPLY_HIGH_RATIO = 1.25      # Arrivals > 25% above 30-day avg -> High Supply Pressure
SUPPLY_LOW_RATIO = 0.75       # Arrivals < 25% below 30-day avg -> Low Supply Pressure
ANOMALY_Z_THRESHOLD = 3.0     # Rolling Z-score cutoff
FORECAST_TRAIN_END = "2024-12-31"
FORECAST_TEST_START = "2025-01-01"