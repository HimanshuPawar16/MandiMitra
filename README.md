# MandiMitra – AI-Driven Agricultural Market Intelligence & Decision Support System

MandiMitra converts Indian APMC mandi data into clear, actionable selling decisions for farmers, FPOs, and traders across Maharashtra (15 APMCs, 12 commodities, 2021–2025).

## Quick Start

### Windows
Double-click `run.bat` (or run `run.bat` in Command Prompt). It automatically creates `.venv`, installs dependencies, verifies the saved ML model, and opens the app in your browser.

### Linux / macOS
    chmod +x run.sh
    ./run.sh

### Run Automated Tests
    pytest -v

## Key Modules
1. **Market Overview** – Live KPIs, rising/falling markets, and top daily insights.
2. **Commodity Intelligence** – Price trends, volatility, MSP policy benchmarks, and cross-mandi comparison.
3. **Smart Mandi Finder** – Calculates trips, transport, handling, and **Estimated Net Realization**.
4. **Price Forecasting** – 7-day Random Forest modal price forecast vs. 7-day Moving Average baseline (chronological 2021–2024 train / 2025 test).
5. **Arrival Intelligence** – Daily arrivals and Low / Normal / High Supply Pressure.
6. **Market Alerts** – 30-day lagged Rolling Z-score + IQR anomaly detection.
7. **Recommendations** – Combined 3-level decision cards (*Finding -> Interpretation -> Action*).
8. **Ask MandiMitra** – Plain-English Q&A backed directly by Pandas calculations.

> **Data Notice:** Historical prices, arrivals, weather, routes, and anomaly events are synthetically generated (`is_synthetic = True`) to mirror AGMARKNET/e-NAM formats. Official CACP MSP values are included strictly as policy benchmarks, not guaranteed auction prices.
