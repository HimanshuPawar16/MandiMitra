# Assumptions, Limitations & Real-Data Swap Guide

## Key Assumptions
1. **Synthetic Observations:** All daily prices, arrivals, traded quantities, weather logs, route freight charges, and anomaly events are programmatically simulated (`is_synthetic = True`) and must never be presented as official government records.
2. **MSP Benchmark Role:** Official CACP MSP values in `msp_reference.csv` represent government policy benchmarks, not guaranteed mandi auction prices.
3. **Road Distance & Freight:** Estimated via Haversine distance × `1.24` Maharashtra road detour factor and standard rural vehicle freight tiers.
4. **No Data Leakage:** Forecasting models must use strictly chronological splits (e.g., 2021–2024 train, 2025 test) and lag/rolling features computed solely from past observations (`t-1`, `t-7`, `t-30`).

## Replacing Synthetic Data with Live AGMARKNET / e-NAM Feeds
1. Fetch daily mandi records from `data.gov.in` (AGMARKNET Resource ID `9ef84268-d588-465a-a308-a864a43d0070`) or e-NAM exports.
2. Map text fields (`Market`, `Commodity`) to `market_id` and `commodity_id` using `markets.csv` and `commodities.csv`.
3. Standardize arrivals (`Metric Tonne * 10 = Quintal`) and set `is_synthetic = False`, `data_source = "AGMARKNET_DATAGOV_API"`.
4. All downstream ML pipelines, Smart Mandi Finder logic, and dashboards work with zero schema changes.
