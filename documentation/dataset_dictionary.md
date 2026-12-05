# MandiMitra Dataset Dictionary

All timestamps use ISO-8601 (`YYYY-MM-DD`). Currency is Indian Rupees (`INR / ₹`). Standard weight unit is **Quintal** (`1 Quintal = 100 kg`; `1 Metric Tonne = 10 Quintals`).

## 1. `data/raw/markets.csv` (15 rows)
Reference metadata for 15 real Maharashtra APMC wholesale markets.
- `market_id` (string, PK): Unique market code (`MKT_MH_01`–`MKT_MH_15`).
- `market_name`, `state`, `district`, `taluka` (string): Official APMC and administrative hierarchy.
- `region_cluster` (string): Agro-trading zone (`North_MH`, `Western_MH`, `Marathwada`, `Vidarbha`, `Konkan_Metro`).
- `latitude`, `longitude` (float): Approximate WGS84 coordinates.
- `market_type` (string): `Primary_Assembly`, `Secondary_Regional`, or `Major_Terminal`.
- `operating_days` (string): Standard trading week (`Mon-Sat`).
- `is_active` (bool): Active status.

## 2. `data/raw/commodities.csv` (12 rows)
Master catalog of 12 Maharashtra agricultural commodities.
- `commodity_id` (string, PK): `COM_01`–`COM_12`.
- `commodity_name`, `category`, `crop_season`, `perishability` (string).
- `shelf_life_days` (int): Typical post-harvest/storage shelf life.
- `standard_unit` (string): `"Quintal"`.
- `is_msp_applicable` (bool): `True` only for CACP-mandated crops (Soybean, Cotton, Tur, Gram, Wheat, Maize).

## 3. `data/raw/market_commodity_coverage.csv` (262 rows)
Validates which `(market_id, commodity_id, variety)` combinations trade and their active calendar windows (`availability_start_month`, `availability_end_month`, `primary_harvest_season`, `is_regularly_traded`).

## 4. `data/raw/daily_market_observations.csv` (276,448 rows)
Central fact table. One row = `(observation_date, market_id, commodity_id, variety)`.
- `observation_id` (string, PK), `observation_date` (date, FK), `market_id` (FK), `commodity_id` (FK), `variety` (string), `quality_grade` (string).
- `arrivals_quantity` (float), `arrivals_unit` (`Metric Tonne` or `Quintal`), `arrivals_quintals` (standardized float).
- `min_price_rs_per_quintal`, `modal_price_rs_per_quintal`, `max_price_rs_per_quintal` (float; strictly `0 < min <= modal <= max`).
- `traded_quantity` (float), `traded_quantity_unit` (`Quintal`): Auctioned volume (distinct from arrivals).
- `data_source` (`SYNTHETIC_MANDIMITRA_SIM_V1`), `is_synthetic` (`True`), `data_quality_flag` (`VALID`).

## 5. `data/noisy/daily_market_observations_noisy.csv` (275,242 rows)
Noisy ETL test variant with controlled missing prices, missing arrivals, inconsistent unit labels, invalid price/arrival entries, dropped reporting days, and business-key duplicates (~4.81% defective rows).

## 6. `data/raw/origins.csv` (12 rows) & `data/raw/market_routes.csv` (234 rows)
Farmer collection points and feasible routes across 3 vehicle classes (`Pickup_1T`, `Tempo_3.5T`, `Truck_10T`) with distance (`Haversine * 1.24`), travel hours, trip cost, and per-quintal loading/unloading/other charges.

## 7. `data/raw/market_operating_calendar.csv` (27,390 rows)
Daily operational status across 15 markets × 1,826 days, capturing Sundays, national/Maharashtra festivals, and localized weather/bandh closures.

## 8. `data/raw/daily_weather_data.csv` (23,738 rows)
Synthetic district-level daily weather (`rainfall_mm`, `temperature_min_c`, `temperature_max_c`, `humidity_percent`, `weather_condition`) across 13 districts × 1,826 days (`is_synthetic = True`).

## 9. `data/raw/msp_reference.csv` (30 rows)
Published Government of India (CACP/DFPD/MoA&FW) MSP values (₹/qtl) for 2021–22 through 2025–26 for the 6 MSP-applicable commodities. Policy benchmark only.

## 10. `data/raw/synthetic_event_ground_truth.csv` (196 rows)
Planted market shocks (`PRICE_SPIKE`, `PRICE_CRASH`, `ARRIVAL_SURGE`, `ARRIVAL_DROP`, `ABNORMAL_SPREAD`) with `injected_value` and `baseline_value` for anomaly detection evaluation. Never use as ML input features.
