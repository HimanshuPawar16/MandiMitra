# Relational Architecture & Entity Relationships

- `markets (1) ──< (N) market_commodity_coverage (N) >── (1) commodities`
- `markets (1) ──< (N) market_operating_calendar`
- `markets (1) ──< (N) daily_market_observations (N) >── (1) commodities`
- `(market_id, commodity_id, variety)` in `daily_market_observations` strictly references `market_commodity_coverage`
- `(market_id, observation_date)` in `daily_market_observations` strictly references operational rows in `market_operating_calendar`
- `origins (1) ──< (N) market_routes (N) >── (1) markets`
- `commodities (1) ──< (N) msp_reference` (only where `is_msp_applicable = True`)
- `daily_weather_data` joins on `(date, district)` via `markets.district`
- `synthetic_event_ground_truth` joins on `(event_date, market_id, commodity_id, variety)` strictly for offline anomaly evaluation
