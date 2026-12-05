# Synthetic Data Generation Methodology

1. **Spatial-Temporal Price Process:** Each commodity evolves via a mean-reverting AR(1) / Ornstein-Uhlenbeck process in log-price space with annual drift (3.8%–6.8%), cosine seasonality aligned to Indian crop calendars, and a distance-decay Cholesky correlation matrix across the 15 APMCs (`near_r ~ 0.84` for Lasalgaon–Pimpalgaon Baswant; `far_r ~ 0.67` for Lasalgaon–Nagpur).
2. **Seasonal Arrivals & Price-Arrival Elasticity:** Daily arrivals follow log-normal distributions modulated by harvest-season pulses, day-of-week auction patterns (Mon/Thu heavier), and flagship mandi capacity multipliers. Arrivals exert probabilistic inverse pressure on modal prices with commodity-specific elasticity (e.g., Tomato 0.28, Onion 0.22, Wheat 0.06).
3. **Variety & Quality Premiums:** Time-varying multiplicative premiums distinguish varieties (e.g., Sharbati vs Lokwan wheat; Bhagwa vs Ganesh pomegranate). Daily min/max spreads scale with perishability and volatility while strictly preserving `min <= modal <= max`.
4. **Controlled Event Injection:** 196 localized multi-day shocks are injected into the clean dataset and recorded in `synthetic_event_ground_truth.csv`.
5. **Noisy ETL Variant:** A separate copy injects ~4.81% controlled data-quality defects without corrupting the clean analytical baseline.
