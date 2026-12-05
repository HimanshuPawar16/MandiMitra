import pandas as pd
import numpy as np

from config import settings
from src.data_loader import load_observations
from src.validation import validate_market_data

UNIT_MAP = {
    "mt": "Metric Tonne",
    "metric tonne": "Metric Tonne",
    "metric_tonne": "Metric Tonne",
    "tonnes": "Metric Tonne",
    "tonne": "Metric Tonne",
    "qtl": "Quintal",
    "quintal": "Quintal",
    "quintals": "Quintal",
}


def standardize_units(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize messy arrival unit strings to 'Metric Tonne' or 'Quintal'."""
    out = df.copy()
    normalized = out["arrivals_unit"].astype(str).str.strip().str.lower().map(UNIT_MAP)
    out["arrivals_unit"] = normalized.fillna("Quintal")
    return out


def clean_market_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw/noisy daily mandi observations:
      1. Parse dates and sort chronologically per (market, commodity, variety).
      2. Remove duplicate business keys.
      3. Standardize arrival unit labels.
      4. Remove negative/zero prices and negative arrivals.
      5. Repair swapped min/max prices where modal lies between them; drop irreparable rows.
      6. Impute isolated missing prices/arrivals using past-only forward-fill (no future leakage).
    """
    out = df.copy()
    out["observation_date"] = pd.to_datetime(out["observation_date"], errors="coerce")
    out = out.dropna(subset=["observation_date", "market_id", "commodity_id", "variety"])

    # 1. Standardize units
    out = standardize_units(out)

    # 2. Sort chronologically & drop business-key duplicates (keep first valid record)
    out = out.sort_values(["market_id", "commodity_id", "variety", "observation_date"])
    out = out.drop_duplicates(
        subset=["observation_date", "market_id", "commodity_id", "variety"],
        keep="first",
    )

    # 3. Null out impossible negative/zero values so they can be cleanly handled
    price_cols = ["min_price_rs_per_quintal", "modal_price_rs_per_quintal", "max_price_rs_per_quintal"]
    for col in price_cols:
        out.loc[out[col] <= 0, col] = np.nan
    out.loc[out["arrivals_quintals"] < 0, ["arrivals_quantity", "arrivals_quintals"]] = np.nan

    # 4. Fix swapped min_price and max_price (e.g., min > max from data entry error)
    swapped_mask = out["min_price_rs_per_quintal"] > out["max_price_rs_per_quintal"]
    if swapped_mask.any():
        tmp = out.loc[swapped_mask, "min_price_rs_per_quintal"].copy()
        out.loc[swapped_mask, "min_price_rs_per_quintal"] = out.loc[swapped_mask, "max_price_rs_per_quintal"]
        out.loc[swapped_mask, "max_price_rs_per_quintal"] = tmp

    # 5. Past-only forward-fill within each (market, commodity, variety) series (max 3 days)
    group_cols = ["market_id", "commodity_id", "variety"]
    for col in price_cols + ["arrivals_quintals", "arrivals_quantity"]:
        out[col] = out.groupby(group_cols)[col].ffill(limit=3)

    # Drop any rows that still have missing essential values
    out = out.dropna(subset=price_cols + ["arrivals_quintals"])

    # 6. Enforce strict price ordering: min <= modal <= max
    out["min_price_rs_per_quintal"] = np.minimum(
        out["min_price_rs_per_quintal"], out["modal_price_rs_per_quintal"]
    )
    out["max_price_rs_per_quintal"] = np.maximum(
        out["max_price_rs_per_quintal"], out["modal_price_rs_per_quintal"]
    )

    # 7. Ensure arrivals_quantity matches standardized arrivals_quintals
    is_mt = out["arrivals_unit"] == "Metric Tonne"
    out["arrivals_quantity"] = np.where(
        is_mt, np.round(out["arrivals_quintals"] / 10.0, 3), np.round(out["arrivals_quintals"], 2)
    )
    out["data_quality_flag"] = "CLEANED"

    return out.sort_values(["observation_date", "market_id", "commodity_id", "variety"]).reset_index(drop=True)


if __name__ == "__main__":
    print("Loading noisy observations for ETL verification...")
    noisy_df = load_observations(enriched=False, use_noisy=True)
    before = validate_market_data(noisy_df)
    print("\n--- BEFORE CLEANING (Noisy Dataset) ---")
    for k, v in before.items():
        print(f"  {k}: {v}")

    cleaned_df = clean_market_data(noisy_df)
    after = validate_market_data(cleaned_df)
    print("\n--- AFTER CLEANING ---")
    for k, v in after.items():
        print(f"  {k}: {v}")

    settings.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(settings.CLEANED_OBSERVATIONS_FILE, index=False)
    print(f"\nSaved cleaned dataset to: {settings.CLEANED_OBSERVATIONS_FILE}")