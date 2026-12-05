from typing import Dict, Any
import pandas as pd

REQUIRED_COLUMNS = [
    "observation_date",
    "market_id",
    "commodity_id",
    "variety",
    "arrivals_quantity",
    "arrivals_unit",
    "arrivals_quintals",
    "min_price_rs_per_quintal",
    "modal_price_rs_per_quintal",
    "max_price_rs_per_quintal",
]

VALID_ARRIVAL_UNITS = {"Metric Tonne", "Quintal"}


def validate_market_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Run data-quality checks on a daily market observations DataFrame."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return {"is_valid": False, "missing_columns": missing_cols}

    dup_count = int(
        df.duplicated(subset=["observation_date", "market_id", "commodity_id", "variety"]).sum()
    )
    missing_prices = int(
        df[["min_price_rs_per_quintal", "modal_price_rs_per_quintal", "max_price_rs_per_quintal"]]
        .isna()
        .any(axis=1)
        .sum()
    )
    missing_arrivals = int(df["arrivals_quintals"].isna().sum())

    non_positive_prices = int(
        (
            (df["min_price_rs_per_quintal"] <= 0)
            | (df["modal_price_rs_per_quintal"] <= 0)
            | (df["max_price_rs_per_quintal"] <= 0)
        )
        .fillna(False)
        .sum()
    )
    invalid_price_order = int(
        (
            (df["min_price_rs_per_quintal"] > df["modal_price_rs_per_quintal"])
            | (df["modal_price_rs_per_quintal"] > df["max_price_rs_per_quintal"])
        )
        .fillna(False)
        .sum()
    )
    negative_arrivals = int((df["arrivals_quintals"] < 0).fillna(False).sum())
    inconsistent_units = int((~df["arrivals_unit"].isin(VALID_ARRIVAL_UNITS)).sum())

    total_issues = (
        dup_count
        + missing_prices
        + missing_arrivals
        + non_positive_prices
        + invalid_price_order
        + negative_arrivals
        + inconsistent_units
    )

    return {
        "is_valid": total_issues == 0,
        "total_rows": len(df),
        "duplicate_rows": dup_count,
        "missing_price_rows": missing_prices,
        "missing_arrival_rows": missing_arrivals,
        "non_positive_price_rows": non_positive_prices,
        "invalid_price_order_rows": invalid_price_order,
        "negative_arrival_rows": negative_arrivals,
        "inconsistent_unit_rows": inconsistent_units,
        "total_issues": total_issues,
    }