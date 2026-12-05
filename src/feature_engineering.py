import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "market_code",
    "commodity_code",
    "lag_1_price",
    "lag_3_price",
    "lag_7_price",
    "rolling_avg_7d",
    "rolling_avg_30d",
    "rolling_std_7d",
    "rolling_std_30d",
    "price_change_1d",
    "price_change_7d",
    "price_change_30d",
    "arrival_today_qtl",
    "arrival_avg_7d",
    "arrival_avg_30d",
    "arrival_ratio_30d",
    "month",
    "weekday",
    "month_sin",
    "month_cos",
]


def aggregate_daily_market_commodity(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate variety-level observations to daily (market_id, commodity_id) series."""
    daily = (
        df.groupby(["market_id", "market_name", "commodity_id", "commodity_name", "observation_date"], as_index=False)
        .agg(
            modal_price=("modal_price_rs_per_quintal", "mean"),
            min_price=("min_price_rs_per_quintal", "min"),
            max_price=("max_price_rs_per_quintal", "max"),
            arrivals_quintals=("arrivals_quintals", "sum"),
        )
        .sort_values(["market_id", "commodity_id", "observation_date"])
        .reset_index(drop=True)
    )
    return daily


def build_forecasting_features(daily_df: pd.DataFrame, market_map: dict, commodity_map: dict) -> pd.DataFrame:
    """
    Build strictly past-only features at day t to predict next trading day's modal_price (t+1).
    No future information is ever used in any feature column.
    """
    df = daily_df.sort_values(["market_id", "commodity_id", "observation_date"]).copy()
    grp = df.groupby(["market_id", "commodity_id"])

    # Categorical encodings
    df["market_code"] = df["market_id"].map(market_map).astype(int)
    df["commodity_code"] = df["commodity_id"].map(commodity_map).astype(int)

    # Price lags & rolling windows (all known at end of day t)
    df["lag_1_price"] = df["modal_price"]
    df["lag_3_price"] = grp["modal_price"].shift(2)
    df["lag_7_price"] = grp["modal_price"].shift(6)

    df["rolling_avg_7d"] = grp["modal_price"].transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["rolling_avg_30d"] = grp["modal_price"].transform(lambda s: s.rolling(30, min_periods=7).mean())
    df["rolling_std_7d"] = grp["modal_price"].transform(lambda s: s.rolling(7, min_periods=3).std()).fillna(0.0)
    df["rolling_std_30d"] = grp["modal_price"].transform(lambda s: s.rolling(30, min_periods=7).std()).fillna(0.0)

    df["price_change_1d"] = grp["modal_price"].pct_change(1).fillna(0.0)
    df["price_change_7d"] = grp["modal_price"].pct_change(7).fillna(0.0)
    df["price_change_30d"] = grp["modal_price"].pct_change(30).fillna(0.0)

    # Arrival features (known on day t)
    df["arrival_today_qtl"] = df["arrivals_quintals"]
    df["arrival_avg_7d"] = grp["arrivals_quintals"].transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["arrival_avg_30d"] = grp["arrivals_quintals"].transform(lambda s: s.rolling(30, min_periods=7).mean())
    df["arrival_ratio_30d"] = (df["arrival_today_qtl"] / df["arrival_avg_30d"].replace(0, np.nan)).fillna(1.0).clip(0.2, 4.0)

    # Calendar / seasonality features
    df["month"] = df["observation_date"].dt.month
    df["weekday"] = df["observation_date"].dt.weekday
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # Target: next trading day's modal price (t+1)
    df["target_next_price"] = grp["modal_price"].shift(-1)

    return df