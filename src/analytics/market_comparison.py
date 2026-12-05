import pandas as pd
from src.analytics.arrival_analysis import classify_supply_pressure


def compare_markets_for_commodity(df: pd.DataFrame, commodity_name: str) -> pd.DataFrame:
    """Compare all active Maharashtra markets trading a given commodity on their latest dates."""
    sub = df[df["commodity_name"] == commodity_name]
    if sub.empty:
        return pd.DataFrame()

    rows = []
    for (mkt_id, mkt_name, dist), grp in sub.groupby(["market_id", "market_name", "district"]):
        daily = (
            grp.groupby("observation_date", as_index=False)
            .agg(
                min_price=("min_price_rs_per_quintal", "min"),
                modal_price=("modal_price_rs_per_quintal", "mean"),
                max_price=("max_price_rs_per_quintal", "max"),
                arrivals_quintals=("arrivals_quintals", "sum"),
            )
            .sort_values("observation_date")
        )
        latest = daily.iloc[-1]
        latest_date = latest["observation_date"]

        week_ago = daily[daily["observation_date"] <= latest_date - pd.Timedelta(days=7)]
        prev_modal = float(week_ago.iloc[-1]["modal_price"]) if not week_ago.empty else float(latest["modal_price"])
        weekly_chg = ((float(latest["modal_price"]) - prev_modal) / prev_modal * 100.0) if prev_modal > 0 else 0.0

        avg_30d_arr = float(daily.tail(30)["arrivals_quintals"].mean())
        supply_pressure = classify_supply_pressure(float(latest["arrivals_quintals"]), avg_30d_arr)

        rows.append({
            "market_id": mkt_id,
            "market_name": mkt_name,
            "district": dist,
            "latest_date": latest_date.strftime("%Y-%m-%d"),
            "min_price": round(float(latest["min_price"]), 2),
            "modal_price": round(float(latest["modal_price"]), 2),
            "max_price": round(float(latest["max_price"]), 2),
            "weekly_change_pct": round(weekly_chg, 2),
            "arrivals_tonnes": round(float(latest["arrivals_quintals"]) / 10.0, 2),
            "supply_pressure": supply_pressure,
        })

    return pd.DataFrame(rows).sort_values("modal_price", ascending=False).reset_index(drop=True)