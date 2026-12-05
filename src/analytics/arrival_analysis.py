from typing import Dict, Any, Optional
import pandas as pd

from config import settings
from src.utils.formatting import format_pct


def classify_supply_pressure(current_arrivals: float, avg_30d: float) -> str:
    """Classify market supply conditions relative to 30-day historical arrivals."""
    if avg_30d <= 0:
        return "Normal Supply"
    ratio = current_arrivals / avg_30d
    if ratio >= settings.SUPPLY_HIGH_RATIO:
        return "High Supply Pressure"
    if ratio <= settings.SUPPLY_LOW_RATIO:
        return "Low Supply Pressure"
    return "Normal Supply"


def get_arrival_trend(
    df: pd.DataFrame,
    commodity_name: str,
    market_name: Optional[str] = None,
    days: int = 90,
) -> pd.DataFrame:
    """Return daily arrivals (quintals & tonnes), rolling averages, and modal price."""
    sub = df[df["commodity_name"] == commodity_name].copy()
    if market_name and market_name != "All Markets":
        sub = sub[sub["market_name"] == market_name]
    if sub.empty:
        return pd.DataFrame()

    daily = (
        sub.groupby("observation_date", as_index=False)
        .agg(
            arrivals_quintals=("arrivals_quintals", "sum"),
            modal_price=("modal_price_rs_per_quintal", "mean"),
        )
        .sort_values("observation_date")
    )
    daily["arrivals_tonnes"] = (daily["arrivals_quintals"] / 10.0).round(2)
    daily["arrival_avg_7d"] = daily["arrivals_quintals"].rolling(7, min_periods=1).mean()
    daily["arrival_avg_30d"] = daily["arrivals_quintals"].rolling(30, min_periods=1).mean()

    if days and days > 0:
        cutoff = daily["observation_date"].max() - pd.Timedelta(days=days)
        daily = daily[daily["observation_date"] >= cutoff]

    return daily.reset_index(drop=True)


def get_arrival_summary(
    df: pd.DataFrame,
    commodity_name: str,
    market_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize latest arrivals, supply pressure, and cautious price-arrival interpretation."""
    daily = get_arrival_trend(df, commodity_name, market_name, days=90)
    if daily.empty:
        return {}

    latest = daily.iloc[-1]
    arr_now_qtl = float(latest["arrivals_quintals"])
    arr_now_mt = arr_now_qtl / 10.0
    avg_7d_qtl = float(daily.tail(7)["arrivals_quintals"].mean())
    avg_30d_qtl = float(daily.tail(30)["arrivals_quintals"].mean())

    arr_vs_7d_pct = ((arr_now_qtl - avg_7d_qtl) / avg_7d_qtl * 100.0) if avg_7d_qtl > 0 else 0.0
    arr_vs_30d_pct = ((arr_now_qtl - avg_30d_qtl) / avg_30d_qtl * 100.0) if avg_30d_qtl > 0 else 0.0

    # Weekly price movement alongside arrivals
    latest_date = latest["observation_date"]
    week_ago = daily[daily["observation_date"] <= latest_date - pd.Timedelta(days=7)]
    prev_p = float(week_ago.iloc[-1]["modal_price"]) if not week_ago.empty else float(latest["modal_price"])
    price_chg_7d = ((float(latest["modal_price"]) - prev_p) / prev_p * 100.0) if prev_p > 0 else 0.0

    supply_pressure = classify_supply_pressure(arr_now_qtl, avg_30d_qtl)
    loc_label = market_name if (market_name and market_name != "All Markets") else "Maharashtra APMCs"

    finding = (
        f"{commodity_name} arrivals in {loc_label} reached {arr_now_mt:,.1f} tonnes "
        f"({format_pct(arr_vs_30d_pct)} vs 30-day average)."
    )
    if supply_pressure == "High Supply Pressure" and price_chg_7d < -1.0:
        interpretation = (
            f"Arrivals are significantly above average while weekly prices moved {format_pct(price_chg_7d)}. "
            "Increased market supply may be contributing to downward price pressure."
        )
        action = "Check alternative nearby mandis with lower arrival congestion before dispatching."
    elif supply_pressure == "Low Supply Pressure" and price_chg_7d > 1.0:
        interpretation = (
            f"Arrivals are below historical levels while weekly prices moved {format_pct(price_chg_7d)}. "
            "Tighter market supply may be supporting firmer prices."
        )
        action = "Favorable supply conditions—verify net realization after transport costs."
    else:
        interpretation = (
            f"Market supply is currently classified as {supply_pressure}, with weekly price movement of {format_pct(price_chg_7d)}."
        )
        action = "Monitor daily arrival inflows alongside short-term price forecasts."

    return {
        "commodity_name": commodity_name,
        "market_name": loc_label,
        "latest_date": latest_date.strftime("%Y-%m-%d"),
        "arrivals_quintals": round(arr_now_qtl, 2),
        "arrivals_tonnes": round(arr_now_mt, 2),
        "avg_7d_tonnes": round(avg_7d_qtl / 10.0, 2),
        "avg_30d_tonnes": round(avg_30d_qtl / 10.0, 2),
        "arrival_vs_7d_pct": round(arr_vs_7d_pct, 2),
        "arrival_vs_30d_pct": round(arr_vs_30d_pct, 2),
        "weekly_price_change_pct": round(price_chg_7d, 2),
        "supply_pressure": supply_pressure,
        "finding": finding,
        "interpretation": interpretation,
        "action": action,
    }