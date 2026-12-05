from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from src.utils.formatting import format_inr, format_pct


def get_price_trend(
    df: pd.DataFrame,
    commodity_name: str,
    market_name: Optional[str] = None,
    days: int = 30,
) -> pd.DataFrame:
    """Return daily aggregated min/modal/max prices and arrivals for a commodity (and optional market)."""
    sub = df[df["commodity_name"] == commodity_name].copy()
    if market_name and market_name != "All Markets":
        sub = sub[sub["market_name"] == market_name]
    if sub.empty:
        return pd.DataFrame()

    daily = (
        sub.groupby("observation_date", as_index=False)
        .agg(
            min_price=("min_price_rs_per_quintal", "min"),
            modal_price=("modal_price_rs_per_quintal", "mean"),
            max_price=("max_price_rs_per_quintal", "max"),
            arrivals_quintals=("arrivals_quintals", "sum"),
        )
        .sort_values("observation_date")
    )
    daily["rolling_avg_7d"] = daily["modal_price"].rolling(7, min_periods=1).mean()
    daily["rolling_avg_30d"] = daily["modal_price"].rolling(30, min_periods=1).mean()

    if days and days > 0:
        cutoff = daily["observation_date"].max() - pd.Timedelta(days=days)
        daily = daily[daily["observation_date"] >= cutoff]

    return daily.reset_index(drop=True)


def get_commodity_price_summary(
    df: pd.DataFrame,
    commodity_name: str,
    market_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute current price KPIs and a 3-level plain-English interpretation."""
    daily = get_price_trend(df, commodity_name, market_name, days=90)
    if daily.empty:
        return {}

    latest = daily.iloc[-1]
    latest_date = latest["observation_date"]
    modal_now = float(latest["modal_price"])
    min_now = float(latest["min_price"])
    max_now = float(latest["max_price"])

    # Previous week (~7 calendar days ago) and 30-day average
    week_ago_rows = daily[daily["observation_date"] <= latest_date - pd.Timedelta(days=7)]
    modal_7d_ago = float(week_ago_rows.iloc[-1]["modal_price"]) if not week_ago_rows.empty else modal_now
    pct_change_7d = ((modal_now - modal_7d_ago) / modal_7d_ago * 100.0) if modal_7d_ago > 0 else 0.0

    last_30 = daily.tail(30)
    avg_30d = float(last_30["modal_price"].mean())
    vs_30d_pct = ((modal_now - avg_30d) / avg_30d * 100.0) if avg_30d > 0 else 0.0

    # Volatility = Coefficient of Variation (%) over last 30 observations
    vol_pct = float(last_30["modal_price"].std() / avg_30d * 100.0) if len(last_30) > 2 and avg_30d > 0 else 0.0
    if vol_pct >= 12.0:
        volatility_label = "High"
    elif vol_pct >= 5.0:
        volatility_label = "Moderate"
    else:
        volatility_label = "Low"

    if pct_change_7d >= 2.0:
        price_condition = "Increasing"
    elif pct_change_7d <= -2.0:
        price_condition = "Decreasing"
    else:
        price_condition = "Stable"

    loc_label = market_name if (market_name and market_name != "All Markets") else "Maharashtra APMCs"

    finding = (
        f"{commodity_name} modal price in {loc_label} is {format_inr(modal_now)}/q "
        f"({format_pct(pct_change_7d)} over the last 7 days)."
    )
    interpretation = (
        f"Current price is {format_pct(vs_30d_pct)} relative to the 30-day average ({format_inr(avg_30d)}/q) "
        f"with {volatility_label.lower()} volatility ({vol_pct:.1f}%)."
    )
    if price_condition == "Increasing":
        action = "Momentum is positive—compare net realization across nearby mandis and check the 7-day forecast before selling."
    elif price_condition == "Decreasing":
        action = "Prices have softened recently—check arrival pressure and transport costs to protect net earnings."
    else:
        action = "Prices are relatively steady—focus on minimizing transport and handling costs via Smart Mandi Finder."

    return {
        "commodity_name": commodity_name,
        "market_name": loc_label,
        "latest_date": latest_date.strftime("%Y-%m-%d"),
        "min_price": round(min_now, 2),
        "modal_price": round(modal_now, 2),
        "max_price": round(max_now, 2),
        "pct_change_7d": round(pct_change_7d, 2),
        "avg_30d": round(avg_30d, 2),
        "vs_30d_pct": round(vs_30d_pct, 2),
        "volatility_pct": round(vol_pct, 2),
        "volatility_label": volatility_label,
        "price_condition": price_condition,
        "finding": finding,
        "interpretation": interpretation,
        "action": action,
    }


def get_market_overview_kpis(df: pd.DataFrame, commodity_name: Optional[str] = None) -> Dict[str, Any]:
    """Generate homepage KPI cards and top plain-English insights."""
    sub = df if (not commodity_name or commodity_name == "All Commodities") else df[df["commodity_name"] == commodity_name]
    if sub.empty:
        return {}

    latest_date = sub["observation_date"].max()
    recent_window = sub[sub["observation_date"] >= latest_date - pd.Timedelta(days=14)]

    # Latest vs 7-days-ago per market
    rising_mkts = 0
    falling_mkts = 0
    for _, grp in recent_window.groupby("market_name"):
        daily = grp.groupby("observation_date")["modal_price_rs_per_quintal"].mean().sort_index()
        if len(daily) < 2:
            continue
        now_p = daily.iloc[-1]
        prev_p = daily.iloc[max(0, len(daily) - 7)]
        chg = (now_p - prev_p) / prev_p * 100.0 if prev_p > 0 else 0.0
        if chg >= 1.5:
            rising_mkts += 1
        elif chg <= -1.5:
            falling_mkts += 1

    latest_day_df = sub[sub["observation_date"] == latest_date]
    avg_modal = float(latest_day_df["modal_price_rs_per_quintal"].mean()) if not latest_day_df.empty else float(
        sub["modal_price_rs_per_quintal"].tail(100).mean()
    )

    # Top 4 commodity insights across the full dataset
    insights: List[Dict[str, str]] = []
    for com in sorted(df["commodity_name"].unique())[:6]:
        summary = get_commodity_price_summary(df, com)
        if summary:
            insights.append({
                "commodity": com,
                "condition": summary["price_condition"],
                "pct_change_7d": summary["pct_change_7d"],
                "summary": summary["finding"],
            })
    insights.sort(key=lambda x: abs(x["pct_change_7d"]), reverse=True)

    return {
        "latest_date": latest_date.strftime("%Y-%m-%d"),
        "markets_monitored": int(sub["market_name"].nunique()),
        "commodities_tracked": int(sub["commodity_name"].nunique()),
        "latest_avg_modal_price": round(avg_modal, 2),
        "rising_markets": rising_mkts,
        "falling_markets": falling_mkts,
        "top_insights": insights[:4],
    }