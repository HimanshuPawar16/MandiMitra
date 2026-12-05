from typing import List, Dict, Any
import pandas as pd

from src.analytics.price_analysis import get_commodity_price_summary
from src.analytics.arrival_analysis import get_arrival_summary
from src.models.forecasting import forecast_next_7_days
from src.recommendations.mandi_finder import recommend_mandis
from src.utils.formatting import format_inr, format_pct


def generate_actionable_recommendations(
    obs_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    origin_name: str,
    commodity_name: str,
    market_name: str,
    quantity_quintals: float = 50.0,
) -> List[Dict[str, Any]]:
    """
    Combine analytics, ML forecast, anomaly alerts, and net-realization rules into
    3–5 prioritized, explainable recommendations (Finding -> Interpretation -> Action).
    """
    recs: List[Dict[str, Any]] = []

    price_info = get_commodity_price_summary(obs_df, commodity_name, market_name)
    arrival_info = get_arrival_summary(obs_df, commodity_name, market_name)
    mandi_res = recommend_mandis(obs_df, routes_df, origin_name, commodity_name, quantity_quintals)
    forecast_info = forecast_next_7_days(obs_df, commodity_name, market_name)

    # Rule 1: Smart Mandi Net-Realization Recommendation (Highest Priority)
    if mandi_res and mandi_res.get("summary"):
        s = mandi_res["summary"]
        recs.append({
            "priority": 1,
            "category": "Selling & Market Selection",
            "badge": "Best Net Return",
            "title": f"Sell {commodity_name} at {s['recommended_market']} for Highest Estimated Net Return",
            "finding": (
                f"For {quantity_quintals:.0f} quintals from {origin_name}, {s['recommended_market']} yields "
                f"{format_inr(s['net_realization_per_qtl'])}/q net ({format_inr(s['total_net_realization'])} total) "
                f"using {s['recommended_vehicle']}."
            ),
            "interpretation": s["reasons"][0],
            "action": f"Compare final auction quotes at {s['recommended_market']} (and runner-up {s['runner_up_market']}) before dispatch.",
            "rule_used": "Net Realization = Expected Modal Price - Transport - Handling - Other Charges",
        })

    # Rule 2: Forecast + Supply Pressure Timing Signal
    if forecast_info and arrival_info:
        exp_chg = forecast_info["expected_change_pct"]
        pressure = arrival_info["supply_pressure"]
        if exp_chg >= 2.0 and pressure != "High Supply Pressure":
            recs.append({
                "priority": 2,
                "category": "Timing & Price Forecast",
                "badge": "Potentially Increasing Price",
                "title": f"{commodity_name} Shows Upward 7-Day Forecast in {market_name}",
                "finding": (
                    f"Random Forest projects modal price to move {format_pct(exp_chg)} "
                    f"(to {format_inr(forecast_info['predicted_day7_price'])}/q) over the next 7 trading days."
                ),
                "interpretation": f"Supply pressure is currently {pressure}, so arrivals are not heavily weighing on prices.",
                "action": "If your crop has adequate shelf life and storage, consider staggered selling over the next 3–5 days.",
                "rule_used": "IF predicted_7d_change >= +2.0% AND supply_pressure != High -> Potentially Increasing Price",
            })
        elif exp_chg <= -2.0 or pressure == "High Supply Pressure":
            recs.append({
                "priority": 2,
                "category": "Timing & Supply Alert",
                "badge": "Sell Promptly / Monitor Supply",
                "title": f"Elevated Supply or Softening Trend for {commodity_name} in {market_name}",
                "finding": (
                    f"7-day forecast is {format_pct(exp_chg)} while arrivals are {format_pct(arrival_info['arrival_vs_30d_pct'])} "
                    f"relative to the 30-day average ({pressure})."
                ),
                "interpretation": "Higher mandi inflows or weakening price momentum can compress auction rates if you wait.",
                "action": "Avoid unnecessary holding for perishable lots; prioritize mandis with lower arrival congestion.",
                "rule_used": "IF predicted_7d_change <= -2.0% OR supply_pressure == High -> Sell Promptly Alert",
            })
        else:
            recs.append({
                "priority": 2,
                "category": "Timing & Price Forecast",
                "badge": "Stable Outlook",
                "title": f"Steady 7-Day Outlook for {commodity_name} in {market_name}",
                "finding": (
                    f"Model projects {format_pct(exp_chg)} movement (to {format_inr(forecast_info['predicted_day7_price'])}/q) "
                    f"with {pressure.lower()}."
                ),
                "interpretation": "No sharp near-term price swing is indicated by recent patterns.",
                "action": "Base your selling decision primarily on net logistics savings and produce freshness.",
                "rule_used": "IF -2.0% < predicted_7d_change < +2.0% AND supply_pressure != High -> Stable Outlook",
            })

    # Rule 3: Recent Anomaly Alert Check (last 30 days)
    if alerts_df is not None and not alerts_df.empty:
        latest_obs_date = obs_df["observation_date"].max()
        recent_alerts = alerts_df[
            (alerts_df["commodity_name"] == commodity_name)
            & (alerts_df["observation_date"] >= latest_obs_date - pd.Timedelta(days=30))
        ]
        if not recent_alerts.empty:
            top_al = recent_alerts.iloc[0]
            recs.append({
                "priority": 3,
                "category": "Market Anomaly Alert",
                "badge": f"{top_al['severity']} Alert",
                "title": f"Recent {top_al['alert_type'].replace('_', ' ').title()} in {top_al['market_name']}",
                "finding": f"Detected on {pd.to_datetime(top_al['observation_date']).strftime('%Y-%m-%d')}: {top_al['explanation']}",
                "interpretation": "Statistical deviation exceeded 30-day historical Z-score/IQR bounds.",
                "action": "Confirm live mandi rates with local commission agents before committing a full truckload.",
                "rule_used": "Rolling 30-day Z-score & IQR anomaly detection",
            })

    # Rule 4: Volatility & Price Momentum Context
    if price_info:
        recs.append({
            "priority": 4,
            "category": "Price Movement & Risk",
            "badge": f"{price_info['volatility_label']} Volatility",
            "title": f"{commodity_name} Weekly Momentum & Volatility Check",
            "finding": price_info["finding"],
            "interpretation": price_info["interpretation"],
            "action": price_info["action"],
            "rule_used": "30-day Coefficient of Variation & 7-day modal price change",
        })

    return sorted(recs, key=lambda x: x["priority"])