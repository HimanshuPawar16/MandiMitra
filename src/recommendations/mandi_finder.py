from typing import Dict, Any, Optional
import pandas as pd

from src.analytics.arrival_analysis import classify_supply_pressure
from src.utils.calculations import calculate_net_realization
from src.utils.formatting import format_inr, format_pct


def _get_latest_market_prices(
    obs_df: pd.DataFrame,
    commodity_name: str,
    variety: Optional[str] = None,
    quality_grade: Optional[str] = None,
) -> pd.DataFrame:
    """Get latest modal price, weekly price change, and supply pressure per market."""
    sub = obs_df[obs_df["commodity_name"] == commodity_name].copy()
    if variety and variety != "All Varieties":
        sub = sub[sub["variety"] == variety]
    if quality_grade and quality_grade != "All Grades":
        sub = sub[sub["quality_grade"] == quality_grade]

    if sub.empty:
        return pd.DataFrame()

    rows = []
    for mkt_id, grp in sub.groupby("market_id"):
        daily = (
            grp.groupby("observation_date", as_index=False)
            .agg(
                modal_price=("modal_price_rs_per_quintal", "mean"),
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
            "destination_market_id": mkt_id,
            "latest_date": latest_date.strftime("%Y-%m-%d"),
            "expected_modal_price": round(float(latest["modal_price"]), 2),
            "weekly_change_pct": round(weekly_chg, 2),
            "arrivals_tonnes": round(float(latest["arrivals_quintals"]) / 10.0, 2),
            "supply_pressure": supply_pressure,
        })

    return pd.DataFrame(rows)


def recommend_mandis(
    obs_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    origin_name: str,
    commodity_name: str,
    quantity_quintals: float,
    variety: Optional[str] = None,
    quality_grade: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate all feasible destination mandis from `origin_name` for a given commodity
    and quantity, selecting the best vehicle per mandi and ranking by net realization.
    """
    origin_routes = routes_df[routes_df["origin_name"] == origin_name].copy()
    if origin_routes.empty:
        return {"ranked_table": pd.DataFrame(), "summary": None}

    latest_prices = _get_latest_market_prices(obs_df, commodity_name, variety, quality_grade)
    if latest_prices.empty:
        return {"ranked_table": pd.DataFrame(), "summary": None}

    merged = origin_routes.merge(latest_prices, on="destination_market_id", how="inner")
    if merged.empty:
        return {"ranked_table": pd.DataFrame(), "summary": None}

    eval_rows = []
    for _, row in merged.iterrows():
        calc = calculate_net_realization(
            expected_price_per_qtl=float(row["expected_modal_price"]),
            quantity_quintals=float(quantity_quintals),
            trip_cost_rs=float(row["estimated_trip_cost_rs"]),
            vehicle_capacity_quintals=float(row["vehicle_capacity_quintals"]),
            loading_per_qtl=float(row["loading_cost_per_quintal"]),
            unloading_per_qtl=float(row["unloading_cost_per_quintal"]),
            other_charges_per_qtl=float(row["other_estimated_charges_per_quintal"]),
        )
        eval_rows.append({
            "market_id": row["destination_market_id"],
            "market_name": row["market_name"],
            "district": row["destination_district"],
            "distance_km": float(row["estimated_distance_km"]),
            "travel_hours": float(row["estimated_travel_hours"]),
            "vehicle_type": row["vehicle_type"],
            "trips": calc["trips"],
            "expected_modal_price": float(row["expected_modal_price"]),
            "transport_cost_per_qtl": calc["transport_cost_per_qtl"],
            "handling_cost_per_qtl": calc["handling_cost_per_qtl"],
            "other_charges_per_qtl": calc["other_charges_per_qtl"],
            "net_realization_per_qtl": calc["net_realization_per_qtl"],
            "total_net_realization": calc["total_net_realization"],
            "weekly_change_pct": float(row["weekly_change_pct"]),
            "arrivals_tonnes": float(row["arrivals_tonnes"]),
            "supply_pressure": row["supply_pressure"],
            "latest_date": row["latest_date"],
        })

    eval_df = pd.DataFrame(eval_rows)

    # Keep the most cost-effective vehicle choice for each destination mandi
    best_per_mkt = (
        eval_df.sort_values("total_net_realization", ascending=False)
        .drop_duplicates(subset=["market_id"], keep="first")
        .reset_index(drop=True)
    )
    best_per_mkt.insert(0, "rank", range(1, len(best_per_mkt) + 1))

    top = best_per_mkt.iloc[0]
    runner_up = best_per_mkt.iloc[1] if len(best_per_mkt) > 1 else None
    highest_price_mkt = best_per_mkt.sort_values("expected_modal_price", ascending=False).iloc[0]

    reasons = []
    if top["market_id"] != highest_price_mkt["market_id"]:
        reasons.append(
            f"Although {highest_price_mkt['market_name']} offers a higher raw price "
            f"({format_inr(highest_price_mkt['expected_modal_price'])}/q), lower transport expenses "
            f"({format_inr(top['transport_cost_per_qtl'])}/q vs {format_inr(highest_price_mkt['transport_cost_per_qtl'])}/q) "
            f"give {top['market_name']} a better net return."
        )
    else:
        reasons.append(
            f"{top['market_name']} combines the strongest selling price ({format_inr(top['expected_modal_price'])}/q) "
            f"with manageable transport costs ({format_inr(top['transport_cost_per_qtl'])}/q over {top['distance_km']:.0f} km)."
        )

    if runner_up is not None:
        advantage = top["total_net_realization"] - runner_up["total_net_realization"]
        reasons.append(
            f"Estimated net return is {format_inr(advantage)} higher than the second-best option, "
            f"{runner_up['market_name']} ({format_inr(runner_up['total_net_realization'])})."
        )

    reasons.append(
        f"Current supply condition at {top['market_name']} is {top['supply_pressure']} "
        f"(weekly price movement: {format_pct(top['weekly_change_pct'])})."
    )

    summary = {
        "origin_name": origin_name,
        "commodity_name": commodity_name,
        "quantity_quintals": quantity_quintals,
        "recommended_market": top["market_name"],
        "recommended_vehicle": f"{top['vehicle_type']} ({int(top['trips'])} trip{'s' if top['trips'] > 1 else ''})",
        "distance_km": top["distance_km"],
        "expected_modal_price": top["expected_modal_price"],
        "transport_cost_per_qtl": top["transport_cost_per_qtl"],
        "handling_and_other_per_qtl": round(top["handling_cost_per_qtl"] + top["other_charges_per_qtl"], 2),
        "net_realization_per_qtl": top["net_realization_per_qtl"],
        "total_net_realization": top["total_net_realization"],
        "runner_up_market": runner_up["market_name"] if runner_up is not None else None,
        "runner_up_net_realization": runner_up["total_net_realization"] if runner_up is not None else None,
        "reasons": reasons,
        "disclaimer": (
            "Note: These figures are estimated marketing calculations based on historical/synthetic "
            "modal prices and estimated logistics costs—not guaranteed auction prices."
        ),
    }

    return {"ranked_table": best_per_mkt, "summary": summary}
