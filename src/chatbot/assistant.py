import re
from typing import Dict, Any, Optional
import pandas as pd

from src.analytics.price_analysis import get_commodity_price_summary
from src.analytics.arrival_analysis import get_arrival_summary
from src.analytics.market_comparison import compare_markets_for_commodity
from src.models.forecasting import forecast_next_7_days
from src.recommendations.mandi_finder import recommend_mandis
from src.utils.formatting import format_inr, format_pct


EXAMPLE_QUESTIONS = [
    "Which mandi has the highest onion price?",
    "What is the average soybean price in Akola?",
    "What is the predicted onion price in Lasalgaon?",
    "Where should I sell 50 quintals of onion from Niphad?",
    "Which commodity has the highest price volatility?",
    "What is the arrival situation for tomato in Pune?",
    "What is the MSP for wheat?",
    "Which markets have falling onion prices?",
]


def _match_entity(query_lower: str, candidates: list) -> Optional[str]:
    for cand in sorted(candidates, key=len, reverse=True):
        # Match full name or primary first word (e.g., "Lasalgaon" -> "Lasalgaon APMC", "Tur" -> "Tur / Arhar")
        first_token = cand.lower().split()[0].replace("/", "")
        if cand.lower() in query_lower or (len(first_token) >= 3 and re.search(rf"\b{re.escape(first_token)}\b", query_lower)):
            return cand
    return None


def answer_question(
    question: str,
    obs_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    msp_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Answer natural-language agricultural market questions directly from MandiMitra data."""
    q = question.strip().lower()
    if not q:
        return {"answer": "Please enter a question about mandi prices, arrivals, forecasts, or best markets.", "calculation": ""}

    commodities = sorted(obs_df["commodity_name"].unique())
    markets = sorted(obs_df["market_name"].unique())
    origins = sorted(routes_df["origin_name"].unique())

    com = _match_entity(q, commodities)
    mkt = _match_entity(q, markets)
    org = _match_entity(q, origins)

    # 1. MSP query
    if "msp" in q or "minimum support" in q:
        if not com:
            return {"answer": "Please specify a crop (e.g., Wheat, Soybean, Cotton, Tur, Gram, or Maize) to check MSP.", "calculation": ""}
        com_id = obs_df.loc[obs_df["commodity_name"] == com, "commodity_id"].iloc[0]
        sub_msp = msp_df[msp_df["commodity_id"] == com_id].sort_values("marketing_year")
        if sub_msp.empty:
            return {
                "answer": f"{com} is a horticulture crop and does **not** have a notified Government of India MSP.",
                "calculation": f"Checked `msp_reference.csv` for `{com_id}` ({com}): 0 records (`is_msp_applicable = False`).",
            }
        latest_msp = sub_msp.iloc[-1]
        return {
            "answer": (
                f"The latest official policy benchmark MSP for **{com}** ({latest_msp['marketing_year']} "
                f"{latest_msp['marketing_season']}) is **{format_inr(latest_msp['msp_rs_per_quintal'])}/quintal**.\n\n"
                "_Note: MSP is a government policy reference, not a guaranteed APMC auction price._"
            ),
            "calculation": f"Source: `msp_reference.csv` (`{latest_msp['msp_id']}`, effective {latest_msp['effective_from'].date()} to {latest_msp['effective_to'].date()}).",
        }

    # 2. Best mandi / Where should I sell query
    if any(k in q for k in ["where should i sell", "best mandi", "recommend", "net realization"]):
        com = com or "Onion"
        org = org or "Niphad Collection Center"
        qty_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:q|qtl|quintal)", q)
        qty = float(qty_match.group(1)) if qty_match else 50.0
        res = recommend_mandis(obs_df, routes_df, org, com, qty)
        if not res or not res.get("summary"):
            return {"answer": f"No active routes/prices found for {com} from {org}.", "calculation": ""}
        s = res["summary"]
        return {
            "answer": (
                f"For **{qty:.0f} quintals of {com}** from **{org}**, the recommended market is **{s['recommended_market']}**.\n\n"
                f"- Expected modal price: **{format_inr(s['expected_modal_price'])}/q**\n"
                f"- Estimated transport ({s['recommended_vehicle']}): **{format_inr(s['transport_cost_per_qtl'])}/q**\n"
                f"- Handling & other charges: **{format_inr(s['handling_and_other_per_qtl'])}/q**\n"
                f"- **Estimated Net Realization:** **{format_inr(s['net_realization_per_qtl'])}/q** "
                f"(Total: **{format_inr(s['total_net_realization'])}**)\n\n"
                f"{s['reasons'][0]}"
            ),
            "calculation": f"Evaluated {len(res['ranked_table'])} reachable APMCs from `{org}` via `recommend_mandis()`.",
        }

    # 3. Forecast / Predicted price query
    if any(k in q for k in ["predict", "forecast", "next 7", "future", "next week"]):
        com = com or "Onion"
        mkt = mkt or obs_df.loc[obs_df["commodity_name"] == com, "market_name"].mode().iloc[0]
        fc = forecast_next_7_days(obs_df, com, mkt)
        if not fc:
            return {"answer": f"Not enough historical observations to forecast {com} in {mkt}.", "calculation": ""}
        return {
            "answer": (
                f"**7-Day Forecast — {com} ({mkt}):**\n\n"
                f"- Current modal price ({fc['last_actual_date']}): **{format_inr(fc['current_price'])}/q**\n"
                f"- Predicted Day-7 price: **{format_inr(fc['predicted_day7_price'])}/q** "
                f"({format_pct(fc['expected_change_pct'])}, **{fc['trend_label']}**)\n"
                f"- Historical model MAE for {com}: **{format_inr(fc['commodity_mae'])}/q**\n\n"
                f"{fc['explanation']}"
            ),
            "calculation": "Generated via saved Random Forest Regressor (`models/saved_models/rf_price_forecaster.joblib`).",
        }

    # 4. Volatility query
    if "volatil" in q:
        rows = []
        for c in commodities:
            s = get_commodity_price_summary(obs_df, c)
            if s:
                rows.append((c, s["volatility_pct"], s["volatility_label"]))
        rows.sort(key=lambda x: x[1], reverse=True)
        top_c, top_v, top_lbl = rows[0]
        top3 = ", ".join([f"{c} ({v:.1f}%)" for c, v, _ in rows[:3]])
        return {
            "answer": f"**{top_c}** currently exhibits the highest 30-day price volatility at **{top_v:.1f}% ({top_lbl})**.\n\nTop 3 most volatile commodities: {top3}.",
            "calculation": "Computed 30-day Coefficient of Variation (`std / mean * 100`) across all 12 commodities.",
        }

    # 5. Arrival / Supply query
    if any(k in q for k in ["arrival", "supply", "congestion", "inflow"]):
        com = com or "Onion"
        info = get_arrival_summary(obs_df, com, mkt)
        if not info:
            return {"answer": f"No arrival data found for {com} in {mkt or 'Maharashtra'}.", "calculation": ""}
        return {
            "answer": (
                f"**Arrival Intelligence — {info['commodity_name']} ({info['market_name']}):**\n\n"
                f"- Latest arrivals ({info['latest_date']}): **{info['arrivals_tonnes']:,.1f} tonnes**\n"
                f"- 30-day average: **{info['avg_30d_tonnes']:,.1f} tonnes** ({format_pct(info['arrival_vs_30d_pct'])})\n"
                f"- Supply Pressure: **{info['supply_pressure']}**\n\n"
                f"{info['interpretation']}"
            ),
            "calculation": "Aggregated daily `arrivals_quintals / 10` and compared against 30-day rolling mean.",
        }

    # 6. Highest / Lowest / Falling / Rising market price comparison
    if any(k in q for k in ["highest", "max", "lowest", "min", "falling", "decreasing", "rising", "increasing", "compare"]):
        com = com or "Onion"
        comp = compare_markets_for_commodity(obs_df, com)
        if comp.empty:
            return {"answer": f"No market comparison data available for {com}.", "calculation": ""}

        if "falling" in q or "decreasing" in q:
            falling = comp[comp["weekly_change_pct"] < -1.0].sort_values("weekly_change_pct")
            if falling.empty:
                return {"answer": f"No markets are currently showing a significant weekly drop for **{com}**.", "calculation": "Filtered markets with `weekly_change_pct < -1.0%`."}
            lines = [f"- **{r.market_name}**: {format_inr(r.modal_price)}/q ({format_pct(r.weekly_change_pct)})" for r in falling.head(5).itertuples()]
            return {
                "answer": f"Markets with falling **{com}** prices over the last 7 days:\n" + "\n".join(lines),
                "calculation": f"Compared latest vs 7-day-prior modal prices across {len(comp)} active APMCs.",
            }

        if "lowest" in q or "min" in q:
            low = comp.iloc[-1]
            return {
                "answer": f"**{low['market_name']}** currently has the lowest modal price for **{com}** at **{format_inr(low['modal_price'])}/q** (as of {low['latest_date']}).",
                "calculation": f"Sorted latest modal prices ascending across {len(comp)} active APMCs.",
            }

        top = comp.iloc[0]
        top3 = "\n".join([f"- **{r.market_name}**: {format_inr(r.modal_price)}/q (7d: {format_pct(r.weekly_change_pct)})" for r in comp.head(3).itertuples()])
        return {
            "answer": f"**{top['market_name']}** currently has the highest modal price for **{com}** at **{format_inr(top['modal_price'])}/q**.\n\nTop 3 markets:\n{top3}",
            "calculation": f"Sorted latest modal prices descending across {len(comp)} active APMCs.",
        }

    # 7. Average price query
    if "average" in q or "avg" in q or "price" in q:
        com = com or "Onion"
        info = get_commodity_price_summary(obs_df, com, mkt)
        if not info:
            return {"answer": f"No observations found for {com} in {mkt or 'Maharashtra'}.", "calculation": ""}
        return {
            "answer": (
                f"**{info['commodity_name']} ({info['market_name']}):**\n\n"
                f"- Latest modal price ({info['latest_date']}): **{format_inr(info['modal_price'])}/q**\n"
                f"- 30-day average modal price: **{format_inr(info['avg_30d'])}/q**\n"
                f"- 7-day change: **{format_pct(info['pct_change_7d'])}** ({info['price_condition']})"
            ),
            "calculation": "Calculated from daily aggregated `modal_price_rs_per_quintal` over the latest 30 observations.",
        }

    # 8. Recent anomaly / alert query
    if any(k in q for k in ["alert", "anomal", "spike", "crash", "unusual"]):
        sub = alerts_df if not com else alerts_df[alerts_df["commodity_name"] == com]
        if sub.empty:
            return {"answer": "No statistical anomalies detected for that selection.", "calculation": ""}
        top3 = "\n".join([
            f"- **{pd.to_datetime(r.observation_date).strftime('%Y-%m-%d')} | {r.market_name} ({r.commodity_name})**: {r.alert_type} ({r.severity}) — {r.explanation}"
            for r in sub.head(3).itertuples()
        ])
        return {
            "answer": f"Most recent detected market anomalies:\n{top3}",
            "calculation": "Retrieved latest rows from 30-day rolling Z-score & IQR anomaly detector.",
        }

    return {
        "answer": (
            "I can answer questions about **highest/lowest mandi prices**, **30-day averages**, "
            "**7-day price forecasts**, **arrival & supply pressure**, **best mandi net realization**, "
            "**MSP policy benchmarks**, and **recent market anomalies**. Try one of the example questions!"
        ),
        "calculation": "",
    }


import os
from typing import Generator


def _build_live_data_context(
    question: str,
    obs_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    msp_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> str:
    """Compute verified local numbers from MandiMitra datasets to ground the LLM."""
    base = answer_question(question, obs_df, routes_df, msp_df, alerts_df)
    latest_date = obs_df["observation_date"].max().strftime("%Y-%m-%d")

    # Compact snapshot of latest average modal prices across all 12 commodities
    latest_rows = (
        obs_df.sort_values("observation_date")
        .groupby("commodity_name", observed=True)["modal_price_rs_per_quintal"]
        .last()
        .round(0)
        .to_dict()
    )
    price_snapshot = ", ".join([f"{k}: ₹{int(v)}/q" for k, v in latest_rows.items()])

    return (
        f"Latest dataset date: {latest_date}\n"
        f"Maharashtra latest commodity modal price snapshot: {price_snapshot}\n"
        f"Exact computed answer from MandiMitra Python engine:\n{base['answer']}\n"
        f"Calculation basis: {base['calculation']}"
    )


def stream_ai_answer(
    question: str,
    obs_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    msp_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    api_key: Optional[str] = None,
    chat_history: Optional[list] = None,
    model_name: str = "gemini-3.5-flash-lite",
) -> Generator[str, None, None]:
    """
    Stream a real-time, data-grounded AI response with a strict 10s timeout
    and no hidden retry loops. Falls back immediately to local Pandas if busy.
    """
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        fallback = answer_question(question, obs_df, routes_df, msp_df, alerts_df)
        yield fallback["answer"]
        return

    try:
        from google import genai
        from google.genai import types

        context_block = _build_live_data_context(question, obs_df, routes_df, msp_df, alerts_df)
        history_text = ""
        if chat_history:
            recent = chat_history[-4:]
            history_text = "\n".join([f"User: {h['question']}\nAssistant: {h['answer']}" for h in recent])

        system_instruction = (
            "You are MandiMitra AI, an Indian agricultural market decision assistant for Maharashtra APMCs. "
            "Always base every price, arrival, forecast, MSP, and net-realization number STRICTLY on the "
            "verified data context provided below—never invent or guess prices. "
            "Keep answers concise, practical, farmer-friendly, and formatted with ₹/quintal. "
            "If the user asks in Hindi or Marathi, reply in that language."
        )

        prompt = (
            f"--- VERIFIED MANDIMITRA LIVE DATA ---\n{context_block}\n\n"
            f"--- RECENT CONVERSATION ---\n{history_text}\n\n"
            f"--- USER QUESTION ---\n{question}"
        )

        # 10-second timeout (in ms) and attempts=1 so busy servers never freeze the UI
        http_opts = types.HttpOptions(
            timeout=10_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        client = genai.Client(api_key=key, http_options=http_opts)
        response_stream = client.models.generate_content_stream(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
                http_options=http_opts,
            ),
        )
        got_text = False
        for chunk in response_stream:
            if chunk.text:
                got_text = True
                yield chunk.text

        if not got_text:
            fallback = answer_question(question, obs_df, routes_df, msp_df, alerts_df)
            yield fallback["answer"]

    except Exception:
        fallback = answer_question(question, obs_df, routes_df, msp_df, alerts_df)
        yield f"{fallback['answer']}\n\n*(Answered instantly via local engine — Gemini API was busy)*"