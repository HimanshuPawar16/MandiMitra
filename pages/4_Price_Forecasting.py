import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    render_download_buttons,
)
from src.models.forecasting import forecast_next_7_days
from src.utils.formatting import format_inr, format_pct

mode = setup_page("Price Forecasting", icon="🔮")
obs = get_cached_observations()

st.title("🔮 7-Day Agricultural Price Forecasting")
st.caption("Short-term modal price forecast powered by Random Forest Regression vs. 7-Day Moving Average baseline.")

c1, c2, c3 = st.columns(3)
commodities = sorted(obs["commodity_name"].unique().tolist())
with c1:
    selected_com = st.selectbox("Commodity", commodities, index=commodities.index("Onion"))
markets = sorted(obs.loc[obs["commodity_name"] == selected_com, "market_name"].unique().tolist())
with c2:
    selected_mkt = st.selectbox("APMC Market", markets, index=0)
with c3:
    hist_days = st.selectbox("Historical View Window", [30, 60, 90], index=1)

fc = forecast_next_7_days(obs, selected_com, selected_mkt, horizon_days=7)
if not fc:
    st.warning("Not enough historical data to generate a 7-day forecast for this selection.")
    st.stop()

# Simple View Summary Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Current Modal Price ({fc['last_actual_date']})", f"{format_inr(fc['current_price'])}/q")
k2.metric("Predicted Day-7 Price", f"{format_inr(fc['predicted_day7_price'])}/q", format_pct(fc["expected_change_pct"]))
k3.metric("Expected Trend", fc["trend_label"])
k4.metric(f"Historical MAE ({selected_com})", f"{format_inr(fc['commodity_mae'])}/q", "Chronological 2025 Test")

st.info(fc["explanation"])

# Interactive Historical + Forecast Chart with Estimated Prediction Range
hist_df = fc["history_df"].tail(hist_days)
f_df = fc["forecast_df"]

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=hist_df["observation_date"], y=hist_df["modal_price"],
    mode="lines", name="Historical Actual Price", line=dict(color="#1B5E20", width=2.5)
))
fig.add_trace(go.Scatter(
    x=f_df["forecast_date"], y=f_df["predicted_price"],
    mode="lines+markers", name="Random Forest Forecast (7d)", line=dict(color="#E65100", width=2.5, dash="dot")
))
fig.add_trace(go.Scatter(
    x=f_df["forecast_date"], y=f_df["ma_baseline"],
    mode="lines", name="7-Day MA Baseline", line=dict(color="#546E7A", width=1.8, dash="dash")
))
# Estimated Uncertainty Band (clearly labeled as non-guaranteed)
fig.add_trace(go.Scatter(
    x=pd.concat([f_df["forecast_date"], f_df["forecast_date"][::-1]]),
    y=pd.concat([f_df["estimated_high"], f_df["estimated_low"][::-1]]),
    fill="toself",
    fillcolor="rgba(230, 81, 0, 0.14)",
    line=dict(color="rgba(255,255,255,0)"),
    name="Estimated Prediction Range (±MAE)",
))
fig.update_layout(
    title=f"{selected_com} – {selected_mkt}: Historical Prices & 7-Day Forecast",
    xaxis_title="Date",
    yaxis_title="Modal Price (₹ / Quintal)",
    hovermode="x unified",
    height=430,
)
st.plotly_chart(fig, width="stretch")
st.caption("Disclaimer: The shaded band is an estimated prediction range derived from historical validation MAE, not a guaranteed price interval.")

st.subheader("7-Day Predicted Price Schedule")
st.dataframe(f_df, width="stretch", hide_index=True)
render_download_buttons(f_df, f"forecast_7d_{selected_com.lower()}_{selected_mkt.lower().replace(' ', '_')}")

# Explore Analytics: Model Performance Comparison & Feature Importance
if mode == "Explore Analytics":
    st.divider()
    st.subheader("Explore Analytics: Chronological Model Validation (2025 Test Set)")
    m = fc["metrics"]
    eval_table = pd.DataFrame([
        {"Model": "Random Forest Regressor", "MAE (₹/q)": m["random_forest"]["mae"], "RMSE (₹/q)": m["random_forest"]["rmse"], "R²": m["random_forest"]["r2"]},
        {"Model": "7-Day Moving Average Baseline", "MAE (₹/q)": m["moving_average_baseline"]["mae"], "RMSE (₹/q)": m["moving_average_baseline"]["rmse"], "R²": m["moving_average_baseline"]["r2"]},
    ])
    c_eval1, c_eval2 = st.columns([1, 1.2])
    with c_eval1:
        st.dataframe(eval_table, width="stretch", hide_index=True)
        st.caption(f"Train: {m['train_period']} ({m['train_rows']:,} rows) | Test: {m['test_period']} ({m['test_rows']:,} rows)")
    with c_eval2:
        feat_imp = pd.DataFrame(m["top_features"])
        fig_imp = px.bar(feat_imp.sort_values("importance"), x="importance", y="feature", orientation="h", title="Top Random Forest Signals (Not Causal Proof)")
        fig_imp.update_layout(height=320)
        st.plotly_chart(fig_imp, width="stretch")