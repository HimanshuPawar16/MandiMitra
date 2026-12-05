import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    render_three_level_insight,
    render_download_buttons,
)
from src.analytics.arrival_analysis import get_arrival_trend, get_arrival_summary
from src.utils.formatting import format_pct

mode = setup_page("Arrival Intelligence", icon="🚛")
obs = get_cached_observations()

st.title("🚛 Market Arrival & Supply Intelligence")
st.caption("Track daily mandi inflows, 7d/30d arrival averages, and supply pressure alongside price movement.")

c1, c2, c3 = st.columns(3)
commodities = sorted(obs["commodity_name"].unique().tolist())
with c1:
    selected_com = st.selectbox("Commodity", commodities, index=commodities.index("Onion"))

avail_markets = ["All Markets"] + sorted(obs.loc[obs["commodity_name"] == selected_com, "market_name"].unique().tolist())
with c2:
    selected_mkt = st.selectbox("APMC Market", avail_markets, index=0)

window_map = {"Last 30 Days": 30, "Last 90 Days": 90, "Last 1 Year": 365}
with c3:
    window_label = st.selectbox("Window", list(window_map.keys()), index=1)
    days = window_map[window_label]

arr_info = get_arrival_summary(obs, selected_com, selected_mkt)
trend_df = get_arrival_trend(obs, selected_com, selected_mkt, days=days)

if not arr_info or trend_df.empty:
    st.warning("No arrival records found for this selection.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest Arrivals", f"{arr_info['arrivals_tonnes']:,.1f} MT", format_pct(arr_info["arrival_vs_30d_pct"]) + " vs 30d")
k2.metric("7-Day Avg Arrivals", f"{arr_info['avg_7d_tonnes']:,.1f} MT")
k3.metric("30-Day Avg Arrivals", f"{arr_info['avg_30d_tonnes']:,.1f} MT")
k4.metric("Supply Pressure", arr_info["supply_pressure"], f"7d Price: {format_pct(arr_info['weekly_price_change_pct'])}")

render_three_level_insight(arr_info["finding"], arr_info["interpretation"], arr_info["action"])

# Dual-axis chart: Daily Arrivals (bars) vs Modal Price (line)
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(
    go.Bar(x=trend_df["observation_date"], y=trend_df["arrivals_tonnes"], name="Daily Arrivals (Tonnes)", marker_color="rgba(25, 118, 210, 0.45)"),
    secondary_y=False,
)
fig.add_trace(
    go.Scatter(x=trend_df["observation_date"], y=trend_df["modal_price"], name="Modal Price (₹/q)", line=dict(color="#1B5E20", width=2.5)),
    secondary_y=True,
)
fig.update_layout(
    title=f"{selected_com} – {selected_mkt}: Daily Arrivals vs. Modal Price ({window_label})",
    hovermode="x unified",
    height=420,
)
fig.update_yaxes(title_text="Arrivals (Metric Tonnes)", secondary_y=False)
fig.update_yaxes(title_text="Modal Price (₹ / Quintal)", secondary_y=True)
st.plotly_chart(fig, width="stretch")

if mode == "Explore Analytics":
    st.divider()
    st.subheader("Explore Analytics: Price vs. Arrival Scatter & Data Table")
    fig_sc = px.scatter(
        trend_df,
        x="arrivals_tonnes",
        y="modal_price",
        title=f"Arrivals (Tonnes) vs. Modal Price (₹/q) – {selected_com}",
        labels={"arrivals_tonnes": "Daily Arrivals (Tonnes)", "modal_price": "Modal Price (₹/q)"},
    )
    st.plotly_chart(fig_sc, width="stretch")
    st.dataframe(trend_df.tail(30), width="stretch", hide_index=True)

render_download_buttons(trend_df, f"arrivals_{selected_com.lower()}_{selected_mkt.lower().replace(' ', '_')}")