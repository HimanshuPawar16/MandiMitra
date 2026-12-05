import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    get_cached_msp,
    render_three_level_insight,
    render_download_buttons,
)
from src.analytics.price_analysis import get_price_trend, get_commodity_price_summary
from src.analytics.arrival_analysis import get_arrival_summary
from src.analytics.market_comparison import compare_markets_for_commodity
from src.utils.formatting import format_inr, format_pct

mode = setup_page("Commodity Intelligence", icon="📈")
obs = get_cached_observations()
msp_df = get_cached_msp()

st.title("📈 Commodity Price Intelligence")
st.caption("Track modal price trends, volatility, MSP policy benchmarks, and market-wise spreads.")

c_sel1, c_sel2, c_sel3 = st.columns(3)
commodities = sorted(obs["commodity_name"].unique().tolist())
with c_sel1:
    selected_com = st.selectbox("Select Commodity", commodities, index=commodities.index("Onion"))

avail_markets = ["All Markets"] + sorted(obs.loc[obs["commodity_name"] == selected_com, "market_name"].unique().tolist())
with c_sel2:
    selected_mkt = st.selectbox("Select Market", avail_markets, index=0)

window_map = {"Last 7 Days": 7, "Last 30 Days": 30, "Last 90 Days": 90, "Last 1 Year": 365}
with c_sel3:
    window_label = st.selectbox("Date Range", list(window_map.keys()), index=1)
    days = window_map[window_label]

price_info = get_commodity_price_summary(obs, selected_com, selected_mkt)
arrival_info = get_arrival_summary(obs, selected_com, selected_mkt)
trend_df = get_price_trend(obs, selected_com, selected_mkt, days=days)

if not price_info:
    st.warning("No observations available for this selection.")
    st.stop()

# Key Insights Row (Always visible in both Simple View & Explore Analytics)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest Modal Price", f"{format_inr(price_info['modal_price'])}/q", format_pct(price_info["pct_change_7d"]) + " (7d)")
k2.metric("Min / Max Range", f"{format_inr(price_info['min_price'])} – {format_inr(price_info['max_price'])}")
k3.metric("Price Condition", price_info["price_condition"], f"{price_info['volatility_label']} Volatility")
k4.metric("Supply Pressure", arrival_info["supply_pressure"] if arrival_info else "N/A")

# Official MSP Benchmark Banner (only for MSP-applicable crops)
com_id = obs.loc[obs["commodity_name"] == selected_com, "commodity_id"].iloc[0]
sub_msp = msp_df[msp_df["commodity_id"] == com_id].sort_values("marketing_year")
if not sub_msp.empty:
    latest_msp = sub_msp.iloc[-1]
    st.info(
        f"**Government Policy Benchmark (MSP):** {format_inr(latest_msp['msp_rs_per_quintal'])}/q "
        f"({latest_msp['marketing_year']} {latest_msp['marketing_season']}). "
        "_Policy reference only—not a guaranteed mandi auction price._"
    )

# 3-Level Plain-English Interpretation
render_three_level_insight(price_info["finding"], price_info["interpretation"], price_info["action"])

# Core Price Trend Chart (Clean single chart)
fig = go.Figure()
fig.add_trace(go.Scatter(x=trend_df["observation_date"], y=trend_df["modal_price"], mode="lines", name="Modal Price (₹/q)", line=dict(color="#1B5E20", width=2.5)))
fig.add_trace(go.Scatter(x=trend_df["observation_date"], y=trend_df["rolling_avg_7d"], mode="lines", name="7-Day Moving Avg", line=dict(color="#F57C00", dash="dash")))
fig.update_layout(
    title=f"{selected_com} Modal Price Trend – {selected_mkt} ({window_label})",
    xaxis_title="Date",
    yaxis_title="Price (₹ / Quintal)",
    hovermode="x unified",
    height=380,
)
st.plotly_chart(fig, width="stretch")

# Market Comparison Table
st.subheader(f"Market Comparison for {selected_com}")
comp_df = compare_markets_for_commodity(obs, selected_com)
st.dataframe(
    comp_df[["market_name", "district", "min_price", "modal_price", "max_price", "weekly_change_pct", "arrivals_tonnes", "supply_pressure"]],
    width="stretch",
    hide_index=True,
)

# Extra Analytics (Unlocked in Explore Analytics mode)
if mode == "Explore Analytics":
    st.divider()
    st.subheader("Explore Analytics: Seasonal Pattern & Price vs. Arrivals")
    t1, t2 = st.tabs(["Monthly Seasonal Pattern", "Price vs. Arrivals Scatter"])

    with t1:
        sub_all = obs[obs["commodity_name"] == selected_com].copy()
        if selected_mkt != "All Markets":
            sub_all = sub_all[sub_all["market_name"] == selected_mkt]
        sub_all["month_num"] = sub_all["observation_date"].dt.month
        sub_all["month_name"] = sub_all["observation_date"].dt.strftime("%b")
        monthly = sub_all.groupby(["month_num", "month_name"], as_index=False)["modal_price_rs_per_quintal"].mean().sort_values("month_num")
        fig_s = px.line(monthly, x="month_name", y="modal_price_rs_per_quintal", markers=True, title=f"Historical Monthly Average Modal Price – {selected_com}", labels={"month_name": "Month", "modal_price_rs_per_quintal": "Avg Modal Price (₹/q)"})
        st.plotly_chart(fig_s, width="stretch")

    with t2:
        fig_sc = px.scatter(trend_df, x="arrivals_quintals", y="modal_price", title=f"Daily Arrivals vs. Modal Price – {selected_com} ({selected_mkt})", labels={"arrivals_quintals": "Daily Arrivals (Quintals)", "modal_price": "Modal Price (₹/q)"})
        st.plotly_chart(fig_sc, width="stretch")

    render_download_buttons(comp_df, f"commodity_comparison_{selected_com.lower()}")