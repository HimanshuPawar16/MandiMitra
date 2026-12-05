import plotly.express as px
import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    get_cached_alerts,
    render_download_buttons,
)
from src.analytics.price_analysis import get_market_overview_kpis
from src.analytics.market_comparison import compare_markets_for_commodity
from src.utils.formatting import format_inr, format_pct

mode = setup_page("Market Overview", icon="📊")
obs = get_cached_observations()
alerts = get_cached_alerts()

st.title("📊 Agricultural Market Overview")
st.caption("What is happening across Maharashtra APMC wholesale markets right now?")

# Quick Filters
commodities = ["All Commodities"] + sorted(obs["commodity_name"].unique().tolist())
f1, f2 = st.columns([1, 2])
with f1:
    selected_com = st.selectbox("Filter by Commodity", commodities, index=0)

kpis = get_market_overview_kpis(obs, selected_com)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Markets Monitored", kpis["markets_monitored"])
c2.metric("Commodities Tracked", kpis["commodities_tracked"])
c3.metric("Avg Modal Price", f"{format_inr(kpis['latest_avg_modal_price'])}/q")
c4.metric("Rising Markets (7d)", kpis["rising_markets"])
c5.metric("Falling Markets (7d)", kpis["falling_markets"])

st.divider()

# Market Intelligence Summary + Recent Alerts
left, right = st.columns([1.15, 1])

with left:
    st.subheader("Today's Agricultural Market Insights")
    for item in kpis["top_insights"]:
        with st.container(border=True):
            st.markdown(f"**{item['commodity']}** (`{item['condition']}` | 7d: **{format_pct(item['pct_change_7d'])}**)")
            st.write(item["summary"])

with right:
    st.subheader("Latest Market Alerts")
    recent_alerts = alerts if selected_com == "All Commodities" else alerts[alerts["commodity_name"] == selected_com]
    if recent_alerts.empty:
        st.success("No unusual price or arrival alerts for this selection.")
    else:
        for row in recent_alerts.head(4).itertuples():
            with st.container(border=True):
                st.markdown(
                    f"**{row.alert_type.replace('_', ' ')}** · `{row.severity}` — "
                    f"{row.commodity_name} ({row.market_name})"
                )
                st.caption(f"Date: {row.observation_date.strftime('%Y-%m-%d')}")
                st.write(row.explanation)

# Explore Analytics Section
if mode == "Explore Analytics":
    st.divider()
    st.subheader("Explore Analytics: Cross-Mandi Modal Price Snapshot")
    chart_com = selected_com if selected_com != "All Commodities" else "Onion"
    comp_df = compare_markets_for_commodity(obs, chart_com)
    if not comp_df.empty:
        fig = px.bar(
            comp_df,
            x="market_name",
            y="modal_price",
            color="supply_pressure",
            title=f"Latest Modal Price Comparison Across APMCs – {chart_com} (₹/Quintal)",
            labels={"market_name": "APMC Market", "modal_price": "Modal Price (₹/q)", "supply_pressure": "Supply Pressure"},
            color_discrete_map={
                "Low Supply Pressure": "#2E7D32",
                "Normal Supply": "#1976D2",
                "High Supply Pressure": "#D32F2F",
            },
        )
        fig.update_layout(xaxis_tickangle=-30, height=420)
        st.plotly_chart(fig, width="stretch")
        render_download_buttons(comp_df, f"market_overview_{chart_com.lower()}")
        