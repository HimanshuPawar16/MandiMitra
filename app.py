import streamlit as st
from src.utils.ui_helpers import setup_page, get_cached_observations
from src.analytics.price_analysis import get_market_overview_kpis
from src.utils.formatting import format_inr

mode = setup_page("Home", icon="🌾")
obs = get_cached_observations()
kpis = get_market_overview_kpis(obs)

st.title("🌾 MandiMitra – Agricultural Market Intelligence")
st.subheader("Converting Indian APMC mandi data into clear, actionable selling decisions")

c1, c2, c3, c4 = st.columns(4)
c1.metric("APMCs Monitored", kpis["markets_monitored"])
c2.metric("Commodities Tracked", kpis["commodities_tracked"])
c3.metric("Markets Rising (7d)", kpis["rising_markets"])
c4.metric("Markets Falling (7d)", kpis["falling_markets"])

st.divider()

col_left, col_right = st.columns([1.2, 1])
with col_left:
    st.markdown("### Start With a Decision")
    st.markdown(
        """
        Use the sidebar to open any module:
        1. **Market Overview** – What is happening across Maharashtra mandis right now?
        2. **Commodity Intelligence** – Price trends, volatility, and cross-mandi comparison.
        3. **Smart Mandi Finder** – Calculate transport, handling, and **Estimated Net Realization**.
        4. **Price Forecasting** – 7-day Random Forest modal price forecast vs. Moving Average baseline.
        5. **Arrival Intelligence** – Daily inflows and Low / Normal / High Supply Pressure.
        6. **Market Alerts** – Statistical anomaly alerts (price spikes, crashes, arrival surges).
        7. **Recommendations** – Combined 3-level decision cards (*Finding → Interpretation → Action*).
        8. **Ask MandiMitra** – Ask plain-English questions backed by live data calculations.
        """
    )

with col_right:
    st.markdown("### Today's Top Market Movers")
    for item in kpis["top_insights"]:
        with st.container(border=True):
            st.markdown(f"**{item['commodity']}** — `{item['condition']}`")
            st.write(item["summary"])

st.info(
    f"Latest observation date in dataset: **{kpis['latest_date']}** | "
    f"Active Viewing Mode: **{mode}** (switch anytime in the left sidebar)."
)