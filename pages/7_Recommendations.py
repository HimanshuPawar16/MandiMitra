import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    get_cached_routes,
    get_cached_alerts,
    render_three_level_insight,
)
from src.recommendations.insight_engine import generate_actionable_recommendations

mode = setup_page("Recommendations", icon="💡")
obs = get_cached_observations()
routes = get_cached_routes()
alerts = get_cached_alerts()

st.title("💡 Intelligent Agricultural Recommendations")
st.caption("Combined, explainable decision cards unifying Smart Mandi Finder, 7-day forecasts, supply pressure, and market alerts.")

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    origins = sorted(routes["origin_name"].unique().tolist())
    commodities = sorted(obs["commodity_name"].unique().tolist())

    with c1:
        origin = st.selectbox("Farmer Origin", origins, index=origins.index("Niphad Collection Center"))
    with c2:
        commodity = st.selectbox("Commodity", commodities, index=commodities.index("Onion"))

    avail_mkts = sorted(obs.loc[obs["commodity_name"] == commodity, "market_name"].unique().tolist())
    with c3:
        market = st.selectbox("Reference Market (for Forecast/Supply)", avail_mkts, index=0)
    with c4:
        qty = st.number_input("Quantity (Quintals)", min_value=1.0, max_value=500.0, value=50.0, step=5.0)

recs = generate_actionable_recommendations(obs, routes, alerts, origin, commodity, market, qty)

st.subheader(f"Top {len(recs)} Actionable Decisions for {commodity}")
for r in recs:
    st.markdown(f"#### {r['priority']}. {r['title']}  `{r['badge']}`")
    render_three_level_insight(r["finding"], r["interpretation"], r["action"])
    if mode == "Explore Analytics":
        st.caption(f"Decision Rule / Basis: `{r['rule_used']}`")
        