import plotly.express as px
import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    get_cached_routes,
    render_download_buttons,
)
from src.recommendations.mandi_finder import recommend_mandis
from src.utils.formatting import format_inr, format_pct

mode = setup_page("Smart Mandi Finder", icon="🎯")
obs = get_cached_observations()
routes = get_cached_routes()

st.title("🎯 Smart Mandi Finder")
st.caption("Find where you can earn the highest **Estimated Net Realization** after transport and handling costs.")

# Step 1: Farmer Inputs
with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    origins = sorted(routes["origin_name"].unique().tolist())
    commodities = sorted(obs["commodity_name"].unique().tolist())

    with c1:
        origin = st.selectbox("Origin Location", origins, index=origins.index("Niphad Collection Center"))
    with c2:
        commodity = st.selectbox("Commodity", commodities, index=commodities.index("Onion"))

    sub_com = obs[obs["commodity_name"] == commodity]
    varieties = ["All Varieties"] + sorted(sub_com["variety"].unique().tolist())
    grades = ["All Grades"] + sorted(sub_com["quality_grade"].unique().tolist())

    with c3:
        variety = st.selectbox("Variety", varieties, index=0)
    with c4:
        grade = st.selectbox("Quality Grade", grades, index=0)
    with c5:
        qty = st.number_input("Quantity (Quintals)", min_value=1.0, max_value=500.0, value=50.0, step=5.0)

res = recommend_mandis(obs, routes, origin, commodity, qty, variety=variety, quality_grade=grade)
ranked = res["ranked_table"]
summary = res["summary"]

if summary is None or ranked.empty:
    st.warning("No reachable APMCs with active price records found for this exact combination. Try setting Variety/Grade to 'All'.")
    st.stop()

# Step 2: Clear Top Recommendation Card (Simple View Hero)
st.subheader("🏆 Recommended Market for Best Estimated Net Return")
with st.container(border=True):
    top_c1, top_c2, top_c3, top_c4 = st.columns(4)
    top_c1.metric("Best Market", summary["recommended_market"], f"{summary['distance_km']:.0f} km away")
    top_c2.metric("Expected Selling Price", f"{format_inr(summary['expected_modal_price'])}/q")
    top_c3.metric("Transport + Handling", f"{format_inr(summary['transport_cost_per_qtl'] + summary['handling_and_other_per_qtl'])}/q", summary["recommended_vehicle"])
    top_c4.metric("Estimated Net Amount", format_inr(summary["total_net_realization"]), f"{format_inr(summary['net_realization_per_qtl'])}/q net")

    st.markdown("**Why this mandi is recommended:**")
    for r in summary["reasons"]:
        st.markdown(f"- {r}")

    if summary["runner_up_market"]:
        st.caption(
            f"Second-best option: **{summary['runner_up_market']}** "
            f"(Estimated Net Amount: **{format_inr(summary['runner_up_net_realization'])}**)"
        )

st.warning(summary["disclaimer"])

# Step 3: Side-by-Side Ranked Comparison Table
st.subheader("All Eligible Mandis Ranked by Estimated Net Realization")
display_df = ranked[[
    "rank", "market_name", "distance_km", "vehicle_type", "trips",
    "expected_modal_price", "transport_cost_per_qtl", "handling_cost_per_qtl",
    "net_realization_per_qtl", "total_net_realization", "supply_pressure"
]].copy()
st.dataframe(display_df, width="stretch", hide_index=True)

# Explore Analytics: Horizontal Net Realization Chart + Export
if mode == "Explore Analytics":
    st.divider()
    st.subheader("Explore Analytics: Net Realization Comparison Across Mandis")
    fig = px.bar(
        ranked.sort_values("total_net_realization", ascending=True),
        x="total_net_realization",
        y="market_name",
        orientation="h",
        text_auto=".2s",
        color="supply_pressure",
        title=f"Estimated Total Net Realization for {qty:.0f} qtl of {commodity} from {origin}",
        labels={"total_net_realization": "Estimated Net Realization (₹)", "market_name": "Destination APMC"},
        color_discrete_map={
            "Low Supply Pressure": "#2E7D32",
            "Normal Supply": "#1976D2",
            "High Supply Pressure": "#D32F2F",
        },
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")

render_download_buttons(ranked, f"smart_mandi_{commodity.lower()}_{int(qty)}qtl")