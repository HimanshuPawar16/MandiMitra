import plotly.express as px
import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    get_cached_alerts,
    render_download_buttons,
)
from src.data_loader import load_ground_truth_events
from src.models.anomaly_detection import evaluate_against_ground_truth

mode = setup_page("Market Alerts", icon="🚨")
obs = get_cached_observations()
alerts = get_cached_alerts()

st.title("🚨 Market Alerts & Anomaly Detection")
st.caption("Statistical detection (30-day lagged Rolling Z-score + IQR) of unusual price spikes, crashes, arrival surges, and abnormal spreads.")

f1, f2, f3 = st.columns(3)
with f1:
    com_filter = st.selectbox("Commodity", ["All"] + sorted(alerts["commodity_name"].unique().tolist()))
with f2:
    mkt_filter = st.selectbox("APMC Market", ["All"] + sorted(alerts["market_name"].unique().tolist()))
with f3:
    sev_filter = st.multiselect("Severity", ["Extreme", "High", "Medium"], default=["Extreme", "High", "Medium"])

filtered = alerts.copy()
if com_filter != "All":
    filtered = filtered[filtered["commodity_name"] == com_filter]
if mkt_filter != "All":
    filtered = filtered[filtered["market_name"] == mkt_filter]
if sev_filter:
    filtered = filtered[filtered["severity"].isin(sev_filter)]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Matching Alerts", f"{len(filtered):,}")
k2.metric("Price Spikes / Crashes", int(filtered["alert_type"].isin(["PRICE_SPIKE", "PRICE_CRASH"]).sum()))
k3.metric("Arrival Surges / Drops", int(filtered["alert_type"].isin(["ARRIVAL_SURGE", "ARRIVAL_DROP"]).sum()))
k4.metric("Abnormal Spreads", int((filtered["alert_type"] == "ABNORMAL_SPREAD").sum()))

st.divider()

if filtered.empty:
    st.success("No anomalies match your current filter selection.")
else:
    st.subheader("Latest Detected Market Alerts")
    for r in filtered.head(8).itertuples():
        with st.container(border=True):
            st.markdown(
                f"**{r.alert_type.replace('_', ' ')}** · `{r.severity}` | "
                f"**{r.commodity_name}** ({r.variety}) — **{r.market_name}**"
            )
            st.caption(
                f"Date: {r.observation_date.strftime('%Y-%m-%d')} | "
                f"Observed: {r.observed_value:,.1f} {r.unit} | "
                f"30-Day Ref: {r.historical_reference:,.1f} {r.unit} | Z-score: {r.z_score}"
            )
            st.write(r.explanation)

st.caption("Note: A statistical anomaly is not automatically a data error—it may reflect a genuine weather, transport, or harvest shock.")

if mode == "Explore Analytics" and not filtered.empty:
    st.divider()
    st.subheader("Explore Analytics: Anomaly Timeline & Validation Benchmark")
    fig = px.scatter(
        filtered.head(300),
        x="observation_date",
        y="pct_diff",
        color="alert_type",
        symbol="severity",
        hover_data=["market_name", "commodity_name", "observed_value", "historical_reference"],
        title="Detected Market Anomalies Over Time (% Deviation vs 30-Day Historical Average)",
        labels={"observation_date": "Date", "pct_diff": "% Deviation from 30-Day Avg"},
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Offline Benchmark vs. Planted Synthetic Ground Truth (Academic Evaluation)"):
        gt = load_ground_truth_events()
        bench = evaluate_against_ground_truth(alerts, gt)
        st.write(
            f"Detected **{bench['planted_events_detected']} / {bench['total_planted_events']}** planted events "
            f"(**{bench['planted_event_recall_pct']}% recall**) without exposing ground-truth labels to the detector."
        )
        st.json(bench["by_event_type"])

render_download_buttons(filtered.head(500), "mandimitra_market_alerts")