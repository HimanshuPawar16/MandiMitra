import io
import pandas as pd
import streamlit as st

from src.data_loader import (
    load_observations,
    load_routes,
    load_msp_reference,
    load_markets,
    load_commodities,
    load_origins,
)
from src.models.anomaly_detection import detect_anomalies


@st.cache_data(show_spinner="Loading MandiMitra market data...")
def get_cached_observations() -> pd.DataFrame:
    return load_observations(enriched=True)


@st.cache_data(show_spinner=False)
def get_cached_routes() -> pd.DataFrame:
    return load_routes()


@st.cache_data(show_spinner=False)
def get_cached_msp() -> pd.DataFrame:
    return load_msp_reference()


@st.cache_data(show_spinner=False)
def get_cached_markets() -> pd.DataFrame:
    return load_markets()


@st.cache_data(show_spinner=False)
def get_cached_commodities() -> pd.DataFrame:
    return load_commodities()


@st.cache_data(show_spinner=False)
def get_cached_origins() -> pd.DataFrame:
    return load_origins()


@st.cache_data(show_spinner="Loading market alerts...")
def get_cached_alerts() -> pd.DataFrame:
    from config import settings
    precomputed = settings.DATA_RAW_DIR / "precomputed_alerts.csv"
    if precomputed.exists():
        return pd.read_csv(precomputed, parse_dates=["observation_date"])
    obs = get_cached_observations()
    return detect_anomalies(obs)


def setup_page(title: str, icon: str = "🌾") -> str:
    """Configure page layout, agri theme header, and persistent Simple/Analytics viewing mode."""
    st.set_page_config(page_title=f"{title} | MandiMitra", page_icon=icon, layout="wide")

    if "view_mode" not in st.session_state:
        st.session_state["view_mode"] = "Simple View"

    with st.sidebar:
        st.markdown("## 🌾 MandiMitra")
        st.caption("Indian Agricultural Market Intelligence & Decision Support")
        st.divider()
        mode = st.radio(
            "Viewing Mode",
            options=["Simple View", "Explore Analytics"],
            index=0 if st.session_state["view_mode"] == "Simple View" else 1,
            help="Simple View gives 30-second farmer answers. Explore Analytics unlocks interactive charts and data tables.",
        )
        st.session_state["view_mode"] = mode
        st.divider()
        st.caption("Region: Maharashtra APMCs (15 Markets, 12 Crops, 2021–2025)")
        st.caption("Data Notice: Historical prices & arrivals are synthetic for prototype demonstration.")

    return mode


def render_three_level_insight(finding: str, interpretation: str, action: str) -> None:
    """Display the standard 3-level decision block (Finding -> Interpretation -> Action)."""
    with st.container(border=True):
        st.markdown(f"**Finding:** {finding}")
        st.markdown(f"**Interpretation:** {interpretation}")
        st.markdown(f"**Recommended Action:** {action}")


def render_download_buttons(df: pd.DataFrame, filename_prefix: str) -> None:
    """Provide one-click CSV and Excel (.xlsx) report exports."""
    if df is None or df.empty:
        return
    c1, c2 = st.columns([1, 1])
    with c1:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV Report",
            data=csv_bytes,
            file_name=f"{filename_prefix}.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="MandiMitra_Report")
        st.download_button(
            label="Download Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name=f"{filename_prefix}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )