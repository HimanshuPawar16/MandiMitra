import os
import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    get_cached_routes,
    get_cached_msp,
    get_cached_alerts,
)
from src.chatbot.assistant import EXAMPLE_QUESTIONS, answer_question, stream_ai_answer

mode = setup_page("Ask MandiMitra", icon="💬")
obs = get_cached_observations()
routes = get_cached_routes()
msp = get_cached_msp()
alerts = get_cached_alerts()

# Safely read API key from Streamlit Cloud Secrets or local environment
# Safely read API key from Streamlit Cloud Secrets or local environment
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None
        
st.title("💬 Ask MandiMitra – Real-Time AI Assistant")
if api_key:
    st.caption("🟢 Live Gemini AI Streaming enabled (grounded in verified MandiMitra data — supports English, Hindi & Marathi).")
else:
    st.caption("🟡 Running in Offline Pandas Mode (add `GEMINI_API_KEY` in Streamlit Secrets to enable live AI streaming).")

st.markdown("**Try an example question:**")
cols = st.columns(2)
selected_example = None
for i, q_ex in enumerate(EXAMPLE_QUESTIONS):
    if cols[i % 2].button(q_ex, key=f"ex_{i}", width="stretch"):
        selected_example = q_ex

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Render prior messages in chronological order
for item in st.session_state["chat_history"]:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.markdown(item["answer"])
        if item.get("calculation"):
            with st.expander("View underlying data calculation"):
                st.code(item["calculation"], language="text")

user_prompt = st.chat_input("Ask in English, Hindi, or Marathi about prices, forecasts, MSP, or best mandi...")
active_q = selected_example or user_prompt

if active_q:
    with st.chat_message("user"):
        st.write(active_q)

    base_calc = answer_question(active_q, obs, routes, msp, alerts)["calculation"]

    with st.chat_message("assistant"):
        full_reply = st.write_stream(
            stream_ai_answer(
                question=active_q,
                obs_df=obs,
                routes_df=routes,
                msp_df=msp,
                alerts_df=alerts,
                api_key=api_key,
                chat_history=st.session_state["chat_history"],
            )
        )
        if base_calc:
            with st.expander("View underlying data calculation"):
                st.code(base_calc, language="text")

    st.session_state["chat_history"].append({
        "question": active_q,
        "answer": full_reply,
        "calculation": base_calc,
    })