import streamlit as st

from src.utils.ui_helpers import (
    setup_page,
    get_cached_observations,
    get_cached_routes,
    get_cached_msp,
    get_cached_alerts,
)
from src.chatbot.assistant import EXAMPLE_QUESTIONS, answer_question

mode = setup_page("Ask MandiMitra", icon="💬")
obs = get_cached_observations()
routes = get_cached_routes()
msp = get_cached_msp()
alerts = get_cached_alerts()

st.title("💬 Ask MandiMitra – Natural Language Data Assistant")
st.caption("Ask questions in plain English. Every numerical answer is computed directly from MandiMitra's live dataset—never fabricated.")

st.markdown("**Try an example question:**")
cols = st.columns(2)
selected_example = None
for i, q_ex in enumerate(EXAMPLE_QUESTIONS):
    if cols[i % 2].button(q_ex, key=f"ex_{i}", width="stretch"):
        selected_example = q_ex

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

user_prompt = st.chat_input("Ask about mandi prices, arrivals, forecasts, MSP, or best market...")
active_q = selected_example or user_prompt

if active_q:
    res = answer_question(active_q, obs, routes, msp, alerts)
    st.session_state["chat_history"].append({
        "question": active_q,
        "answer": res["answer"],
        "calculation": res["calculation"],
    })

for item in reversed(st.session_state["chat_history"]):
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.markdown(item["answer"])
        if item["calculation"]:
            with st.expander("View calculation & data source"):
                st.code(item["calculation"], language="text")