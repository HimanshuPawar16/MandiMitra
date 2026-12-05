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

# Safely read API key from local environment or Streamlit Cloud Secrets
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

st.title("💬 Ask MandiMitra – Agricultural Data Assistant")

use_ai = st.toggle(
    "Use Gemini AI for custom questions (default buttons always answer instantly)",
    value=bool(api_key),
    disabled=not bool(api_key),
)

if api_key and use_ai:
    st.caption("⚡ Quick buttons use instant local engine | 🟢 Custom chat questions stream via Gemini AI (English, Hindi & Marathi).")
else:
    st.caption("⚡ Running in Instant Local Pandas Mode — zero API latency.")

st.markdown("**Quick questions (instant local answers):**")
cols = st.columns(2)
selected_example = None
for i, q_ex in enumerate(EXAMPLE_QUESTIONS):
    if cols[i % 2].button(q_ex, key=f"ex_{i}", width="stretch"):
        selected_example = q_ex

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

for item in st.session_state["chat_history"]:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.markdown(item["answer"])
        if item.get("calculation"):
            with st.expander("View underlying data calculation"):
                st.code(item["calculation"], language="text")

user_prompt = st.chat_input("Ask a custom question in English, Hindi, or Marathi...")
active_q = selected_example or user_prompt

if active_q:
    with st.chat_message("user"):
        st.write(active_q)

    local_res = answer_question(active_q, obs, routes, msp, alerts)
    is_default_btn = selected_example is not None

    with st.chat_message("assistant"):
        # Default buttons OR toggle OFF -> Instant local Pandas answer
        if is_default_btn or not (api_key and use_ai):
            full_reply = local_res["answer"]
            st.markdown(full_reply)
        else:
            # Custom typed question -> Stream via Gemini with 10s timeout + fallback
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

        if local_res["calculation"]:
            with st.expander("View underlying data calculation"):
                st.code(local_res["calculation"], language="text")

    st.session_state["chat_history"].append({
        "question": active_q,
        "answer": full_reply,
        "calculation": local_res["calculation"],
    })