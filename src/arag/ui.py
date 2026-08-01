"""Streamlit chat UI. Run with: make ui (or streamlit run src/arag/ui.py)"""

import base64
import uuid

import streamlit as st

from arag.graph import agent_graph, prepare_turn
from arag.retrieval import corpus_summary

st.set_page_config(page_title="10-K Analyst", page_icon="§", layout="centered")

st.markdown(
    """<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Serif:wght@600&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono&display=swap');
    html, body, [class*="st-"] { font-family: 'IBM Plex Sans', sans-serif; }
    [data-testid="stIconMaterial"], [data-testid^="stExpanderIcon"] {
        font-family: 'Material Symbols Rounded' !important;
    }
    h1 { font-family: 'IBM Plex Serif', serif; letter-spacing: -0.01em; }
    [data-testid="stChatMessage"] { border-left: 2px solid #E8E4DC; padding-left: 1rem; }
    [data-testid="stChatMessage"] p { font-variant-numeric: tabular-nums; }
    code { font-family: 'IBM Plex Mono', monospace; color: #7A2E2E; }
    [data-testid="stSidebar"] { background: #F7F5F0; border-right: 1px solid #E8E4DC; }
    </style>""",
    unsafe_allow_html=True,
)

STEP_LABELS = {
    "router": "routing",
    "read_image": "reading image",
    "planner": "planning",
    "execute_step": "executing",
    "dispatcher": "scheduling",
    "validator": "validating",
    "synthesizer": "writing answer",
    "direct": "answering",
}


def describe(node: str, data: dict) -> str | None:
    if node == "router":
        return f"**route** → {data.get('route')}"
    if node == "planner":
        steps = "\n".join(
            f"  {i}. `{s.get('action', 'retrieve')}` {s['query']}"
            for i, s in enumerate(data.get("plan", []), 1)
        )
        return f"**plan**\n{steps}"
    if node == "execute_step":
        r = data["step_results"][0]
        outcome = f"{len(r['docs'])} docs, sufficient={r['sufficient']}"
        return f"**{r['action']}** “{r['query'][:70]}” → {outcome}"
    if node == "read_image":
        return "**image** → extracted content added to evidence"
    if node == "validator":
        return "**validator** → " + ("retrying" if data else "ok")
    return None


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []

with st.sidebar:
    st.markdown("### Knowledge base")
    for filing in corpus_summary().split("; "):
        st.markdown(f"- {filing}")
    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat = []
        st.rerun()

st.title("10-K Analyst")
st.caption("Agentic RAG over annual reports — every figure cited, every calculation shown.")


def md(text: str) -> str:
    return text.replace("$", "\\$")  # keep streamlit from reading $ amounts as LaTeX


for role, text in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(md(text))

if prompt := st.chat_input(
    "Ask about the filings…", accept_file=True, file_type=["png", "jpg", "jpeg"]
):
    question = prompt.text
    image_b64 = (
        base64.b64encode(prompt.files[0].getvalue()).decode() if prompt.files else None
    )
    shown = question + (" 📎" if image_b64 else "")
    st.session_state.chat.append(("user", shown))
    with st.chat_message("user"):
        st.markdown(shown)

    turn, config = prepare_turn(question, image_b64, st.session_state.thread_id)

    with st.chat_message("assistant"):
        with st.status("Working…", expanded=True) as status:
            for update in agent_graph.stream(turn, config, stream_mode="updates"):
                for node, data in update.items():
                    status.update(label=STEP_LABELS.get(node, node), expanded=True)
                    if line := describe(node, data or {}):
                        st.markdown(line)
            status.update(label="done", state="complete", expanded=True)
        answer = agent_graph.get_state(config).values["final_answer"]
        st.markdown(md(answer))
    st.session_state.chat.append(("assistant", answer))
