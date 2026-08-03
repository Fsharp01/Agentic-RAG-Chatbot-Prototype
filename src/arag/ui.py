"""Streamlit chat UI. Talks to the API over HTTP only — no graph, no index, no torch."""

import base64
import json
import os
import uuid
from collections.abc import Iterator

import httpx
import streamlit as st

API_URL = os.environ.get("ARAG_API_URL", "http://localhost:8000")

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


def stream_chat(question: str, image: str | None, thread_id: str) -> Iterator[tuple[str, dict]]:
    """Yield (event, payload) from the API's SSE stream."""
    payload = {"question": question, "image": image, "thread_id": thread_id}
    with httpx.stream("POST", f"{API_URL}/chat", json=payload, timeout=600.0) as response:
        response.raise_for_status()
        event = "message"
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                yield event, json.loads(line[5:].strip())


@st.cache_data(ttl=15)
def api_status() -> tuple[str | None, list[str]]:
    """(problem message, filings). A dead API is itself the problem."""
    try:
        health = httpx.get(f"{API_URL}/health", timeout=10.0).json()
        filings = httpx.get(f"{API_URL}/corpus", timeout=30.0).json().get("filings", [])
        return health.get("problem"), filings
    except Exception:
        return (
            f"**Backend not ready** at `{API_URL}` — on a first run it is still "
            "downloading the models. `make logs` shows the progress.",
            [],
        )


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []

problem, filings = api_status()

with st.sidebar:
    st.markdown("### Knowledge base")
    for filing in filings:
        st.markdown(f"- {filing}")
    if not filings:
        st.warning("corpus unavailable")
    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat = []
        st.rerun()

st.title("10-K Analyst")
st.caption("Agentic RAG over annual reports — every figure cited, every calculation shown.")

if problem:
    st.error(problem, icon=":material/error:")


def md(text: str) -> str:
    return text.replace("$", "\\$")  # keep streamlit from reading $ amounts as LaTeX


for role, text in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(md(text))

if prompt := st.chat_input(
    "Ask about the filings…", accept_file=True, file_type=["png", "jpg", "jpeg"]
):
    question = prompt.text
    image_b64 = base64.b64encode(prompt.files[0].getvalue()).decode() if prompt.files else None
    shown = question + (" 📎" if image_b64 else "")
    st.session_state.chat.append(("user", shown))
    with st.chat_message("user"):
        st.markdown(shown)

    with st.chat_message("assistant"):
        answer = None
        with st.status("Working…", expanded=True) as status:
            try:
                for event, data in stream_chat(question, image_b64, st.session_state.thread_id):
                    if event == "node":
                        status.update(label=data["label"], expanded=True)
                        if data.get("line"):
                            st.markdown(data["line"])
                    elif event == "answer":
                        answer = data["answer"]
                    elif event == "error":
                        status.update(label="failed", state="error", expanded=False)
                        api_status.clear()
                        st.error(data["error"], icon=":material/error:")
                        st.stop()
                status.update(label="done", state="complete", expanded=True)
            except Exception as exc:
                status.update(label="failed", state="error", expanded=False)
                api_status.clear()
                st.error(f"**Cannot reach the API** at `{API_URL}` — {exc}")
                st.stop()
        st.markdown(md(answer))
    st.session_state.chat.append(("assistant", answer))
