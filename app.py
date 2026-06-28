"""
app.py
======
Streamlit web interface for the Customer Support AI Agent.

Features
--------
- Beautiful dark-themed chat UI with a modern design.
- Expandable "Agent Thought Process" panel showing every ReAct step.
- Sidebar with sample questions and mode indicator.
- Real-time streaming-style display of agent traces.
- Clear conversation history button.
"""

from __future__ import annotations

import streamlit as st

# ── Page config must be the very first Streamlit call ──────────────────────
st.set_page_config(
    page_title="ShopBot AI – Customer Support",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Now safe to import project modules ─────────────────────────────────────
from agent import run_agent_with_trace

# ---------------------------------------------------------------------------
# Custom CSS — dark glassmorphism theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Global reset ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hide default Streamlit chrome (but keep sidebar toggle button visible) ── */
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* ── App background ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
        min-height: 100vh;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.04);
        border-right: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(12px);
    }

    /* ── Chat bubbles ── */
    .chat-bubble-user {
        background: linear-gradient(135deg, #6c63ff 0%, #a855f7 100%);
        color: #fff;
        border-radius: 18px 18px 4px 18px;
        padding: 14px 18px;
        margin: 8px 0;
        max-width: 75%;
        margin-left: auto;
        box-shadow: 0 4px 20px rgba(108,99,255,0.35);
        font-size: 0.95rem;
        line-height: 1.5;
        animation: slideInRight 0.25s ease-out;
    }

    .chat-bubble-agent {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        color: #e8e8f0;
        border-radius: 18px 18px 18px 4px;
        padding: 14px 18px;
        margin: 8px 0;
        max-width: 80%;
        box-shadow: 0 4px 20px rgba(0,0,0,0.25);
        font-size: 0.95rem;
        line-height: 1.6;
        animation: slideInLeft 0.25s ease-out;
    }

    /* ── Trace / thought cards ── */
    .trace-thought {
        background: rgba(108,99,255,0.12);
        border-left: 3px solid #6c63ff;
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.88rem;
        color: #c4b5fd;
    }

    .trace-action {
        background: rgba(59,130,246,0.12);
        border-left: 3px solid #3b82f6;
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.88rem;
        color: #93c5fd;
    }

    .trace-observation {
        background: rgba(16,185,129,0.10);
        border-left: 3px solid #10b981;
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.82rem;
        color: #6ee7b7;
        font-family: 'Courier New', monospace;
        white-space: pre-wrap;
        word-break: break-all;
    }

    .trace-final {
        background: rgba(245,158,11,0.12);
        border-left: 3px solid #f59e0b;
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.88rem;
        color: #fcd34d;
    }

    /* ── Metric chips ── */
    .chip {
        display: inline-block;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.78rem;
        color: #a0aec0;
        margin: 2px 4px 2px 0;
    }

    .chip-green  { border-color: rgba(16,185,129,0.5); color: #6ee7b7; }
    .chip-purple { border-color: rgba(108,99,255,0.5); color: #c4b5fd; }
    .chip-blue   { border-color: rgba(59,130,246,0.5); color: #93c5fd; }

    /* ── Input area ── */
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 12px;
        color: #e8e8f0;
        font-family: 'Inter', sans-serif;
    }

    .stTextInput > div > div > input:focus {
        border-color: #6c63ff;
        box-shadow: 0 0 0 3px rgba(108,99,255,0.2);
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    /* ── Animations ── */
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(20px); }
        to   { opacity: 1; transform: translateX(0); }
    }

    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-20px); }
        to   { opacity: 1; transform: translateX(0); }
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #6c63ff;
        margin: 16px 0 8px;
    }

    /* ── Dividers ── */
    hr { border-color: rgba(255,255,255,0.08); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user"|"assistant", "content": str, "trace": list}

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛍️ ShopBot AI")
    st.markdown(
        "<p style='color:#a0aec0; font-size:0.85rem;'>An AI customer support agent "
        "powered by the ReAct reasoning framework.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("---")



    # Sample questions
    st.markdown("<div class='section-header'>💬 Sample Questions</div>", unsafe_allow_html=True)

    sample_questions = [
        "Where is order ORD-1002?",
        "What is the status of order ORD-1005?",
        "Tell me about product P-101.",
        "Show me running shoes under ₹6000.",
        "Is there a cheaper alternative to the shoes in order ORD-1002?",
        "Find wireless headphones.",
        "What is in order ORD-1003?",
        "I need fitness equipment.",
        "Where is order ORD-9999?",   # invalid order
        "Tell me about product P-999.",  # invalid product
    ]

    for q in sample_questions:
        if st.button(q, key=f"sample_{q}", use_container_width=True):
            st.session_state["pending_question"] = q

    st.markdown("---")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    "<h1 style='color:#e8e8f0; margin-bottom:4px;'>🛍️ ShopBot AI</h1>"
    "<p style='color:#a0aec0; font-size:0.95rem; margin-top:0;'>"
    "Your intelligent customer support assistant — powered by ReAct reasoning.</p>",
    unsafe_allow_html=True,
)

st.markdown("---")

# ---------------------------------------------------------------------------
# Chat history display
# ---------------------------------------------------------------------------
chat_container = st.container()

with chat_container:
    if not st.session_state.messages:
        st.markdown(
            "<div style='text-align:center; padding: 40px 0; color:#6c757d;'>"
            "<div style='font-size:3rem;'>🤖</div>"
            "<p style='font-size:1.1rem; margin-top:12px;'>Hi! I'm ShopBot AI.<br>"
            "Ask me about orders, products, or find alternatives.<br>"
            "<span style='font-size:0.85rem; color:#495057;'>Try a sample question from the sidebar →</span></p>"
            "</div>",
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f"<div class='chat-bubble-user'>👤 {msg['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='chat-bubble-agent'>🤖 {msg['content']}</div>",
                unsafe_allow_html=True,
            )



# ---------------------------------------------------------------------------
# Input area
# ---------------------------------------------------------------------------
st.markdown("---")

col_input, col_send = st.columns([5, 1])

# Handle sample question injection from sidebar buttons
pending = st.session_state.pop("pending_question", None)

with col_input:
    user_input = st.text_input(
        "Ask a question…",
        value=pending or "",
        placeholder="e.g. Where is order ORD-1002? or Show me running shoes under ₹6000.",
        label_visibility="collapsed",
        key="user_input_field",
    )

with col_send:
    send_clicked = st.button("Send 🚀", use_container_width=True, type="primary")

# Process the question
question_to_process = None
if send_clicked and user_input.strip():
    question_to_process = user_input.strip()
elif pending:
    question_to_process = pending.strip()

if question_to_process:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question_to_process})

    # Call agent — returns (answer, trace)
    with st.spinner("🧠 Agent is reasoning…"):
        answer, trace = run_agent_with_trace(question_to_process)

    # Add agent response
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "trace": trace}
    )

    st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    "<div style='text-align:center; color:#4a4a6a; font-size:0.75rem; margin-top:20px;'>"
    "ShopBot AI &nbsp;|&nbsp; ReAct Agent Demo &nbsp;|&nbsp; Built with Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
