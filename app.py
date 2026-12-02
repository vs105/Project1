"""Streamlit chat UI for the Parliament Bills chatbot.

Run from the project directory: streamlit run app.py
Groq is optional. With no key, or with Local mode selected, the app uses
local planning, the metadata database and local document retrieval/composition.
"""
from __future__ import annotations

import os
import base64
from pathlib import Path
from typing import Any

import streamlit as st

from step3_build_brain import Brain, MODEL_NAME as EMBED_MODEL
from step4_talk import FactsMode, answer_question, format_sources, get_facts


def brain_model(brain_dir: str) -> str:
    """Return the embedding model recorded for this brain, if available."""
    path = os.path.join(brain_dir, "cache_model.txt")
    try:
        with open(path, encoding="utf-8") as handle:
            recorded = handle.read().strip()
        return recorded or EMBED_MODEL
    except (OSError, UnicodeError):
        return EMBED_MODEL


PROJECT_DIR = Path(__file__).resolve().parent
ASSET_DIR = PROJECT_DIR / "ui" / "assets"


def asset_data_uri(name: str) -> str:
    """Read a bundled UI image as a data URI for Streamlit's embedded page."""
    path = ASSET_DIR / name
    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


st.set_page_config(page_title="Parliament Bills Chatbot", page_icon="🇮🇳", layout="wide")

banner_image = asset_data_uri("parliament-banner.jpg")
emblem_image = asset_data_uri("national-emblem.png")
sidebar_art = asset_data_uri("parliament-sidebar.png")
assistant_avatar = str(ASSET_DIR / "assistant-avatar.png")
assistant_avatar_data = asset_data_uri("assistant-avatar.png")

st.markdown(
    f"""
    <style>
      #MainMenu, footer, .stDeployButton, [data-testid="stDeployButton"],
      [data-testid="stAppDeployButton"], .stAppDeployButton {{ display: none !important; }}
      [data-testid="stHeader"] {{ background: transparent; }}
      .block-container {{ padding: .7rem 2rem 2rem; max-width: 1500px; }}
      .hero-banner {{
        min-height: 190px; display: flex; align-items: center; padding: 25px 28px;
        background-image: linear-gradient(90deg, rgba(255,253,252,.99) 0%, rgba(255,253,252,.94) 38%, rgba(255,253,252,.34) 57%, rgba(255,253,252,0) 73%),
          url("{banner_image}");
        background-size: 100% 100%, auto 100%; background-position: center, right center;
        background-repeat: no-repeat; border: 1px solid #e1e5ed; border-radius: 8px;
        overflow: hidden; margin-bottom: .65rem;
      }}
      .hero-copy {{ max-width: 58%; padding-left: 19px; position: relative; }}
      .hero-copy::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px; background: linear-gradient(#ef8b27 0 33%, #f7f4ed 33% 66%, #16834b 66%); }}
      .hero-copy h1 {{ margin: 0; color: #111c3a; font: 700 clamp(1.75rem, 3.2vw, 2.65rem)/1.06 Georgia, "Times New Roman", serif; letter-spacing: -.025em; }}
      .hero-copy p {{ margin: .65rem 0 0 .1rem; color: #18213a; font: 400 1rem/1.45 Arial, sans-serif; max-width: 440px; }}
      .page-meta {{ color: #64718a; font-size: .82rem; margin: .1rem 0 .6rem; }}
      [data-testid="stSidebar"] > div:first-child {{ background: #142744; }}
      [data-testid="stSidebar"] {{ width: clamp(200px, 18.5vw, 285px) !important; border-right: 1px solid #263e62; }}
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{ color: #eef3fc; }}
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: #dce4f1; }}
      .sidebar-brand {{ text-align: center; padding: .25rem .2rem .8rem; color: #f6f4ee; }}
      .sidebar-brand img {{ width: 56px; height: 86px; object-fit: contain; display: block; margin: 0 auto .65rem; }}
      .sidebar-brand h2 {{ margin: 0; color: #fff; font: 500 1.48rem/1.12 Georgia, "Times New Roman", serif; }}
      .sidebar-brand p {{ margin: .55rem 0 .25rem; color: #dfe6f0; font: italic 1rem Georgia, serif; }}
      .sidebar-nav-label {{ margin: .7rem 0 .35rem; padding-top: .75rem; border-top: 1px solid rgba(255,255,255,.16); color: #cad5e7; font: 600 .72rem Arial, sans-serif; letter-spacing: .02em; }}
      [data-testid="stSidebar"] .stButton > button {{
        color: #f5f7fc; background: #315688; border: 1px solid #315688;
        border-radius: 11px; min-height: 42px; text-align: left; font-size: .88rem;
      }}
      [data-testid="stSidebar"] .stButton > button:hover {{ background: #3d6398; border-color: #6c89b4; color: #fff; }}
      .coverage-card {{ border: 1px solid #496285; border-radius: 11px; padding: .7rem .75rem; margin: .8rem 0; color: #edf3ff; font: 400 .78rem/1.4 Arial, sans-serif; background: rgba(5,16,34,.14); }}
      .sidebar-art {{ display:block; width:100%; margin-top:.4rem; border-radius:4px; }}
      .sidebar-art img {{ display:block; width:100%; height:auto; }}
      [data-testid="stExpander"] {{ border-color: rgba(255,255,255,.2); color:#fff; }}
      [data-testid="stSidebar"] [data-testid="stExpander"] summary {{ color:#f5f7fc; }}
      .stButton > button {{ background:#f0f1ff; border:1px solid #d5daf1; border-radius:999px; color:#172440; }}
      .stButton > button:hover {{ border-color:#8da3d1; color:#142744; }}
      [data-testid="stChatMessage"] {{
        background: #fff; border: 1px solid #d7deec; border-radius: 15px;
        padding: .6rem .9rem; margin-bottom:.7rem; box-shadow:0 2px 7px rgba(22,43,77,.045);
      }}
      [data-testid="stChatMessage"] p {{ line-height:1.5; }}
      [data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2,
      [data-testid="stChatMessage"] h3 {{ font-family: Georgia, "Times New Roman", serif; color:#121d3a; }}
      [data-testid="stChatMessage"][aria-label*="user"],
      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
        max-width: 74%; margin-left: auto; background:#142744; border-color:#142744; color:#fff;
      }}
      [data-testid="stChatMessage"][aria-label*="user"] [data-testid="stMarkdownContainer"],
      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stMarkdownContainer"],
      [data-testid="stChatMessage"][aria-label*="user"] p,
      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) p {{ color:#fff; }}
      .welcome-message {{ display:flex; align-items:center; gap:10px; max-width:740px; margin:.7rem 0 1rem; }}
      .welcome-message img {{ width:40px; height:40px; border-radius:50%; object-fit:cover; }}
      .welcome-message span {{ padding:10px 14px; border-radius:17px; background:#e9edf6; color:#18223c; font-size:.92rem; }}
      [data-testid="stChatInput"] textarea {{ border-radius:16px; border-color:#cbd3e3; background:#fff; }}
      [data-testid="stChatInput"] {{ padding-top:.2rem; }}
      @media (max-width: 720px) {{
        .block-container {{ padding: .5rem .75rem 1.25rem; }}
        .hero-banner {{ min-height: 155px; padding: 17px 14px; background-size:100% 100%, auto 100%; }}
        .hero-copy {{ max-width:75%; padding-left:12px; }}
        .hero-copy h1 {{ font-size:1.65rem; }}
        .hero-copy p {{ font-size:.82rem; }}
      }}
      @media print {{
        [data-testid="stSidebar"], [data-testid="stChatInput"], [data-testid="stHeader"], .stButton {{ display:none !important; }}
        .block-container {{ max-width:100%; padding-top:0; }}
      }}
    </style>
    <header class="hero-banner" aria-label="Parliament Bills Chatbot">
      <div class="hero-copy"><h1>Parliament Bills Chatbot</h1>
        <p>Get answers about India’s parliamentary bills, summaries, and more.</p></div>
    </header>
    """,
    unsafe_allow_html=True,
)

# The index folder and embedding model are NOT user settings: they must match
# the index built by step3_build_brain.py, so they are fixed in code instead of
# being offered as fields anyone can type into.
brain_dir = os.path.abspath("./brain")
top_n = 3

examples = [
    "Who proposed Rajya Sabha Bill No. II of 2023?",
    "Who proposed Lok Sabha Bill No. 370 of 2019?",
    "When was Lok Sabha Bill No. 370 of 2019 passed?",
]

# Keep the visible conversation separate from the short planner history.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "last_filters" not in st.session_state:
    st.session_state.last_filters = None

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
          <img src="{emblem_image}" alt="National Emblem of India">
          <h2>Lok Sabha<br>Bills Chatbot</h2>
          <p>Ask. Explore. Understand.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("💬　New Chat", use_container_width=True, key="new_chat"):
        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.session_state.last_filters = None
        st.session_state.pop("pending_question", None)
        st.rerun()
    st.markdown('<div class="sidebar-nav-label">★　Popular Queries</div>', unsafe_allow_html=True)
    st.caption("Choose a suggested question from the chat panel.")
    with st.expander("About"):
        st.write("Search local parliamentary bill records and, when enabled, the indexed text of bill documents.")
    with st.expander("Sources"):
        st.write("Answers use the local metadata table, introduced bill PDFs, and the optional local clause index. Source details appear with each answer when available.")
    facts = get_facts()
    record_count = len(facts.bills) if facts is not None else 0
    count_label = f"{record_count:,}" if record_count else "Local"
    st.markdown(
        f'<div class="coverage-card">▥　Access to<br><strong>{count_label} bill records</strong><br>Lok Sabha &amp; Rajya Sabha · 2004–2026</div>'
        f'<div class="sidebar-art"><img src="{sidebar_art}" alt="Illustration of the Parliament building with the Indian tricolour"></div>',
        unsafe_allow_html=True,
    )

# Settings live behind a gear button, as in any app - the page itself stays clean.
# (Older Streamlit versions without popover fall back to the sidebar.)
_head_left, _head_right = st.columns([12, 1])
with _head_left:
    try:
        from step4_talk import _as_of
        as_of_label = _as_of()
    except Exception:
        as_of_label = "the available data snapshot"
    st.markdown(
        f'<div class="page-meta">Lok Sabha &amp; Rajya Sabha records · Snapshot: {as_of_label}</div>',
        unsafe_allow_html=True,
    )
with _head_right:
    _settings = st.popover("⚙️", help="Settings") if hasattr(st, "popover") else st.sidebar
with _settings:
        document_search = st.checkbox("Enable document search (clause-level answers)", value=False,
            help="Off: answers from the records table and the introduced-bill PDFs. On: also searches the indexed clause text.")
        mode = st.radio(
            "Answer mode", ["exact", "explain"], index=0,
            help="Exact quotes the source wording. Explain rephrases it in simpler language when a language model is connected.",
        )
        show_chunks = st.checkbox("Show source extracts with answers", value=False,
            help="Displays the exact passages each answer is based on.")
        local_only = st.checkbox("Local mode (no internet calls)", value=True,
            help="Every step stays on this computer.")
        st.caption("Print / save as PDF: press **Ctrl+P**.")

suggested_model = brain_model(brain_dir) if document_search else EMBED_MODEL
embed_model = suggested_model

# No on-screen key field: an external language model is used only when a key
# is set in the environment; otherwise every answer is extractive and local.
api_key = os.environ.get("GROQ_API_KEY", "")


@st.cache_resource(show_spinner="Loading bill search index ...")
def load_brain(path: str, model: str) -> Brain:
    return Brain(path, model)


brain = FactsMode()
if document_search:
    try:
        brain = load_brain(brain_dir, embed_model.strip() or suggested_model)
    except (SystemExit, Exception) as exc:
        st.warning('Document search is unavailable; metadata and intro-PDF questions still work. '
                   f'Index message: {type(exc).__name__}: {exc}')
if isinstance(brain, FactsMode):
    answer_scope = 'Records table + introduced-bill PDFs'
else:
    answer_scope = 'Records table + introduced-bill PDFs + clause index'
st.markdown(f'<div class="page-meta">Answering from: {answer_scope}</div>', unsafe_allow_html=True)

st.markdown('<div class="page-meta" style="margin-top:.5rem">Popular queries</div>', unsafe_allow_html=True)
columns = st.columns(len(examples))
for index, (column, example) in enumerate(zip(columns, examples)):
    if column.button(example, use_container_width=True, key=f"example_{index}"):
        st.session_state.pending_question = example

if not st.session_state.messages:
    st.markdown(
        f'<div class="welcome-message"><img src="{assistant_avatar_data}" alt="Chatbot"><span>Namaste! Ask about a bill, its status, dates, introducer, or provisions.</span></div>',
        unsafe_allow_html=True,
    )

for message in st.session_state.messages:
    avatar = assistant_avatar if message["role"] == "assistant" else "👤"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

prompt = st.chat_input("Ask about a bill, its provisions, dates or status ...")
prompt = prompt or st.session_state.pop("pending_question", None)

if prompt:
    prompt = str(prompt).strip()
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        # An empty key deliberately selects the local path. Checking Local mode
        # also suppresses Groq even when GROQ_API_KEY is set in the environment.
        effective_key = api_key.strip()
        no_llm = bool(local_only or not effective_key)
        with st.spinner("Checking bill metadata and searching its text ..."):
            try:
                brain.last_filters = st.session_state.last_filters
                reply, hits, used = answer_question(
                    brain,
                    prompt,
                    mode=mode,
                    api_key=effective_key,
                    llm_models=None,
                    top_n=top_n,
                    history=st.session_state.conversation_history[-4:],
                    last_filters=st.session_state.last_filters,
                    no_llm=no_llm,
                    mock_llm=False,
                )
            except SystemExit as exc:
                reply, hits, used = str(exc) or "The answer service failed.", [], "error"
            except Exception as exc:
                reply, hits, used = f"{type(exc).__name__}: {exc}", [], "error"

        st.session_state.last_filters = getattr(brain, "last_filters", None)
        full = f"{reply}\n\n**Answer path:** `{used}`"
        if hits:
            full += "\n\n**Sources**\n```text\n" + format_sources(hits) + "\n```"
        if show_chunks and hits:
            for number, hit in enumerate(hits, 1):
                text = hit.get("chunk", {}).get("text", "")
                full += f"\n\n**Extract {number}:**\n\n{text[:1200]}"

        st.session_state.messages.append({"role": "assistant", "content": full})
        st.session_state.conversation_history.append((prompt, str(reply)))
        st.session_state.conversation_history = st.session_state.conversation_history[-4:]
        with st.chat_message("assistant", avatar=assistant_avatar):
            st.markdown(full)

st.markdown(
    '<div class="page-meta" style="margin-top:.8rem">Bills whose documents are scans may have metadata-only answers; the response will say when the text is unavailable.</div>',
    unsafe_allow_html=True,
)
