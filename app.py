"""
app.py — Streamlit Web UI (connects to FastAPI backend at localhost:8000)

Run:
  python run.py          ← starts BOTH FastAPI + Streamlit together
  streamlit run app.py   ← Streamlit only (FastAPI must already be running)
"""

from __future__ import annotations

import time
from io import BytesIO

import requests
import streamlit as st

# ─── Config ───────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

# ─── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A Bot",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, .hero h1 { font-family: 'Outfit', sans-serif; }

/* ── Hero header with Glassmorphism ────────────────────────── */
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    padding: 3rem 2.5rem;
    border-radius: 24px;
    color: white;
    margin-bottom: 2rem;
    box-shadow: 0 20px 50px rgba(79, 70, 229, 0.3);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: ""; position: absolute; top: -100px; right: -100px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(255,255,255,0.2) 0%, rgba(255,255,255,0) 70%);
    border-radius: 50%;
}
.hero h1 { font-size: 2.8rem; font-weight: 800; margin: 0; letter-spacing: -1px; line-height: 1.1; }
.hero p { opacity: 0.9; margin: 0.8rem 0 1.2rem; font-size: 1.1rem; font-weight: 400; }
.badge-row { display: flex; gap: 0.6rem; flex-wrap: wrap; }
.hero .badge {
    background: rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 12px; padding: 0.4rem 1rem;
    font-size: 0.85rem; font-weight: 600;
    color: white;
}

/* ── Pill stats ───────────────────────────────── */
.stat-row { display: flex; flex-wrap: wrap; gap: .6rem; margin-top: 1rem; }
.stat-pill {
    background: rgba(99, 102, 241, 0.1); 
    border-radius: 10px;
    padding: .4rem .8rem; font-size: .8rem;
    font-weight: 600; color: #4f46e5;
    border: 1px solid rgba(99, 102, 241, 0.2);
}

/* ── Upload zone ──────────────────────────────── */
.upload-card {
    background: rgba(255, 255, 255, 0.03);
    border: 2px dashed rgba(255, 255, 255, 0.1);
    border-radius: 16px;
    padding: 1.5rem; text-align: center; margin-bottom: 1rem;
    transition: all 0.3s ease;
}
.upload-card:hover { border-color: #6366f1; background: rgba(99, 102, 241, 0.05); }
.upload-card h4 { color: #e2e8f0; margin: 0 0 .4rem; font-size: 1rem; }
.upload-card p { color: #94a3b8; font-size: 0.85rem; margin: 0; }

/* ── Answer card ──────────────────────────────── */
.answer-card {
    background: white; 
    border-radius: 20px; padding: 1.5rem 2rem;
    margin: 1.5rem 0; 
    box-shadow: 0 10px 30px rgba(0,0,0,0.04), 0 0 1px rgba(0,0,0,0.1);
    line-height: 1.8;
    color: #1e293b;
    font-size: 1.05rem;
}

/* ── Source badges ────────────────────────────── */
.src-badge {
    display: inline-flex; align-items: center; gap: .4rem;
    background: #f8fafc;
    border: 1px solid #e2e8f0; border-radius: 10px;
    padding: .35rem .8rem; font-size: .8rem;
    font-weight: 600; color: #475569; margin: .25rem;
    transition: all 0.2s ease;
}
.src-badge:hover { border-color: #6366f1; color: #6366f1; background: #f5f3ff; }

/* ── Chunk card ───────────────────────────────── */
.chunk-card {
    background: #fdfdff; border: 1px solid #eef2ff;
    border-radius: 16px; padding: 1.25rem; margin: .75rem 0;
    font-size: 0.9rem; line-height: 1.7;
}
.chunk-meta {
    font-size: .75rem; color: #94a3b8; font-weight: 700;
    border-bottom: 1px solid #f1f5f9; padding-bottom: .75rem; margin-bottom: .75rem;
    text-transform: uppercase; letter-spacing: 1px;
}

/* ── Input area ───────────────────────────────── */
.stTextArea textarea, .stTextInput input {
    border-radius: 16px !important; border: 2px solid #f1f5f9 !important;
    padding: 1rem 1.25rem !important;
    font-size: 1.1rem !important; transition: all 0.3s ease !important;
    background: #f8fafc !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #6366f1 !important;
    background: white !important;
    box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.1) !important;
}

/* ── Sidebar ──────────────────────────────────── */
section[data-testid="stSidebar"] { 
    background-color: #0f172a;
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p { color: #94a3b8 !important; }
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #f8fafc !important; letter-spacing: -0.5px; }

/* ── Custom Button ────────────────────────────── */
.stButton button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s ease !important;
}

/* ── Status dot ───────────────────────────────── */
.dot-green { color: #10b981; font-size: 1.1rem; }
.dot-red   { color: #ef4444; font-size: 1.1rem; }
</style>
""", unsafe_allow_html=True)


# ─── Helper: call FastAPI ──────────────────────────────────────
def api(method: str, path: str, **kwargs):
    """Thin wrapper around requests — returns (ok, data/error_str)."""
    try:
        r = getattr(requests, method)(f"{API_BASE}{path}", timeout=600, **kwargs)
        if r.status_code < 400:
            return True, r.json()
        return False, r.json().get("detail", r.text)
    except requests.exceptions.ConnectionError:
        return False, "⚠️ Cannot reach API server. Is `python run.py` running?"
    except Exception as e:
        return False, str(e)


# ─── Backend status ───────────────────────────────────────────
@st.cache_data(ttl=10)
def get_stats():
    ok, data = api("get", "/stats")
    return (ok, data)


def refresh_stats():
    st.cache_data.clear()


# ─── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-content">
        <h1>🔍 RAG Document Q&amp;A Bot</h1>
        <p>Intelligent document intelligence powered by Local LLMs.</p>
        <div class="badge-row">
            <span class="badge">⚡ Local Ollama</span>
            <span class="badge">🧠 Mistral-7B</span>
            <span class="badge">🛡️ 100% Private</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    # ── Backend status ──────────────────────────────────────
    st.markdown("## 🖥️ API Status")
    ok, stats_data = get_stats()
    if ok:
        chunks = stats_data.get("indexed_chunks", 0)
        st.markdown(
            f'<span class="dot-green">●</span> Backend online — '
            f'<strong>{chunks}</strong> chunks indexed',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="stat-row">
              <span class="stat-pill">📄 {chunks} chunks</span>
              <span class="stat-pill">🤖 {stats_data.get('embedding_model','').split('/')[-1]}</span>
              <span class="stat-pill">💬 {stats_data.get('llm_model','').split('/')[-1]}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="dot-red">●</span> Backend offline',
            unsafe_allow_html=True,
        )
        st.error(stats_data)

    st.divider()

    # ── Document upload ─────────────────────────────────────
    st.markdown("## 📤 Upload Documents")
    st.markdown(
        '<div class="upload-card">'
        '<h4>Drop files here</h4>'
        '<p>PDF • TXT • DOCX — up to 50 MB each</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="file_uploader",
    )

    if uploaded_files:
        if st.button("⬆️ Upload & Index", type="primary", use_container_width=True):
            with st.spinner(f"Uploading and indexing {len(uploaded_files)} file(s)…"):
                files_payload = [
                    ("files", (f.name, BytesIO(f.read()), f.type)) 
                    for f in uploaded_files
                ]
                ok, resp = api("post", "/upload", files=files_payload)
            
            if ok:
                st.success(resp["message"])
                refresh_stats()
                time.sleep(0.5)
                st.rerun()
            else:
                st.error(f"Upload failed: {resp}")

    st.divider()

    # ── Index existing data dir ─────────────────────────────
    st.markdown("## 🗂️ Index ./data Folder")
    col_idx, col_force = st.columns([2, 1])
    with col_force:
        force = st.checkbox("Force rebuild", key="force_idx")
    with col_idx:
        if st.button("Index Now", use_container_width=True):
            with st.spinner("Indexing…"):
                ok, resp = api("post", f"/index?force={str(force).lower()}")
            if ok:
                st.success(resp["message"])
                refresh_stats()
                st.rerun()
            else:
                st.error(resp)

    st.divider()

    # ── Retrieval settings ──────────────────────────────────
    st.markdown("## ⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (k)", 1, 10, 5)
    show_chunks = st.toggle("Show retrieved chunks", value=True)
    show_scores = st.toggle("Show relevance scores", value=True)

    st.divider()

    # ── Example questions ───────────────────────────────────
    st.markdown("## 💡 Example Queries")
    examples = [
        "What is supervised learning?",
        "How does blockchain prevent tampering?",
        "What causes climate change?",
        "What challenges do astronauts face in space?",
        "What is phishing and how to prevent it?",
        "How does Shor's algorithm break encryption?",
        "What is the best pizza recipe?",   # out-of-scope demo
    ]
    for q in examples:
        if st.button(q, use_container_width=True, key=f"ex_{q[:25]}"):
            st.session_state["prefill"] = q

    st.divider()

    # ── Danger zone ─────────────────────────────────────────
    with st.expander("🗑️ Danger Zone"):
        if st.button("Reset Index", type="secondary", use_container_width=True):
            ok, resp = api("delete", "/reset")
            if ok:
                st.success("Index cleared.")
                refresh_stats()
                st.rerun()
            else:
                st.error(resp)

    st.caption("Local RAG Bot  •  HuggingFace + FAISS + Ollama")


# ─── Session state ────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []

default_q = st.session_state.pop("prefill", "")

# ─── Query bar ────────────────────────────────────────────────
with st.form("query_form", clear_on_submit=False):
    col_q, col_btn = st.columns([5, 1])
    with col_q:
        question = st.text_input(
            "Ask a question",
            value=default_q,
            placeholder="e.g. What is machine learning?",
            label_visibility="collapsed",
            key="q_input",
        )
    with col_btn:
        submitted = st.form_submit_button("Ask →", type="primary", use_container_width=True)

# ─── Handle query ─────────────────────────────────────────────
if submitted and question.strip():
    with st.spinner("🔍 Searching & generating…"):
        ok, resp = api("post", "/query", json={"question": question.strip(), "top_k": top_k})

    if ok:
        st.session_state["history"].insert(0, {"question": question.strip(), "result": resp})
    else:
        st.error(f"Query failed: {resp}")

# ─── Results ──────────────────────────────────────────────────
for entry in st.session_state["history"]:
    q = entry["question"]
    res = entry["result"]

    st.markdown(f"### 🙋 {q}")

    # Answer
    st.markdown(
        f'<div class="answer-card">{res["answer"]}</div>',
        unsafe_allow_html=True,
    )

    # Source badges
    if res.get("sources"):
        badges = "".join(
            f'<span class="src-badge">📄 {s["file"]} • p.{s["page"]}'
            + (f' • {s["score"]:.0%}' if show_scores else "")
            + "</span>"
            for s in res["sources"]
        )
        st.markdown(f"**Sources:** {badges}", unsafe_allow_html=True)

    # Retrieved chunks
    if show_chunks and res.get("retrieved_chunks"):
        with st.expander(f"📑 {len(res['retrieved_chunks'])} retrieved chunks", expanded=False):
            for i, c in enumerate(res["retrieved_chunks"], 1):
                score = c["score"]
                color = "#22c55e" if score > 0.7 else "#f59e0b" if score > 0.5 else "#ef4444"
                st.markdown(
                    f"""
                    <div class="chunk-card">
                      <div class="chunk-meta">
                        Chunk {i} &nbsp;|&nbsp; 📄 {c['source']}
                        &nbsp;|&nbsp; Page {c['page']}
                        &nbsp;|&nbsp;
                        <span style="color:{color};font-weight:700">
                          {score:.0%} relevance
                        </span>
                      </div>
                      {c['text']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Model tag
    st.caption(f"Model: {res.get('model','unknown')}")
    st.divider()

# Clear history
if st.session_state["history"]:
    if st.button("🗑️ Clear chat history"):
        st.session_state["history"] = []
        st.rerun()

# Empty state
if not st.session_state["history"]:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#9ca3af">
      <div style="font-size:4rem">🔎</div>
      <h3 style="color:#6b7280">Ask your first question</h3>
      <p>Upload documents in the sidebar, then type a question above.</p>
    </div>
    """, unsafe_allow_html=True)
