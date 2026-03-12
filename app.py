# app.py — DocMind AI v3 — Clean, Readable, Fixed

import os
import time
import streamlit as st

from src.pdf_loader import load_all_pdfs
from src.text_splitter import split_documents
from src.embeddings import create_vector_store, load_vector_store, vector_store_exists
from src.rag_pipeline import build_rag_chain, ask_question
from config import DATA_DIR

st.set_page_config(
    page_title="DocMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Inter:wght@300;400;500;600&display=swap');

/* ── Base ── */
html, body, .stApp {
    background: #0f0f1a !important;
    color: #f1f0fb !important;
    font-family: 'Inter', sans-serif !important;
}
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }
.block-container {
    padding: 2rem 2.5rem 7rem 2.5rem !important;
    max-width: 900px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #13131f !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
}
[data-testid="stSidebar"] > div { padding: 1.4rem 1.2rem !important; }

/* ── Brand ── */
.brand {
    display: flex; align-items: center; gap: 10px;
    padding-bottom: 1.2rem;
    border-bottom: 1px solid rgba(255,255,255,0.07);
    margin-bottom: 1.4rem;
}
.brand-icon {
    width: 40px; height: 40px;
    background: linear-gradient(135deg, #7c3aed, #db2777);
    border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem; flex-shrink: 0;
}
.brand-name {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem; font-weight: 800;
    color: #ffffff !important;
}
.brand-sub { font-size: 0.67rem; color: #6b7280; }

/* ── Sidebar labels ── */
.slabel {
    font-size: 0.67rem; font-weight: 600;
    letter-spacing: 0.1em; text-transform: uppercase;
    color: #6b7280; margin: 1.2rem 0 0.6rem;
}

/* ── File pill ── */
.fpill {
    display: flex; align-items: center; gap: 8px;
    background: rgba(124,58,237,0.1);
    border: 1px solid rgba(124,58,237,0.2);
    border-radius: 9px; padding: 7px 11px; margin-bottom: 5px;
}
.fpill-name { flex:1; font-size:0.8rem; color:#c4b5fd; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.fpill-size { font-size:0.68rem; color:#6b7280; }

/* ── Status badges ── */
.s-ready {
    display:flex; align-items:center; gap:8px;
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.25);
    border-radius: 9px; padding: 8px 13px;
    font-size: 0.8rem; color: #34d399; font-weight: 500;
}
.s-wait {
    display:flex; align-items:center; gap:8px;
    background: rgba(245,158,11,0.1);
    border: 1px solid rgba(245,158,11,0.25);
    border-radius: 9px; padding: 8px 13px;
    font-size: 0.8rem; color: #fbbf24; font-weight: 500;
}
.dot { width:7px; height:7px; border-radius:50%; background:currentColor; animation:blink 2s infinite; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #6d28d9) !important;
    color: #ffffff !important;
    border: none !important; border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important; font-size: 0.87rem !important;
    width: 100% !important; padding: 0.6rem 1rem !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.35) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(124,58,237,0.5) !important;
}
.clearbtn > button {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #9ca3af !important; box-shadow: none !important;
}
.clearbtn > button:hover { background: rgba(255,255,255,0.09) !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] section {
    background: rgba(124,58,237,0.06) !important;
    border: 2px dashed rgba(124,58,237,0.3) !important;
    border-radius: 13px !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: rgba(124,58,237,0.55) !important;
    background: rgba(124,58,237,0.1) !important;
}
[data-testid="stFileUploader"] section p,
[data-testid="stFileUploader"] section span {
    color: #a78bfa !important;
}
[data-testid="stFileUploader"] label { display:none !important; }

/* ── Hero ── */
.hero { padding: 1.5rem 0 1rem; }
.hero-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 100px; padding: 4px 14px;
    font-size: 0.7rem; font-weight: 600; color: #a78bfa;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 1rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem; font-weight: 800; line-height: 1.12;
    letter-spacing: -0.02em;
    background: linear-gradient(130deg, #ffffff 30%, #a78bfa 65%, #f472b6 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 0.75rem;
}
.hero-sub {
    font-size: 0.95rem; color: #9ca3af;
    font-weight: 400; line-height: 1.65; max-width: 520px;
}

/* ── Divider ── */
.hdiv {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(124,58,237,0.3), transparent);
    margin: 1.5rem 0;
}

/* ── Stats ── */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin-bottom: 1.5rem; }
.scard {
    background: #1a1a2e; border: 1px solid rgba(255,255,255,0.07);
    border-radius: 13px; padding: 1rem; text-align: center;
}
.scard-num { font-family:'Syne',sans-serif; font-size:1.6rem; font-weight:800; color:#a78bfa; }
.scard-lbl { font-size:0.65rem; color:#6b7280; text-transform:uppercase; letter-spacing:0.07em; margin-top:3px; }

/* ── Empty state ── */
.empty { text-align:center; padding:3rem 1rem; }
.empty-ico { font-size:2.8rem; margin-bottom:0.9rem; opacity:0.4; }
.empty-ttl { font-family:'Syne',sans-serif; font-size:1.15rem; font-weight:800; color:#6b7280; margin-bottom:0.4rem; }
.empty-sub { font-size:0.85rem; color:#4b5563; line-height:1.65; }
.chips { display:flex; flex-wrap:wrap; gap:7px; margin-top:1.2rem; justify-content:center; }
.chip {
    background: rgba(124,58,237,0.1);
    border: 1px solid rgba(124,58,237,0.22);
    border-radius: 100px; padding: 5px 14px;
    font-size: 0.75rem; color: #a78bfa; cursor:pointer;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    padding: 0.4rem 0 !important;
    border: none !important;
}

/* User bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stMarkdownContainer"] {
    color: #ffffff !important;
}

/* Assistant bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stMarkdownContainer"] ol {
    color: #e2e0f0 !important;
    font-size: 0.93rem !important;
    line-height: 1.7 !important;
}

/* All text in chat forced visible */
[data-testid="stChatMessage"] * {
    color: #e2e0f0 !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) * {
    color: #ffffff !important;
}

/* ── Chat input fixed at bottom ── */
[data-testid="stChatInput"] {
    position: fixed !important;
    bottom: 0 !important; left: 0 !important; right: 0 !important;
    background: #0f0f1a !important;
    border-top: 1px solid rgba(255,255,255,0.08) !important;
    padding: 1rem 1.5rem 1.2rem !important;
    z-index: 999 !important;
}
[data-testid="stChatInput"] > div {
    max-width: 860px; margin: 0 auto;
    background: #1a1a2e !important;
    border: 1px solid rgba(124,58,237,0.35) !important;
    border-radius: 14px !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #f1f0fb !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.92rem !important;
    caret-color: #a78bfa !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #4b5563 !important; }
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #7c3aed, #db2777) !important;
    border-radius: 9px !important; border: none !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #1a1a2e !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 10px !important; margin-top: 0.5rem !important;
}
[data-testid="stExpander"] summary {
    color: #6b7280 !important; font-size: 0.8rem !important;
}
[data-testid="stExpander"] summary:hover { color: #a78bfa !important; }

/* Source card */
.srccard {
    background: #13131f;
    border-left: 3px solid #7c3aed;
    border-radius: 7px;
    padding: 10px 14px;
    margin-top: 6px;
    font-size: 0.78rem;
    color: #9ca3af !important;
    line-height: 1.55;
}
.srccard-title { color: #a78bfa !important; font-weight:500; margin-bottom:5px; font-size:0.8rem; }

/* ── Alerts ── */
[data-testid="stSuccess"] {
    background: rgba(16,185,129,0.08) !important;
    border: 1px solid rgba(16,185,129,0.2) !important;
    border-radius: 10px !important; color: #34d399 !important;
}
[data-testid="stAlert"] { border-radius: 10px !important; }

/* ── Progress ── */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #7c3aed, #db2777) !important;
    border-radius: 100px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 3px; }
::-webkit-scrollbar-thumb { background: rgba(124,58,237,0.35); border-radius:10px; }

/* ── Fix white space + alignment of chat input ── */
.stChatFloatingInputContainer,
.stChatFloatingInputContainer > div,
.stChatFloatingInputContainer > div > div,
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottom"] > div > div,
section.main > div:last-child,
div[class*="floatingInput"],
div[class*="InputContainer"],
div[class*="chatInput"] {
    background: #0f0f1a !important;
    border-color: transparent !important;
}
/* Full width centered input bar */
[data-testid="stBottom"] {
    left: 0 !important;
    right: 0 !important;
    width: 100% !important;
    padding: 0.8rem 2rem 1rem 2rem !important;
    background: #0f0f1a !important;
    border-top: 1px solid rgba(255,255,255,0.07) !important;
    box-sizing: border-box !important;
}
[data-testid="stBottom"] > div {
    max-width: 700px !important;
    margin: 0 auto !important;
    width: 100% !important;
    background: #0f0f1a !important;
    box-sizing: border-box !important;
}
[data-testid="stBottom"] > div > div {
    width: 100% !important;
    background: #0f0f1a !important;
}
[data-testid="stChatInput"] {
    width: 100% !important;
    background: #1a1a2e !important;
    border: 1px solid rgba(124,58,237,0.35) !important;
    border-radius: 14px !important;
    box-sizing: border-box !important;
}
[data-testid="stChatInput"] {
    background: #1a1a2e !important;
    border: 1px solid rgba(124,58,237,0.35) !important;
    border-radius: 14px !important;
    width: 100% !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #f1f0fb !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.92rem !important;
    caret-color: #a78bfa !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #4b5563 !important; }
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #7c3aed, #db2777) !important;
    border-radius: 9px !important; border: none !important;
}
.stApp > div > div > div:last-child { background: #0f0f1a !important; }
[data-testid="stChatInput"] ~ div,
[data-testid="stChatInput"] + div { background: #0f0f1a !important; }
</style>
""", unsafe_allow_html=True)


# ── Helper ────────────────────────────────────────────────────────────────────
def fmt_size(b):
    if b < 1024: return f"{b}B"
    if b < 1048576: return f"{b/1024:.0f}KB"
    return f"{b/1048576:.1f}MB"


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🧠</div>
        <div>
            <div class="brand-name">DocMind AI</div>
            <div class="brand-sub">Powered by Groq + RAG</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Upload
    st.markdown('<div class="slabel">📎 Upload PDFs</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("upload", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")

    os.makedirs(DATA_DIR, exist_ok=True)

    if uploaded:
        for uf in uploaded:
            with open(os.path.join(DATA_DIR, uf.name), "wb") as f:
                f.write(uf.getbuffer())

    # Show loaded files
    pdfs = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")] if os.path.exists(DATA_DIR) else []
    if pdfs:
        st.markdown('<div class="slabel">📁 Loaded Files</div>', unsafe_allow_html=True)
        for pdf in pdfs:
            sz = os.path.getsize(os.path.join(DATA_DIR, pdf))
            st.markdown(f"""
            <div class="fpill">
                <span>📄</span>
                <span class="fpill-name">{pdf}</span>
                <span class="fpill-size">{fmt_size(sz)}</span>
            </div>""", unsafe_allow_html=True)

    # Process button
    st.markdown('<div class="slabel">⚡ Knowledge Base</div>', unsafe_allow_html=True)
    if st.button("🔄  Process Documents"):
        if not pdfs:
            st.error("Upload at least one PDF first!")
        else:
            bar = st.progress(0, text="Starting…")
            try:
                bar.progress(15, text="📖 Reading PDFs…")
                docs = load_all_pdfs(DATA_DIR)
                bar.progress(40, text="✂️ Splitting text…")
                chunks = split_documents(docs)
                bar.progress(70, text="🔢 Creating embeddings…")
                create_vector_store(chunks)
                bar.progress(100, text="✅ Done!")
                time.sleep(0.5); bar.empty()
                st.success(f"✅ {len(chunks)} chunks indexed!")
                st.session_state.update({"doc_count": len(pdfs), "chunk_count": len(chunks)})
                st.session_state.pop("qa_chain", None)
            except Exception as e:
                bar.empty(); st.error(str(e))

    # Status
    st.markdown('<div class="slabel">📊 Status</div>', unsafe_allow_html=True)
    if vector_store_exists():
        st.markdown('<div class="s-ready"><span class="dot"></span> Knowledge base ready</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="s-wait"><span class="dot"></span> Awaiting documents</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="clearbtn">', unsafe_allow_html=True)
    if st.button("🗑️  Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


# ── Load chain ────────────────────────────────────────────────────────────────
if "qa_chain" not in st.session_state and vector_store_exists():
    with st.spinner("Loading knowledge base…"):
        vs = load_vector_store()
        st.session_state["qa_chain"] = build_rag_chain(vs)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div class="hero-pill">✦ AI-Powered Document Intelligence</div>
    <div class="hero-title">Ask Anything.<br>Get Answers.</div>
    <div class="hero-sub">Upload PDFs and have intelligent conversations with your documents — powered by RAG and Groq's blazing-fast LLM.</div>
</div>
""", unsafe_allow_html=True)

# Stats
if vector_store_exists():
    pdfs_n   = st.session_state.get("doc_count", len(pdfs))
    chunks_n = st.session_state.get("chunk_count", "—")
    qs_n     = len([m for m in st.session_state.get("messages", []) if m["role"] == "user"])
    st.markdown(f"""
    <div class="stats">
        <div class="scard"><div class="scard-num">{pdfs_n}</div><div class="scard-lbl">Documents</div></div>
        <div class="scard"><div class="scard-num">{chunks_n}</div><div class="scard-lbl">Chunks</div></div>
        <div class="scard"><div class="scard-num">{qs_n}</div><div class="scard-lbl">Questions</div></div>
        <div class="scard"><div class="scard-num">⚡</div><div class="scard-lbl">Groq LLM</div></div>
    </div>""", unsafe_allow_html=True)

st.markdown('<div class="hdiv"></div>', unsafe_allow_html=True)

# Init messages
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Empty state
if not st.session_state["messages"]:
    if not vector_store_exists():
        st.markdown("""
        <div class="empty">
            <div class="empty-ico">📂</div>
            <div class="empty-ttl">No documents loaded yet</div>
            <div class="empty-sub">Upload PDFs in the sidebar,<br>then click <b style="color:#a78bfa">Process Documents</b> to get started.</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="empty">
            <div class="empty-ico">💬</div>
            <div class="empty-ttl">Ready — ask your first question</div>
            <div class="empty-sub">Your documents are indexed and ready.<br>Type your question in the box below.</div>
            <div class="chips">
                <span class="chip">What is this document about?</span>
                <span class="chip">List all students</span>
                <span class="chip">Who has 100% attendance?</span>
                <span class="chip">Summarise key points</span>
            </div>
        </div>""", unsafe_allow_html=True)

# Render messages
for msg in st.session_state["messages"]:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🧠"):
            st.write(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📎 {len(msg['sources'])} source chunk(s) used"):
                    for i, doc in enumerate(msg["sources"], 1):
                        page = doc.metadata.get("page", "?")
                        src  = os.path.basename(doc.metadata.get("source", "Unknown"))
                        st.markdown(f"""
                        <div class="srccard">
                            <div class="srccard-title">📄 {src} · Page {page}</div>
                            {doc.page_content[:400]}…
                        </div>""", unsafe_allow_html=True)

# Chat input
if question := st.chat_input("Ask a question about your documents…"):
    st.session_state["messages"].append({"role": "user", "content": question})

    if "qa_chain" not in st.session_state:
        st.session_state["messages"].append({
            "role": "assistant",
            "content": "⚠️ Please upload PDFs and click **Process Documents** first!",
            "sources": [],
        })
    else:
        with st.spinner("Searching your documents…"):
            try:
                result = ask_question(st.session_state["qa_chain"], question)
                st.session_state["messages"].append({
                    "role":    "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as e:
                st.session_state["messages"].append({
                    "role":    "assistant",
                    "content": f"⚠️ Error: {str(e)}",
                    "sources": [],
                })
    st.rerun()