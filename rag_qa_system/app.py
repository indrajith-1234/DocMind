# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Main entry point — Streamlit web interface for the RAG Q&A System.
#
# HOW TO RUN:
#   streamlit run app.py
#
# FIRST-TIME SETUP:
#   1. Put your PDF(s) in the data/ folder
#   2. Click "Process Documents" in the sidebar
#   3. Wait for the success message
#   4. Start asking questions!
# ─────────────────────────────────────────────────────────────────────────────

import os
import streamlit as st

from src.pdf_loader import load_all_pdfs
from src.text_splitter import split_documents
from src.embeddings import create_vector_store, load_vector_store, vector_store_exists
from src.rag_pipeline import build_rag_chain, ask_question
from config import DATA_DIR

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Document Q&A System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { color: #1F5C99; font-size: 2rem; font-weight: bold; }
    .subtitle   { color: #555; font-size: 1rem; margin-bottom: 1rem; }
    .source-box { background: #f0f4f8; border-left: 4px solid #2E86C1;
                  padding: 0.75rem; border-radius: 4px; margin: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">📚 Intelligent Document Q&A System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by LangChain · ChromaDB · OpenAI GPT</div>', unsafe_allow_html=True)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Document Management")
    st.markdown("---")

    # ── Show available PDFs ────────────────────────────────────────────────
    st.subheader("📁 PDFs in data/ folder")
    if os.path.exists(DATA_DIR):
        pdfs = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
        if pdfs:
            for pdf in pdfs:
                st.write(f"✅ {pdf}")
        else:
            st.warning("No PDFs found.\nAdd PDFs to the `data/` folder.")
    else:
        st.error(f"Folder `{DATA_DIR}` not found.")

    st.markdown("---")

    # ── Process Documents Button ───────────────────────────────────────────
    st.subheader("🔄 Build Knowledge Base")
    st.caption("Run this once after adding new PDFs.")

    if st.button("Process Documents", type="primary", use_container_width=True):
        if not pdfs:
            st.error("No PDFs to process.")
        else:
            with st.spinner("Loading PDFs..."):
                documents = load_all_pdfs(DATA_DIR)

            with st.spinner("Splitting into chunks..."):
                chunks = split_documents(documents)

            with st.spinner("Generating embeddings (calls OpenAI API)..."):
                create_vector_store(chunks)

            st.success(f"✅ Done! {len(chunks)} chunks indexed.")

            # Reset the cached chain so it reloads with new data
            for key in ("qa_chain", "vs_loaded"):
                if key in st.session_state:
                    del st.session_state[key]

    st.markdown("---")

    # ── Status ─────────────────────────────────────────────────────────────
    st.subheader("📊 System Status")
    if vector_store_exists():
        st.success("Vector store: Ready ✅")
    else:
        st.warning("Vector store: Not built yet")

    # ── Clear Chat ─────────────────────────────────────────────────────────
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# ── Load QA Chain ─────────────────────────────────────────────────────────────
# st.session_state persists values across Streamlit reruns within a session.
# We only build the chain once per session to avoid repeated API calls.
if "qa_chain" not in st.session_state:
    if vector_store_exists():
        with st.spinner("Loading knowledge base..."):
            vector_store = load_vector_store()
            st.session_state["qa_chain"] = build_rag_chain(vector_store)
    else:
        st.info("👈 **Getting Started:** Add your PDF(s) to the `data/` folder, then click **Process Documents** in the sidebar.")

# ── Chat Interface ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Display existing chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle new question input
if question := st.chat_input("Ask a question about your documents..."):

    # Show user's message
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state["messages"].append({"role": "user", "content": question})

    if "qa_chain" not in st.session_state:
        with st.chat_message("assistant"):
            st.error("Please process your documents first using the sidebar.")
    else:
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents and generating answer..."):
                result = ask_question(st.session_state["qa_chain"], question)

            # ── Display the Answer ─────────────────────────────────────────
            st.markdown(result["answer"])

            # ── Display Source Documents ───────────────────────────────────
            if result["sources"]:
                with st.expander(f"📖 View {len(result['sources'])} Source Chunk(s) Used"):
                    for i, doc in enumerate(result["sources"], 1):
                        page   = doc.metadata.get("page", "?")
                        source = os.path.basename(doc.metadata.get("source", "Unknown"))
                        st.markdown(f"**Source {i}** — `{source}` · Page {page}")
                        st.markdown(
                            f'<div class="source-box">{doc.page_content[:400]}...</div>',
                            unsafe_allow_html=True,
                        )

        # Save assistant answer to history
        st.session_state["messages"].append(
            {"role": "assistant", "content": result["answer"]}
        )
