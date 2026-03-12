# src/rag_pipeline.py
# ─────────────────────────────────────────────────────────────────────────────
# Builds and runs the RAG (Retrieval-Augmented Generation) pipeline.
#
# HOW IT WORKS:
#   1. User asks a question
#   2. The retriever embeds the question and finds the TOP_K most similar chunks
#   3. Those chunks + the question are inserted into a prompt
#   4. GPT reads the prompt and generates a grounded, accurate answer
#   5. Source documents are returned so the user can verify the answer
# ─────────────────────────────────────────────────────────────────────────────

from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from config import OPENAI_API_KEY, LLM_MODEL, TOP_K_RESULTS


# ── Prompt Template ───────────────────────────────────────────────────────────
# This template instructs GPT to:
#   - Answer ONLY from the provided context (no hallucination)
#   - Admit when it doesn't know rather than making things up
#   - Be concise and cite only what's in the documents
#
# {context}  → filled with the retrieved document chunks
# {question} → filled with the user's question
PROMPT_TEMPLATE = """
You are a helpful and accurate assistant for answering questions about documents.

Use ONLY the information in the context below to answer the question.
If the answer cannot be found in the context, respond with:
"I could not find that information in the provided documents."

Do NOT use outside knowledge. Do NOT make up information.
If relevant, mention the page number from the source.

Context:
{context}

Question: {question}

Answer:"""


def build_rag_chain(vector_store: Chroma) -> RetrievalQA:
    """
    Build and return the complete RAG chain.

    The chain connects:
      Retriever (ChromaDB semantic search)
        → Prompt (injects question + retrieved chunks)
          → LLM (GPT generates the final answer)

    Args:
        vector_store: Loaded Chroma vector store.

    Returns:
        A RetrievalQA chain object ready to answer questions.
    """
    # ── Step 1: Language Model ─────────────────────────────────────────────
    # temperature=0 makes responses deterministic and factual (no creativity)
    # Increase to 0.3–0.7 if you want more varied, conversational answers
    llm = ChatOpenAI(
        openai_api_key=OPENAI_API_KEY,
        model_name=LLM_MODEL,
        temperature=0,
    )

    # ── Step 2: Retriever ──────────────────────────────────────────────────
    # Converts the question to a vector and finds the TOP_K closest chunks
    # search_type="similarity" uses cosine similarity between vectors
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS},
    )

    # ── Step 3: Prompt ─────────────────────────────────────────────────────
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )

    # ── Step 4: Assemble the Chain ─────────────────────────────────────────
    # chain_type="stuff" means all retrieved chunks are "stuffed" into the
    # prompt at once. Works well for TOP_K ≤ 6 chunks.
    # For many chunks, consider chain_type="map_reduce" instead.
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,   # Include source chunks in the response
        chain_type_kwargs={"prompt": prompt},
    )

    return qa_chain


def ask_question(qa_chain: RetrievalQA, question: str) -> dict:
    """
    Submit a question to the RAG chain and return the answer + sources.

    Args:
        qa_chain: The built RetrievalQA chain.
        question: The natural-language question from the user.

    Returns:
        A dict with:
          "answer"  : str  — The AI-generated answer
          "sources" : list — List of source Document chunks used
    """
    result = qa_chain({"query": question})

    return {
        "answer":  result["result"],
        "sources": result["source_documents"],
    }
