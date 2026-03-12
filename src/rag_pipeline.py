# src/rag_pipeline.py
import time
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from config import GROQ_API_KEY, TOP_K_RESULTS


PROMPT_TEMPLATE = """You are an attendance data analyst. You are reading raw text extracted from a student attendance PDF table.

The PDF table has these EXACT columns in this order:
1. Row Number
2. Student Code (format: U23XXXXX)
3. Registration Number (format: RET23CSXXX)
4. Class (2026S6CS-B)
5. Student Name
6. CS600A attendance %
7. CO600B attendance %
8. CS600C attendance %
9. CO600D attendance %
10. CS603E-B1 attendance % (or - if not enrolled)
11. CS603E-B2 attendance % (or - if not enrolled)
12. MA601E attendance % (or - if not enrolled)
13. ES900G attendance %
14. CS622S attendance %
15. CS622T attendance %
16. PL601V attendance %

IMPORTANT RULES:
- A dash (-) means the student is NOT enrolled in that subject
- Parse the raw text carefully — data may appear as a long string
- Student names may span across the text — look carefully
- Always present attendance in a clean formatted table or list
- Be precise — do not mix up columns

Context (raw attendance data from PDF):
{context}

Question: {question}

Give a clear, accurate, well-formatted answer:"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(vector_store):
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=GROQ_API_KEY,
        temperature=0,
    )
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS},
    )
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return {"chain": chain, "retriever": retriever}


def ask_question(qa_chain, question: str) -> dict:
    time.sleep(1)
    chain     = qa_chain["chain"]
    retriever = qa_chain["retriever"]
    answer    = chain.invoke(question)
    sources   = retriever.invoke(question)
    return {"answer": answer, "sources": sources}