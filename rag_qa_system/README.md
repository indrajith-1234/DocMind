# 📚 Intelligent Document Q&A System
### Powered by LangChain · ChromaDB · OpenAI GPT

A beginner-friendly RAG (Retrieval-Augmented Generation) system that lets you
upload PDF documents and ask natural-language questions about their content.

---

## 🚀 Quick Start

### 1. Clone / Download the project
```bash
cd rag_qa_system
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Mac / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your OpenAI API key
Edit the `.env` file and replace the placeholder with your real key:
```
OPENAI_API_KEY=sk-your-actual-key-here
```
Get a key at: https://platform.openai.com/api-keys

### 5. Add your PDFs
Copy one or more PDF files into the `data/` folder:
```
data/
  college_regulations.pdf
  student_handbook.pdf
```

### 6. Run the app
```bash
streamlit run app.py
```

### 7. Use the app
1. Open http://localhost:8501 in your browser
2. Click **"Process Documents"** in the sidebar (do this once per new PDF)
3. Type your question in the chat box and press Enter

---

## 📁 Project Structure

```
rag_qa_system/
│
├── data/                    ← Place your PDF files here
│
├── src/
│   ├── __init__.py          ← Makes src a Python package
│   ├── pdf_loader.py        ← Reads and extracts PDF text
│   ├── text_splitter.py     ← Splits text into overlapping chunks
│   ├── embeddings.py        ← Creates & stores vector embeddings
│   └── rag_pipeline.py      ← Retrieval + answer generation logic
│
├── embeddings/
│   └── chroma/              ← ChromaDB saves vectors here (auto-created)
│
├── app.py                   ← Streamlit web interface (run this!)
├── config.py                ← All settings in one place
├── requirements.txt         ← Python package list
├── .env                     ← Your API key (never commit this!)
└── README.md                ← This file
```

---

## ⚙️ Configuration

Edit `config.py` to tune the system:

| Setting | Default | Effect |
|---|---|---|
| `LLM_MODEL` | `gpt-3.5-turbo` | Switch to `gpt-4` for better answers |
| `CHUNK_SIZE` | `500` | Characters per chunk (try 500–1000) |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K_RESULTS` | `4` | Chunks retrieved per question |

---

## 🛠 Common Errors

| Error | Fix |
|---|---|
| `AuthenticationError` | Check your API key in `.env` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `No PDFs found` | Add PDF files to the `data/` folder |
| `No vector store found` | Click "Process Documents" in the sidebar |

---

## 💡 Example Questions
- *"What is the minimum attendance requirement?"*
- *"How many credits are needed to graduate?"*
- *"What is the procedure for appealing a grade?"*
- *"What documents are required for hostel admission?"*

---

## 🔧 Optional Improvements
- Use **Ollama** (local free model) instead of OpenAI
- Add PDF upload directly through the browser UI
- Switch to **FAISS** as the vector database
- Add **chat history** persistence between sessions

---

## 📄 License
MIT — free to use, modify, and distribute.
