# 📄 RAG Document Q&A System
### Built with LangGraph · GPT-4o · ChromaDB · LangSmith · FastAPI · Streamlit

> An intelligent document Q&A system that lets you upload any PDF, DOCX, or TXT
> file and ask natural language questions — with grounded, hallucination-checked answers.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                       │
│  Upload → Split (RecursiveTextSplitter) → Embed (OpenAI)   │
│        → Store (ChromaDB vector store)                      │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  LANGGRAPH QUERY PIPELINE                   │
│                                                             │
│  User Question                                              │
│       │                                                     │
│       ▼                                                     │
│  [retrieve]  ──────────────────────────────────────────     │
│       │         Similarity search → top-k chunks            │
│       ▼                                                     │
│  [grade_documents]                                          │
│       │         LLM relevance filter per chunk              │
│       ├─── relevant ──────────────────────────────────┐     │
│       └─── not relevant ──► [rewrite_query] ──► loop ─┘     │
│                                                     │       │
│       ▼ ◄───────────────────────────────────────────┘       │
│  [generate]                                                 │
│       │         GPT-4o + context → answer                   │
│       ▼                                                     │
│  [check_hallucination]                                      │
│       ├─── grounded ──► Answer to user ✅                    │
│       └─── hallucinated ──► [generate] (retry)              │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Tech Stack

| Layer | Technology |
|---|---|
| **Agent Workflow** | LangGraph 0.2 (stateful graph) |
| **LLM** | GPT-4o (generate) + GPT-4o-mini (grading) |
| **Embeddings** | OpenAI text-embedding-3-small |
| **Vector Store** | ChromaDB (persistent local) |
| **Observability** | LangSmith (tracing all nodes) |
| **Backend API** | FastAPI + Uvicorn |
| **UI** | Streamlit |
| **Doc Loading** | LangChain community loaders (PDF, DOCX, TXT) |

---

## 🚀 Setup & Run

> ⚠️ **Use a virtual environment.** This project's dependencies (`openai`, `chromadb`)
> conflict with `crewai`'s pinned versions. A venv isolates them cleanly.

### 1. Clone and create virtual environment
```bash
git clone https://github.com/yourusername/rag-document-qa.git
cd rag-document-qa

python -m venv .venv
source .venv/bin/activate        # Mac / Linux
.venv\Scripts\activate           # Windows PowerShell
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment
```bash
cp .env.example .env
# Open .env — add your OPENAI_API_KEY and LANGCHAIN_API_KEY
```

### 4. Run the backend
```bash
python -m app.api
# API → http://localhost:8000
# Swagger docs → http://localhost:8000/docs
```

### 5. Run the Streamlit UI (new terminal — activate venv first)
```bash
source .venv/bin/activate        # Mac/Linux
.venv\Scripts\activate           # Windows
streamlit run streamlit_app.py
# UI → http://localhost:8501
```

### 6. (Optional) Quick CLI test
```python
from app.ingestion import ingest_documents
from app.rag_graph import run_query

ingest_documents(["./data/my_document.pdf"])
result = run_query("What are the key findings?")
print(result["answer"])
```

### Deactivate when done
```bash
deactivate
```

---

## 📁 Project Structure

```
rag-document-qa/
├── app/
│   ├── ingestion.py      # Document loading, splitting, embedding, ChromaDB storage
│   ├── rag_graph.py      # LangGraph pipeline (all nodes + conditional edges)
│   └── api.py            # FastAPI REST API (/upload, /query, /health)
├── streamlit_app.py      # Chat UI
├── data/                 # Drop your documents here for local testing
├── vectorstore/          # ChromaDB persisted here (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🧠 LangGraph Node Details

| Node | Model | Purpose |
|---|---|---|
| `retrieve` | ChromaDB | Semantic similarity search, returns top-k chunks |
| `grade_documents` | GPT-4o-mini | Binary relevance scoring per chunk (yes/no) |
| `rewrite_query` | GPT-4o-mini | Rephrases question for better retrieval (max 2 retries) |
| `generate` | GPT-4o | Grounded answer with source citations |
| `check_hallucination` | GPT-4o-mini | Verifies answer is supported by retrieved docs |

---

## 🔍 LangSmith Tracing

Every graph execution is automatically traced in LangSmith:
- Full node-by-node execution timeline
- Input/output at each LLM call
- Token usage and latency per node
- Query rewrite history

Set `LANGCHAIN_TRACING_V2=true` in your `.env` to enable.

---

## 🚀 Deploy to Hugging Face Spaces

```bash
# 1. Create a new Space (Streamlit SDK) on huggingface.co
# 2. Push your code
git remote add space https://huggingface.co/spaces/yourusername/rag-document-qa
git push space main

# 3. Add secrets in Space settings:
#    OPENAI_API_KEY, LANGCHAIN_API_KEY, LANGCHAIN_TRACING_V2=true
```

---

## 💡 Key Design Decisions

**Why LangGraph over a simple chain?**
LangGraph enables conditional routing — the pipeline can detect poor retrieval quality and automatically rewrite the query and retry, which a linear chain cannot do.

**Why two LLMs?**
GPT-4o for final generation (quality matters) and GPT-4o-mini for grading/rewriting (speed and cost — these run multiple times per query).

**Why the hallucination check?**
Financial domain experience taught me that incorrect but confident answers are worse than no answer. The hallucination check ensures every response is grounded.

---

## 👤 Author

**Naresh Bhukya** — Senior Full Stack AI Developer  
[LinkedIn](https://linkedin.com/in/naresh-bhukya-91476a126) · [AI Chatbot Portfolio](https://lnkd.in/e4W8B47m)
# rag
# rag
