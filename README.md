# 📚 DocChat — Production RAG Chatbot

> A fully local, production-ready Retrieval-Augmented Generation (RAG) chatbot.  
> Upload a PDF → Ask questions → Get answers grounded **only** in your document.

---

## 🗂 Project Structure

```
rag_chatbot/
├── app.py               # Streamlit UI (entry point)
├── rag_pipeline.py      # Core RAG logic (load, embed, retrieve, generate)
├── prompt_template.py   # Strict LLM prompt (prevents hallucination)
├── utils.py             # Helper functions (file I/O, formatting, validation)
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template → copy to .env
└── README.md            # This file
```

---

## ⚡ Quickstart

### 1. Prerequisites

| Requirement | Version |
|-------------|---------|
| Python      | 3.10+   |
| pip         | latest  |
| VS Code     | any     |
| Windows     | 10/11   |

---

### 2. Clone / Download the Project

```bash
# If using git:
git clone <your-repo-url>
cd rag_chatbot

# Or just place all files in a folder named rag_chatbot
cd rag_chatbot
```

---

### 3. Create a Virtual Environment (Recommended)

```bash
# Windows (Command Prompt or PowerShell)
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

---

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏳ First install downloads ~500 MB (models + FAISS). Subsequent runs are instant.

---

### 5. Set Up Your API Key

1. Visit [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Create a free Google Gemini API key
3. Copy `.env.example` to `.env`:

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

4. Open `.env` and paste your API key:

```
GOOGLE_API_KEY=AIzaSyYourActualKeyHere
```

---

### 6. Run the App

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

### 7. VS Code Instructions

1. Open the `rag_chatbot` folder in VS Code: `File → Open Folder`
2. Open the integrated terminal: `` Ctrl + ` ``
3. Activate the virtual environment:
   ```
   venv\Scripts\activate
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```

**Recommended VS Code extensions:**
- Python (Microsoft)
- Pylance
- Python Debugger

---

## 🧠 How It Works

```
User uploads PDF
       │
       ▼
PyPDFLoader loads pages
       │
       ▼
RecursiveCharacterTextSplitter
  chunk_size=1000, overlap=200
       │
       ▼
HuggingFaceEmbeddings (local)
  model: all-MiniLM-L6-v2
       │
       ▼
FAISS Vector Store (in-memory)
       │
       ▼
User asks a question
       │
       ▼
MMR Retriever → top-5 chunks
       │
       ▼
Strict Prompt + Gemini LLM
       │
       ▼
Grounded answer (or "Not found in document")
```

---

## 📁 File Reference

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI: upload, chat, display sources |
| `rag_pipeline.py` | End-to-end RAG: load → split → embed → retrieve → generate |
| `prompt_template.py` | Two LangChain prompts: RAG answer + question rephrasing |
| `utils.py` | File save/cleanup, text formatting, validation |
| `requirements.txt` | All Python packages with pinned versions |
| `.env.example` | Environment variable template |

---

## 🧪 Testing — 5 Sample Questions

After uploading a PDF (e.g., a research paper or report), try these:

| # | Question Style | What to verify |
|---|---------------|----------------|
| 1 | **Direct fact**: "What is the main topic of this document?" | Answer should match the intro section |
| 2 | **Specific detail**: "What methodology was used?" | Answer references a specific section |
| 3 | **Not present**: "What is the stock price of Apple?" | Response: **"Not found in document"** |
| 4 | **Follow-up**: After Q1, ask "Can you expand on that?" | Uses conversation memory |
| 5 | **Page-specific**: "What does page 3 discuss?" | Source citations show page 3 |

### How to verify answers are grounded:
1. Click **"View source chunk(s)"** below each answer
2. Check the page number — open the PDF to that page
3. Confirm the answer text matches the chunk content
4. For "not found" answers, search the PDF manually to confirm absence

---

## 🚀 Features

| Feature | Status |
|---------|--------|
| PDF Upload (single) | ✅ |
| Multiple PDF Upload | ✅ |
| Local Embeddings (no API cost) | ✅ |
| FAISS Vector Search (MMR) | ✅ |
| Strict grounding prompt | ✅ |
| "Not found in document" fallback | ✅ |
| Source page citations | ✅ |
| Retrieved chunk viewer | ✅ |
| Conversation memory (last 5 turns) | ✅ |
| Progress indicators | ✅ |
| Error handling | ✅ |
| Clean dark UI | ✅ |

---

## 🔧 Configuration (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | _(required)_ | Your Gemini API key |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Gemini model to use |
| `TOP_K` | `5` | Number of chunks retrieved per query |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |

---

## ❓ Troubleshooting

**`ModuleNotFoundError`**
```bash
# Make sure your venv is activated:
venv\Scripts\activate
pip install -r requirements.txt
```

**`GOOGLE_API_KEY not set`**
- Ensure your `.env` file exists (not `.env.example`)
- Or paste the key directly in the sidebar

**First run is slow**
- The embedding model (~90 MB) downloads on first use
- Subsequent runs are fast (model is cached)

**PDF not loading**
- File must be a real PDF (not password-protected)
- Max size: 50 MB
- Scanned image-only PDFs won't work (no extractable text)

---

## 📦 Tech Stack

- **Python 3.10+**
- **LangChain** — RAG orchestration
- **FAISS** — Vector similarity search
- **sentence-transformers** — Local embeddings (all-MiniLM-L6-v2)
- **Google Gemini** — Free LLM (gemini-1.5-flash)
- **Streamlit** — Web UI
- **PyPDF** — PDF loading

---

## 📄 License

MIT — free to use and modify.
