# RAG Assistant — Setup & Run Guide

A production-style Retrieval-Augmented Generation system: ingest documents →
embed → store in a vector DB → retrieve → generate a grounded, cited answer.
UI provided via Streamlit (plus a CLI for quick testing).

---

## 0. A note on Python 3.14

You're on Python 3.14.3. As of mid-2026, PyTorch ships official **CPU** wheels
for Python 3.14 (GPU/CUDA wheels for 3.14 are still catching up), and
`sentence-transformers` / `chromadb` install cleanly on top of that. So this
project will work on 3.14 **for CPU-based embeddings**, which is all we need.

If you hit an installation error you can't resolve quickly (some transitive
dependency without a 3.14 wheel yet), the safest fallback with two days left
is to create a virtual environment with **Python 3.12** instead — everything
here is identical either way:

```bash
# fallback only if 3.14 gives you dependency trouble
pyenv install 3.12.6
pyenv virtualenv 3.12.6 rag-env
pyenv activate rag-env
```

---

## 1. Setup (10 minutes)

```bash
cd rag_project

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Choose your LLM provider

You need **one** of the three:

**Option A — Groq API (recommended for your deadline: free, fast, no local install)**
```bash
# get a free key at https://console.groq.com/keys (no credit card needed)
cp .env.example .env
# edit .env: set GROQ_API_KEY=gsk_...  and RAG_LLM_PROVIDER=groq
```
Groq runs open models (Llama 3.3 70B, etc.) on custom inference hardware, so
responses typically come back in well under a second — noticeably faster
than OpenAI or a local model, which is a nice thing to mention in your
report/demo.

**Option B — OpenAI API (small cost, ~$0.01–0.05 for a whole demo)**
```bash
cp .env.example .env
# edit .env: set OPENAI_API_KEY=sk-...  and RAG_LLM_PROVIDER=openai
```

**Option C — Free, fully local via Ollama (no API key, no internet needed at run time)**
```bash
# install Ollama from https://ollama.com, then:
ollama pull llama3.2
```
```bash
cp .env.example .env
# edit .env: set RAG_LLM_PROVIDER=ollama
```

Any of these is defensible in your report (see REPORT_TEMPLATE.md) — pick
one and justify it, don't try to demo all three live unless asked.

---

## 2. Ingest your documents

Drop your PDFs / DOCX / TXT / MD files into `data/` (a sample policy `.txt`
is already there so you can test end-to-end immediately), then run:

```bash
python ingest.py --reset
```

You should see chunk counts and a confirmation the collection was populated.

---

## 3. Ask questions

**CLI (fastest way to test):**
```bash
python cli.py
```

**Streamlit UI (for your demo):**
```bash
streamlit run app.py
```
This opens a browser chat UI where you can also upload new files live and
watch them get ingested, and where every answer shows an expandable
"Sources used" panel with the exact chunks and similarity scores.

Try asking the sample document questions like:
- "How many days per week can employees work remotely?"
- "What security requirements apply to remote employees?"
- "What happens if I violate the remote work policy?"

Then try a question **not** covered by the document (e.g. "What is the
company's maternity leave policy?") and confirm the assistant says it
doesn't have enough information, instead of making something up — this is
the grounding behavior you'll want to demonstrate live.

---

## 4. Project structure

```
rag_project/
├── config.py            # all tunable settings in one place
├── document_loader.py   # PDF / DOCX / TXT / MD ingestion
├── chunker.py            # recursive character splitter with overlap
├── vector_store.py       # Chroma + sentence-transformers wrapper
├── llm_provider.py       # OpenAI / Ollama abstraction
├── rag_pipeline.py       # retrieve -> grounded prompt -> generate -> cite
├── ingest.py              # CLI entrypoint: build the index
├── cli.py                 # terminal chat
├── app.py                  # Streamlit chat UI
├── data/                   # put your source documents here
├── chroma_db/               # persistent vector DB (created automatically)
├── requirements.txt
├── .env.example
├── README.md
└── REPORT_TEMPLATE.md      # fill this in for your submission
```

---

## 5. 24-hour execution plan (deadline is tomorrow)

**Tonight (2–3 hrs):**
1. `pip install -r requirements.txt`, get either OpenAI or Ollama working.
2. Replace `data/sample_company_policy.txt` with your real 3–6 target
   documents (mix of PDF/DOCX/TXT to show breadth).
3. Run `python ingest.py --reset`, then `python cli.py` and sanity-check
   5–10 questions, including at least one that should be refused
   ("not in the documents").

**Tomorrow morning (2–3 hrs):**
4. Polish `app.py` if you want (optional — it already works out of the box).
5. Fill in `REPORT_TEMPLATE.md` with your actual numbers (chunk counts,
   retrieval examples, screenshots) — see section 6 below.
6. Rehearse defending: why MiniLM embeddings, why Chroma, why this chunk
   size, why this LLM (see "Defending your choices" in the report template).

**Before submission:**
7. Export `REPORT_TEMPLATE.md` to PDF/Word if required by your instructor.
8. Zip the project (excluding `venv/` and `chroma_db/` if huge) or push to
   a GitHub repo.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `torch` fails to install on 3.14 | `pip install torch --index-url https://download.pytorch.org/whl/cpu` explicitly, or fall back to Python 3.12 (see section 0) |
| `chromadb` build error | Upgrade pip/setuptools first: `pip install --upgrade pip setuptools wheel` |
| OpenAI `AuthenticationError` | Check `.env` has `OPENAI_API_KEY` set and `RAG_LLM_PROVIDER=openai` |
| Ollama connection refused | Make sure the Ollama app/daemon is running (`ollama serve`) before `python cli.py` |
| Empty answers / "not enough information" for everything | Run `python ingest.py --reset` again — your `data/` folder may be empty or files failed to parse (check console warnings) |
