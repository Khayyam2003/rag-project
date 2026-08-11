# RAG Assistant — Project Report

*Fill in the bracketed [ ] placeholders with your own details, screenshots,
and numbers before submitting. Delete this italic line when done.*

---

## 1. Introduction and Problem Statement

Large language models are powerful but have two well-known limitations:
their knowledge is frozen at training time, and they can produce fluent but
incorrect answers ("hallucinations") when asked about information they were
never trained on — such as an organization's private documents. Retrieval-
Augmented Generation (RAG) addresses both problems by retrieving relevant
passages from a trusted document collection at query time and forcing the
model to ground its answer in that retrieved context, with citations back to
the source.

**Problem statement:** [Describe the specific use case you targeted — e.g.
"build an assistant that lets employees ask natural-language questions about
internal HR/company policy documents and get accurate, cited answers instead
of searching through PDFs manually."]

**Goals:**
- Ingest heterogeneous document formats (PDF, DOCX, TXT/MD).
- Convert document content into searchable vector embeddings.
- Retrieve the most relevant passages for a given question.
- Generate an answer using only the retrieved context (no hallucinated
  outside knowledge).
- Cite the exact source document (and page, where available) for every
  answer.
- Expose this through a simple, usable interface.

---

## 2. LLM Choice

**Chosen model:** [`llama-3.3-70b-versatile` via Groq API] *or* [`gpt-4o-mini` via OpenAI API] *or* [`llama3.2` via Ollama, local]

**Reasoning:**
- **Cost / accessibility:** [Groq offers a free API tier with no credit card
  and serves open-weight models (e.g. Llama 3.3 70B) on custom LPU inference
  hardware, so it was chosen to avoid both API cost and local GPU
  requirements — OR — gpt-4o-mini is inexpensive per token and needs no
  local GPU — OR — llama3.2 runs entirely locally with no API key and no
  per-query cost, which matters for a fully offline/private demo.]
- **Instruction-following quality:** the model needs to reliably follow a
  strict "only answer from context, cite sources, refuse if unsupported"
  system instruction. [State what you observed in testing.]
- **Latency:** [state typical response time you measured, e.g. "~0.4s per
  query via Groq's inference hardware" vs "~1.5s via the OpenAI API" vs
  "~2s on CPU with Ollama"] — this is a concrete, measurable trade-off worth
  including if you compared providers.
- **Alternatives considered and rejected:** [e.g. "GPT-4o full — rejected,
  higher cost/latency with no measurable accuracy benefit for this document
  set"; "Mistral-7B locally via Ollama — rejected, weaker instruction-
  following on the citation format in early tests."]

The LLM provider is abstracted behind `llm_provider.py`, so swapping models
requires only a config change — this was a deliberate design choice to make
the comparison/justification process itself easy to demonstrate live.

---

## 3. Embedding Model Choice

**Chosen model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)

**Reasoning:**
- **Zero cost, fully local:** no API key or network call needed at ingest
  or query time, which keeps the pipeline reproducible and avoids rate
  limits — important for repeated re-ingestion during development.
- **Speed:** MiniLM is a distilled model (~80MB) that encodes chunks in
  real time on CPU, which matters because [your machine / grading
  environment] has no GPU.
- **Proven baseline:** it is one of the most widely benchmarked sentence
  embedding models (MTEB leaderboard) for semantic similarity/retrieval
  tasks at its size class, making it a defensible, well-understood default.
- **Trade-off acknowledged:** larger models (e.g. `bge-large-en-v1.5`, or
  OpenAI's `text-embedding-3-large`) generally retrieve more accurately,
  especially on nuanced or long-context queries, at the cost of
  speed/API dependency. Given the document collection size in this project
  ([N] documents, [M] chunks), MiniLM's retrieval quality was sufficient —
  [give an example query where retrieval worked well to support this].

---

## 4. Vector Database Choice

**Chosen store:** ChromaDB (persistent local client)

**Reasoning:**
- **Simplicity for this scale:** Chroma requires no separate server process
  or cloud account — `PersistentClient` writes directly to disk, which fits
  a project with [N] documents / [M] chunks and a hard deadline.
- **Native cosine-similarity search** with metadata filtering, which lets
  each chunk carry its `source` filename and `page` number for citation
  without a separate lookup table.
- **Alternatives considered:** [FAISS — rejected because it has no built-in
  persistence/metadata store, requiring extra bookkeeping code; Pinecone/
  Weaviate Cloud — rejected because they require external accounts/network
  dependency and aren't necessary at this data scale.]
- **Scaling note (for defense):** at production scale (millions of chunks,
  multi-user concurrent access), a managed store like Pinecone, Qdrant, or
  pgvector on Postgres would be preferable for durability, horizontal
  scaling, and access control — Chroma was the right choice for this
  project's scope, not necessarily for a large enterprise deployment.

---

## 5. Chunking Strategy

**Chosen parameters:** chunk size = 800 characters, overlap = 120 characters,
using a recursive splitter that prefers to break on paragraph → sentence →
word boundaries before falling back to a hard character cut (see
`chunker.py`).

**Reasoning:**
- **Why not chunk per-document?** Whole documents exceed both the
  embedding model's effective context and dilute the vector representation
  — a single embedding for a long document mixes too many topics to be
  useful for pinpoint retrieval.
- **Why not chunk per-sentence?** Individual sentences often lack enough
  context for the LLM to answer non-trivial questions and would explode the
  number of vectors to index.
- **Why 800 characters (~150-200 words)?** This is small enough to keep each
  chunk topically focused (improving retrieval precision) while large enough
  to contain a complete idea/paragraph for the LLM to reason over — a
  standard middle-ground range recommended in RAG literature and frameworks.
- **Why overlap?** A 120-character overlap (15%) prevents information at a
  chunk boundary (e.g., a sentence split across two chunks) from being lost
  to retrieval, at a modest storage cost.
- **Empirical check performed:** [Optional but strengthens the report — try
  chunk_size=400 and chunk_size=1500 on the same document set and note in
  1-2 sentences how retrieved-chunk relevance changed for a few sample
  questions.]

---

## 6. Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion Pipeline (offline, run on document changes)"]
        A[Raw Documents<br/>PDF / DOCX / TXT / MD] --> B[Document Loader<br/>document_loader.py]
        B --> C[Chunker<br/>chunker.py<br/>800 chars, 120 overlap]
        C --> D[Embedding Model<br/>all-MiniLM-L6-v2]
        D --> E[(ChromaDB<br/>persistent vector store)]
    end

    subgraph QueryTime["Query Pipeline (online, per user question)"]
        F[User Question] --> G[Embedding Model<br/>all-MiniLM-L6-v2]
        G --> H[Vector Similarity Search<br/>top-k retrieval]
        E --> H
        H --> I[Grounded Prompt Builder<br/>context + citation instructions]
        I --> J[LLM<br/>OpenAI gpt-4o-mini / Ollama llama3.2]
        J --> K[Answer + Source Citations]
        K --> L[Streamlit UI / CLI]
    end
```

**Data flow in words:**
1. Documents are loaded and split into overlapping text chunks, each tagged
   with its source filename (and page number for PDFs).
2. Each chunk is embedded and stored in ChromaDB alongside its metadata.
3. At query time, the user's question is embedded with the *same* model and
   compared against stored chunk vectors via cosine similarity; the top-k
   most similar chunks are retrieved.
4. Retrieved chunks are inserted into a prompt template that instructs the
   LLM to answer **only** from the given context and to cite `[Source:
   filename, page n]` after each claim.
5. The LLM's grounded answer is returned to the UI along with the raw
   retrieved chunks (shown in an expandable panel) so answers are always
   independently verifiable against the source text.

---

## 7. Findings and Results

*Fill this section in with your own testing results.*

**Test document set:** [describe: N documents, total M chunks, domains covered]

**Sample Q&A results (include 4–6 examples):**

| # | Question | Answer summary | Correct? | Source cited |
|---|---|---|---|---|
| 1 | [question] | [summary of answer] | ✅/❌ | [file, page] |
| 2 | [question] | [summary] | ✅/❌ | [file, page] |
| 3 | (out-of-scope question, should be refused) | "I don't have enough information..." | ✅ | — |

**Retrieval quality observations:** [e.g. "For 8/10 test questions the
correct chunk appeared in the top-2 results; for 2/10 ambiguous phrasing
questions the correct chunk appeared at rank 3-4, suggesting a larger top_k
or a stronger embedding model would help for edge cases."]

**Latency:** average end-to-end response time was [X] seconds (embedding +
retrieval: [Y]s, generation: [Z]s).

**Limitations observed:**
- [e.g. "Struggles with questions requiring synthesis across >top_k chunks
  scattered through the document."]
- [e.g. "No re-ranking step, so occasionally a lexically-similar but
  semantically-off chunk is retrieved."]
- [e.g. "No conversation memory — each question is answered independently."]

---

## 8. Conclusion

[2-4 sentences: summarize what was built, whether it met the stated goals
(grounded, cited, multi-format ingestion), and 1-2 concrete next steps you
would take with more time — e.g. adding a re-ranker (e.g. cross-encoder),
hybrid keyword+vector search (BM25 + embeddings), conversation memory for
follow-up questions, or evaluation with a formal RAG metric like RAGAS.]

---

## Appendix: Defending Your Architecture (anticipated questions)

- **"Why not use LangChain/LlamaIndex?"** — The pipeline was built with
  direct library calls (chromadb, sentence-transformers) to keep every
  step transparent and avoid framework version/dependency churn on a tight
  deadline; the trade-off is writing a bit more glue code myself.
- **"How do you prevent hallucination?"** — The prompt explicitly instructs
  the model to answer only from the provided context and to say so when
  the answer isn't present; this was tested with out-of-scope questions
  (see Findings section).
- **"What happens if two documents contradict each other?"** — Both would
  be retrieved (if both are relevant) and passed to the LLM; the current
  system doesn't resolve contradictions automatically — this is a
  documented limitation.
- **"How would this scale to 100,000 documents?"** — Chroma's local HNSW
  index would need to move to a managed/sharded vector DB (Pinecone,
  Qdrant, pgvector), and a re-ranking step would likely be needed to keep
  precision high with more candidate chunks.
- **"Why cosine similarity?"** — It's the standard metric for sentence-
  embedding models normalized to unit length (which MiniLM is here via
  `normalize_embeddings=True`), making distance comparisons scale-invariant.
