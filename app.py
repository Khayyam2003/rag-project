"""
Streamlit UI for the RAG assistant.

    streamlit run app.py

Lets the user upload documents (which triggers ingestion) and chat with the
assistant, seeing exactly which source chunks were used for each answer.
"""
import os
import tempfile

import streamlit as st

import config
from document_loader import load_documents
from chunker import chunk_records
from vector_store import VectorStore
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="RAG Assistant", page_icon="📚", layout="wide")


@st.cache_resource
def get_pipeline():
    return RAGPipeline()


def ingest_uploaded_files(files):
    with tempfile.TemporaryDirectory() as tmpdir:
        for f in files:
            with open(os.path.join(tmpdir, f.name), "wb") as out:
                out.write(f.getbuffer())
        records = load_documents(tmpdir)
        chunks = chunk_records(records, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        pipeline.store.add_chunks(chunks)
        return len(records), len(chunks)


st.title("📚 RAG Assistant")
st.caption(
    f"LLM: `{config.LLM_PROVIDER}` · Embeddings: `{config.EMBEDDING_MODEL}` · "
    f"Vector DB: Chroma · Chunk size: {config.CHUNK_SIZE} chars"
)

pipeline = get_pipeline()

with st.sidebar:
    st.header("Document Library")
    st.write(f"Chunks currently indexed: **{pipeline.store.count()}**")

    uploaded = st.file_uploader(
        "Upload PDF / DOCX / TXT / MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Ingest uploaded files"):
        with st.spinner("Loading, chunking, and embedding..."):
            n_docs, n_chunks = ingest_uploaded_files(uploaded)
        st.success(f"Ingested {n_docs} document section(s) into {n_chunks} chunks.")
        st.rerun()

    if st.button("Reset entire index", type="secondary"):
        pipeline.store.reset()
        st.success("Index cleared.")
        st.rerun()

    st.divider()
    top_k = st.slider("Chunks retrieved per question (top_k)", 1, 10, config.TOP_K)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources used"):
                for s in msg["sources"]:
                    loc = s["source"] + (f", page {s['page']}" if s["page"] else "")
                    st.markdown(f"**{loc}** — similarity `{s['score']:.3f}`")
                    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if pipeline.store.count() == 0:
            answer_text = "No documents are indexed yet — upload some files in the sidebar first."
            sources = []
            st.markdown(answer_text)
        else:
            with st.spinner("Retrieving and generating..."):
                result = pipeline.ask(question, top_k=top_k)
            answer_text, sources = result.answer, result.sources
            st.markdown(answer_text)
            if sources:
                with st.expander("Sources used"):
                    for s in sources:
                        loc = s["source"] + (f", page {s['page']}" if s["page"] else "")
                        st.markdown(f"**{loc}** — similarity `{s['score']:.3f}`")
                        st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer_text, "sources": sources}
    )
