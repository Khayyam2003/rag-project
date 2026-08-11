"""
Thin wrapper around ChromaDB (persistent, local) using sentence-transformers
for embeddings. Kept separate from chromadb's built-in embedding_functions
so the embedding model is explicit and easy to swap/justify in the report.
"""
from typing import List, Dict
import chromadb
from sentence_transformers import SentenceTransformer

import config


class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def embed(self, texts: List[str]):
        return self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()

    def reset(self):
        self.client.delete_collection(config.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Dict], batch_size: int = 64):
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            ids = [c["id"] for c in batch]
            texts = [c["text"] for c in batch]
            metadatas = [{"source": c["source"], "page": c["page"] or -1} for c in batch]
            embeddings = self.embed(texts)
            self.collection.upsert(
                ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings
            )

    def query(self, question: str, top_k: int):
        q_embedding = self.embed([question])[0]
        results = self.collection.query(
            query_embeddings=[q_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source"),
                    "page": None if meta.get("page", -1) == -1 else meta.get("page"),
                    "score": 1 - dist,  # cosine similarity from cosine distance
                }
            )
        return hits

    def count(self):
        return self.collection.count()
