"""
Run this once (and again whenever documents change) to ingest everything in
DATA_DIR into the vector store:

    python ingest.py                 # ingest data/ using config.py defaults
    python ingest.py --reset         # wipe the collection first
    python ingest.py --data_dir docs # ingest a different folder
"""
import argparse
import time

import config
from document_loader import load_documents
from chunker import chunk_records
from vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=config.DATA_DIR)
    parser.add_argument("--reset", action="store_true", help="Clear the collection before ingesting")
    args = parser.parse_args()

    print(f"[1/4] Loading documents from '{args.data_dir}' ...")
    records = load_documents(args.data_dir)
    print(f"      -> loaded {len(records)} page/section records")

    print(f"[2/4] Chunking (chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}) ...")
    chunks = chunk_records(records, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"      -> produced {len(chunks)} chunks")

    print(f"[3/4] Loading embedding model '{config.EMBEDDING_MODEL}' and vector store ...")
    store = VectorStore()
    if args.reset:
        store.reset()

    print(f"[4/4] Embedding + upserting {len(chunks)} chunks into Chroma ...")
    t0 = time.time()
    store.add_chunks(chunks)
    print(f"      -> done in {time.time() - t0:.1f}s. Collection now has {store.count()} chunks.")


if __name__ == "__main__":
    main()
