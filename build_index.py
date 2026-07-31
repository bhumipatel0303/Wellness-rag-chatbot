"""
build_index.py
---------------
Reads all .txt files from knowledge_base/, splits them into overlapping
chunks, generates embeddings locally using sentence-transformers (free,
no API key needed), and saves a FAISS vector index + metadata to disk.

Run this once (and again any time you update the knowledge base):
    python build_index.py
"""

import os
import glob
import pickle

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

KB_DIR = "knowledge_base"
INDEX_PATH = "vector_index.faiss"
META_PATH = "vector_meta.pkl"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, free, runs on CPU

CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 100   # overlap between chunks so context isn't cut off


def load_documents():
    """Read every .txt file in the knowledge base directory."""
    docs = []
    for path in glob.glob(os.path.join(KB_DIR, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            docs.append({"source": os.path.basename(path), "text": f.read()})
    return docs


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Simple sliding-window character chunker."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def main():
    documents = load_documents()
    if not documents:
        raise SystemExit(f"No .txt files found in {KB_DIR}/. Add some knowledge base files first.")

    all_chunks = []
    metadata = []

    for doc in documents:
        for chunk in chunk_text(doc["text"]):
            all_chunks.append(chunk)
            metadata.append({"source": doc["source"], "text": chunk})

    print(f"Loaded {len(documents)} documents -> {len(all_chunks)} chunks")

    print(f"Loading local embedding model '{EMBEDDING_MODEL_NAME}' (first run downloads it)...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("Generating embeddings locally (no API calls, no cost)...")
    embeddings = model.encode(all_chunks, convert_to_numpy=True, show_progress_bar=True)
    embeddings = embeddings.astype("float32")

    # Normalize so inner-product search behaves like cosine similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print(f"Saved index ({index.ntotal} vectors) to {INDEX_PATH}")
    print(f"Saved metadata to {META_PATH}")


if __name__ == "__main__":
    main()
