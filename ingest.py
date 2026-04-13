"""
Ingestion Pipeline
Chunking: 1200-char (~300 token) sliding window, 200-char overlap.
Embedding: TF-IDF + Truncated SVD (LSA), 128-dim, cosine via FAISS IndexFlatIP.
"""

import os, pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import faiss

DOCS_DIR     = "docs"
CHUNK_SIZE   = 1200
OVERLAP      = 200
N_COMPONENTS = 128

def load_documents(docs_dir):
    docs = {}
    for fname in sorted(os.listdir(docs_dir)):
        if fname.endswith(".txt"):
            with open(os.path.join(docs_dir, fname), encoding="utf-8") as f:
                docs[fname] = f.read()
    return docs

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text): break
        start += chunk_size - overlap
    return chunks

def build_index():
    print("Loading documents...")
    docs = load_documents(DOCS_DIR)
    all_chunks = []
    for doc_name, text in docs.items():
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({"doc": doc_name, "chunk_id": i, "text": chunk})
        print(f"  {doc_name}: {len(chunks)} chunks")
    print(f"\nTotal chunks: {len(all_chunks)}")

    texts = [c["text"] for c in all_chunks]
    print("\nFitting TF-IDF + SVD embeddings...")
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=1, sublinear_tf=True)
    X = tfidf.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(N_COMPONENTS, X.shape[1]-1), random_state=42)
    embeddings = normalize(svd.fit_transform(X).astype("float32"), norm="l2")
    print(f"Embedding shape: {embeddings.shape}")

    print("Building FAISS index...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, "faiss.index")
    with open("chunks.pkl", "wb") as f: pickle.dump(all_chunks, f)
    with open("vectorizer.pkl", "wb") as f: pickle.dump((tfidf, svd), f)
    print(f"Done. {index.ntotal} vectors indexed.")
    return index, all_chunks, tfidf, svd

if __name__ == "__main__":
    build_index()
