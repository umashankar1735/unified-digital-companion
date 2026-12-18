# scripts/_utils.py
import os
# Must be set before ANY library loads (especially faiss, torch, grpc)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['GRPC_POLL_STRATEGY'] = 'poll'
os.environ['GRPC_ENABLE_FORK_SUPPORT'] = '1'
os.environ['GRPC_DNS_RESOLVER'] = 'native'
os.environ['GRPC_VERBOSITY'] = 'NONE'
os.environ['no_proxy'] = '*'

import pickle, json
from pathlib import Path
import numpy as np
# NOTE: faiss and sentence_transformers are imported lazily inside functions
# to avoid macOS mutex/gRPC threading deadlock on import

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "indices"

# Lazy loading - only load models when needed
_model = None
_bm25 = None
_passages = None
_ids = None
_faiss_index = None
_meta = None

def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print("Loading sentence transformer model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Model loaded.")
    return _model

def _get_bm25():
    global _bm25, _passages, _ids
    if _bm25 is None:
        print("Loading BM25 index...")
        bm25_obj = pickle.load(open(OUT / "bm25.pkl", "rb"))
        _bm25 = bm25_obj["bm25"]
        _passages = bm25_obj["passages"]
        _ids = bm25_obj["ids"]
        print("BM25 loaded.")
    return _bm25, _passages, _ids

def _get_faiss():
    global _faiss_index, _meta
    if _faiss_index is None:
        import faiss
        print("Loading FAISS index...")
        _faiss_index = faiss.read_index(str(OUT / "faiss_index.bin"))
        _meta = json.load(open(OUT / "meta.json", "r", encoding="utf-8"))
        print("FAISS index loaded.")
    return _faiss_index, _meta

def dense_retrieve(query, k=5):
    model = _get_model()
    faiss_index, meta = _get_faiss()
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    D, I = faiss_index.search(q_emb.astype('float32'), k)
    results = []
    for idx in I[0]:
        results.append({"id": meta["ids"][idx], "passage": meta["passages"][idx]})
    return results



def compute_confidence(query, top_k=1):
    model = _get_model()
    faiss_index, meta = _get_faiss()
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    D, I = faiss_index.search(q_emb.astype('float32'), top_k)
    # D are inner product scores (since faiss index normalized)
    if len(D[0]) == 0:
        return 0.0
    return float(D[0][0])  # top-1 similarity

def bm25_retrieve(query, k=5):
    bm25, passages, ids = _get_bm25()
    toks = query.split()
    top = bm25.get_top_n(toks, passages, n=k)
    return [{"passage": p} for p in top]

def hybrid_retrieve(query, k=5):
    """Reciprocal Rank Fusion (RRF) over both dense FAISS and sparse BM25 candidates."""
    dense = dense_retrieve(query, k=k * 2)
    bm = bm25_retrieve(query, k=k * 2)
    scores = {}
    passages_by_text = {}
    for rank, item in enumerate(dense, start=1):
        p = item["passage"]
        passages_by_text[p] = item
        scores[p] = scores.get(p, 0.0) + 1.0 / (60.0 + rank)
    for rank, item in enumerate(bm, start=1):
        p = item["passage"]
        if p not in passages_by_text:
            passages_by_text[p] = item
        scores[p] = scores.get(p, 0.0) + 1.0 / (60.0 + rank)
    ordered = sorted(scores.keys(), key=lambda p: scores[p], reverse=True)
    return [passages_by_text[p] for p in ordered[:k]]