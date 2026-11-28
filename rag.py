"""rag.py -- chunking, the ChromaDB policy store, retrieval and the grounded policy answer (Part D task 4).

Embeddings: Chroma's built-in ONNXMiniLM_L6_V2 (the all-MiniLM-L6-v2 model without PyTorch), which the brief allows
in place of SentenceTransformerEmbeddingFunction and which gives the same similarities to within 0.001.
"""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer subscriber questions about company policy. Answer using only the "
                   "context below. If the context does not contain the answer, say that you do not have enough "
                   "information to answer.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."
_EF = None


def chunk_text(text, size=400, overlap=60):
    """Fixed-size character chunks starting every size-overlap characters, while start + overlap < len(text)."""
    step, out, start = size - overlap, [], 0
    while start + overlap < len(text):
        out.append(text[start:start + size])
        start += step
    return out


def load_policies():
    """Return {file name: text} for the five policy files, sorted by name."""
    return {os.path.basename(p): open(p).read() for p in sorted(glob.glob(f"{POLICY_DIR}/*.txt"))}


def build_collection(size=400, overlap=60, name="policies"):
    """Chunk every policy file and store the chunks in a fresh in-memory Chroma collection with cosine distance."""
    global _EF
    _EF = _EF or embedding_functions.ONNXMiniLM_L6_V2()
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:  # collection did not exist yet
        pass
    col = client.create_collection(name, embedding_function=_EF, configuration={"hnsw": {"space": "cosine"}})
    ids, docs, metas = [], [], []
    for src, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{src}#{i}")
            docs.append(ch)
            metas.append({"source": src, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(query, k=3, col=None):
    """Top-k chunks for `query` as dicts with source, similarity (1 - cosine distance) and text."""
    col = col or build_collection()
    r = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]


def format_context(hits):
    """Each chunk preceded by [<file name>] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(question, col, threshold):
    """Grounded answer: fallback without a model call if the best similarity is below `threshold`."""
    hits = retrieve(question, 3, col)
    if hits[0]["similarity"] < threshold:
        return {"answer": FALLBACK, "sources": [], "hits": hits}
    user = f"CONTEXT:\n{format_context(hits)}\n\nQUESTION:\n{question}"
    text = call_llm([{"role": "system", "content": GROUNDED_SYSTEM}, {"role": "user", "content": user}])
    return {"answer": text, "sources": [h["source"] for h in hits], "hits": hits}


def answer_ungrounded(question):
    """The comparison prompt: no context, no grounding instruction, no threshold."""
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}])
