"""Wikipedia search for the thinker (runs in its own venv: /opt/search).

One LanceDB table holds 64k passages from 4,102 articles, with a full-text index and an embedding
per passage. A search runs both, merges the two rankings, adds exact-phrase hits for names, and
lets a cross-encoder pick the best few. Same index and models as https://github.com/omnaiduu/RAG.

POST /search  {"query": str, "k": int, "exact_terms": [str]} -> {"passages": [{idx,id,title,section,text}]}
POST /around  {"idx": [int]} -> those passages plus their neighbours in the same article
"""

import gzip
import json
import os
import re
import threading
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
import torch
import uvicorn
from fastapi import FastAPI
from lancedb.rerankers import RRFReranker
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer

PORT = int(os.environ.get("SEARCH_PORT", "8104"))
DATA = Path(os.environ.get("SEARCH_DATA", "/opt/search-data"))  # corpus.jsonl.gz + emb_bge_small_f16.npy
DB = os.environ.get("SEARCH_DB", "/tmp/lancedb")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
WORDS, OVERLAP = 140, 30


def load_passages(path: Path) -> list[dict]:
    """Cut articles into 140-word passages. Must match the cut used for the saved embeddings."""
    out: list[dict] = []
    with gzip.open(path, "rt") as f:
        for doc in map(json.loads, f):
            blocks, section, buf = [], "", []
            for line in doc["text"].split("\n"):
                m = re.match(r"^#{2,3} (.*)$", line.strip())
                if m:
                    if buf:
                        blocks.append((section, buf))
                    section, buf = m.group(1), []
                else:
                    buf.extend(line.split())
            if buf:
                blocks.append((section, buf))
            for sec, words in blocks:
                for start in range(0, max(len(words) - OVERLAP, 1), WORDS - OVERLAP):
                    piece = words[start : start + WORDS]
                    if len(piece) < 15 and start > 0:
                        continue
                    i = len(out)
                    out.append({"idx": i, "id": f"c{i:05d}", "title": doc["title"], "section": sec,
                                "text": " ".join(piece)})
    return out


def indexed_text(p: dict) -> str:
    return f"{p['title']} ({p['section']}): {p['text']}" if p["section"] else f"{p['title']}: {p['text']}"


passages = load_passages(DATA / "corpus.jsonl.gz")
texts = [indexed_text(p) for p in passages]
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE)
reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=384, device=DEVICE)
model_lock = threading.Lock()  # one search on the models at a time: faster than letting them compete


def open_table():
    emb = np.load(DATA / "emb_bge_small_f16.npy").astype(np.float32)
    if len(emb) != len(passages):
        raise SystemExit(f"{len(emb)} embeddings for {len(passages)} passages: corpus and embeddings do not match")
    table = lancedb.connect(DB).create_table(
        "passages",
        pa.table({
            "idx": pa.array(range(len(texts)), pa.int32()),
            "text": pa.array(texts),
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1)), emb.shape[1]),
        }),
        mode="overwrite",
    )
    table.create_fts_index("text", with_position=True, stem=True, remove_stop_words=True, replace=True)
    return table


table = open_table()


def _ids(query, k: int) -> list[int]:
    return [int(i) for i in query.limit(k).select(["idx"]).to_arrow()["idx"].to_pylist()]


def _clean(text: str) -> str:
    return re.sub(r"[^\w\s'-]", " ", text).strip()  # the full-text parser reads some characters as syntax


def _phrase(phrase: str) -> list[int]:
    try:
        return _ids(table.search(f'"{_clean(phrase)}"', query_type="fts"), 20)
    except Exception:  # noqa: BLE001 - e.g. a phrase made only of stop words
        return []


def _merge(rankings: list[list[int]]) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            scores[i] = scores.get(i, 0.0) + 1.0 / (61 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def hybrid(query: str, k: int, exact_terms: list[str]) -> list[int]:
    with model_lock:
        vec = embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True, show_progress_bar=False)[0]
    try:
        found = _ids(table.search(query_type="hybrid", vector_column_name="vector")
                     .vector(vec).text(_clean(query)).rerank(RRFReranker()), 50)
    except Exception:  # noqa: BLE001 - no usable words for the full-text half
        found = _ids(table.search(vec, vector_column_name="vector").distance_type("cosine"), 50)
    pool = _merge([found, *(_phrase(t) for t in exact_terms if _clean(t))])[:30]
    if not pool:
        return []
    with model_lock:
        scores = reranker.predict([(query, texts[i]) for i in pool], show_progress_bar=False)
    order = sorted(range(len(pool)), key=lambda j: (-float(scores[j]), pool[j]))
    return [pool[j] for j in order[:k]]


hybrid("warm up", 5, ["Paris"])
app = FastAPI()


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    exact_terms: list[str] = []


class AroundRequest(BaseModel):
    idx: list[int]


@app.get("/health")
def health():
    return {"ok": True, "passages": len(passages), "device": DEVICE}


@app.post("/search")
def search(r: SearchRequest):
    return {"passages": [passages[i] for i in hybrid(r.query, r.k, r.exact_terms)]}


@app.post("/around")
def around(r: AroundRequest):
    out: list[int] = []
    for i in r.idx:
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(passages) and passages[j]["title"] == passages[i]["title"] and j not in out:
                out.append(j)
    return {"passages": [passages[i] for i in out]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
