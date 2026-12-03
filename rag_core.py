"""
rag_core.py — pure RAG logic (no Streamlit), so it can be unit-tested and
reused by the evaluation module.
"""
from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional

import faiss
import numpy as np
from pypdf import PdfReader

# ─── Config ───────────────────────────────────────────────────────────────────
COHERE_EMBED_MODEL = "embed-english-light-v3.0"   # 384-dim
GROQ_MODEL = "openai/gpt-oss-20b"                 # generation (llama-3.1-8b-instant was shut down 08/16/26 on free tier)
GROQ_JUDGE_MODEL = "openai/gpt-oss-120b"          # judge: use a STRONGER model than the generator
EMBED_BATCH_SIZE = 96

ABSTAIN = "This information is not found in the document."

SYSTEM_PROMPT = f"""You are a precise Q&A assistant. Answer using ONLY the numbered \
context excerpts provided. If the answer is not contained in them, reply exactly: \
"{ABSTAIN}"
Cite the excerpts you used like [1], [2]. Be concise."""


@dataclass
class Chunk:
    id: int
    text: str
    page: int  # 1-based page where the chunk starts


@dataclass
class RagIndex:
    chunks: list[Chunk]
    index: faiss.IndexFlatIP


# ─── Retry helper ─────────────────────────────────────────────────────────────
def call_with_retry(fn: Callable, *args, retries: int = 6, **kwargs):
    """Retry only on rate-limit / transient server errors (not on bad API keys)."""
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            status = getattr(e, "status_code", None)
            if status == 429 and "per day" in str(e).lower():
                raise   # daily quota: retrying for seconds is pointless
            if status not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))   # 2,4,8,16,32s — long sweeps hit Groq rate limits


# ─── PDF → pages ──────────────────────────────────────────────────────────────
def extract_pages(file_bytes: bytes) -> list[tuple[int, str]]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()   # extract once, not twice
        if text:
            pages.append((i, text))
    return pages


# ─── Sentence-aware chunking ──────────────────────────────────────────────────
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def chunk_pages(pages: list[tuple[int, str]], size: int = 800, overlap: int = 100) -> list[Chunk]:
    """
    Pack whole sentences into chunks of <= ~size chars, carrying the last
    sentences (<= overlap chars) into the next chunk. Chunks never span pages,
    so every chunk has a reliable page number for citation.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    overlap = max(0, min(overlap, size // 2))   # overlap >= size caused an infinite loop before

    chunks: list[Chunk] = []

    def emit(sentences: list[str], page: int):
        chunks.append(Chunk(id=len(chunks), text=" ".join(sentences), page=page))

    for page_no, text in pages:
        sents: list[str] = []
        for s in _SENT_SPLIT.split(text):
            s = " ".join(s.split())
            if not s:
                continue
            if len(s) > size:   # pathological long "sentence" (tables, URLs): hard split
                sents.extend(s[i:i + size] for i in range(0, len(s), size))
            else:
                sents.append(s)

        cur: list[str] = []
        cur_len = 0
        for s in sents:
            if cur and cur_len + len(s) + 1 > size:
                emit(cur, page_no)
                carry, n = [], 0
                for prev in reversed(cur):
                    if n + len(prev) > overlap:
                        break
                    carry.insert(0, prev)
                    n += len(prev) + 1
                cur, cur_len = carry, n
            cur.append(s)
            cur_len += len(s) + 1
        if cur:
            emit(cur, page_no)
    return chunks


# ─── Embeddings + index ───────────────────────────────────────────────────────
def embed_texts(co, texts: list[str], input_type: str = "search_document",
                progress_cb: Optional[Callable[[float], None]] = None) -> np.ndarray:
    """input_type: 'search_document' for chunks, 'search_query' for questions."""
    out = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        resp = call_with_retry(
            co.embed, texts=batch, model=COHERE_EMBED_MODEL,
            input_type=input_type, embedding_types=["float"],
        )
        out.extend(resp.embeddings.float_)
        if progress_cb:
            progress_cb(min((i + EMBED_BATCH_SIZE) / len(texts), 1.0))
    arr = np.asarray(out, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)


def build_rag_index(co, chunks: list[Chunk], progress_cb=None) -> RagIndex:
    embs = embed_texts(co, [c.text for c in chunks], "search_document", progress_cb)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    return RagIndex(chunks=chunks, index=index)


def retrieve(co, query: str, rag_chunks: list[Chunk], index: faiss.IndexFlatIP,
             k: int = 4) -> list[tuple[Chunk, float]]:
    k = min(k, len(rag_chunks))
    q = embed_texts(co, [query], "search_query")
    scores, idxs = index.search(q, k)
    # FAISS pads with -1 when fewer than k hits exist; -1 would silently index the LAST chunk.
    return [(rag_chunks[i], float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: Optional[str]) -> str:
    """Some reasoning models (e.g. Qwen) put <think>…</think> in the content."""
    return _THINK.sub("", text or "").strip()


def _model_kwargs(model: str) -> dict:
    """gpt-oss models are reasoning models: keep reasoning short so it doesn't eat max_tokens."""
    return {"reasoning_effort": "low"} if "gpt-oss" in model else {}


# ─── Generation ───────────────────────────────────────────────────────────────
def format_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(f"[{n}] (page {c.page})\n{c.text}" for n, (c, _) in enumerate(hits, 1))


def generate_answer(groq_client, query: str, hits: list[tuple[Chunk, float]],
                    model: str = GROQ_MODEL) -> str:
    resp = call_with_retry(
        groq_client.chat.completions.create,
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n\n{format_context(hits)}\n\n---\n\nQuestion: {query}"},
        ],
        temperature=0,        # deterministic -> reproducible evaluation
        max_tokens=2048,      # reasoning tokens count against this budget
        **_model_kwargs(model),
    )
    return strip_think(resp.choices[0].message.content)


def is_abstention(answer: str) -> bool:
    return ABSTAIN.lower().rstrip(".") in answer.lower()


def chat_json(groq_client, model: str, system: str, user: str, max_tokens: int = 800) -> dict:
    """LLM call that must return a JSON object. Raises ValueError if it doesn't."""
    resp = call_with_retry(
        groq_client.chat.completions.create,
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0,
        max_tokens=max(max_tokens, 2500),
        response_format={"type": "json_object"},
        **_model_kwargs(model),
    )
    try:
        return json.loads(strip_think(resp.choices[0].message.content))
    except json.JSONDecodeError as e:
        raise ValueError(f"Judge returned invalid JSON: {e}") from e