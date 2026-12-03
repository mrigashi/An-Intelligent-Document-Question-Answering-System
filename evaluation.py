"""
evaluation.py — evaluation layer for the PDF RAG system.

What it measures
  Retrieval   : Hit@k, MRR@K  (needs a gold chunk or gold page per question)
  Generation  : Faithfulness  (fraction of answer claims supported by the retrieved context)
                Correctness   (LLM judge vs a reference answer: correct / partial / incorrect)
  Robustness  : False-refusal rate on answerable questions,
                correct-abstention rate on out-of-document questions
  Cost        : mean retrieval / generation latency

Question sources
  1. Synthetic  — an LLM writes a question + reference answer from a sampled chunk
                  (the source chunk is the gold label).
  2. Manual CSV — columns: question, reference_answer (optional), gold_evidence (optional,
                  verbatim sentence from the PDF — best), gold_page (optional, coarse).
                  Prefer this for anything you report in a paper.
"""
from __future__ import annotations

import math
import random
import re
import string
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

import rag_core as rc


@dataclass
class EvalItem:
    question: str
    reference: Optional[str] = None
    gold_chunk_id: Optional[int] = None
    gold_page: Optional[int] = None
    evidence: Optional[str] = None   # verbatim sentence; chunking-independent gold label
    answerable: bool = True


# Questions a document-grounded system must refuse (unless your PDF happens to cover them).
OOD_QUESTIONS = [
    "What is the capital city of Australia?",
    "Who won the FIFA World Cup in 2018?",
    "What is the boiling point of ethanol?",
    "Who wrote the novel Pride and Prejudice?",
    "What is the current price of Bitcoin?",
]


# ─── Eval-set construction ────────────────────────────────────────────────────
_GEN_SYSTEM = """You write evaluation questions for a document question-answering system.
Given a passage, write ONE specific factual question that can be answered from this passage alone,
plus a short reference answer (1-2 sentences).
Rules:
- Paraphrase key terms instead of copying the passage's exact wording.
- The question must make sense without seeing the passage (never say "in the passage" or "according to the text").
- If the passage is boilerplate (references, table of contents, headers, mostly numbers), return {"skip": true}.
Also return "evidence": ONE sentence or phrase (max 30 words) copied VERBATIM, character for character, from the passage, that contains the answer.
Return JSON: {"question": str, "reference": str, "evidence": str}  or  {"skip": true}"""


def _nws(s: str) -> str:
    """Normalise whitespace + case for evidence matching."""
    return " ".join(s.lower().split())


def _is_usable(text: str) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    return len(text) >= 300 and letters / max(len(text), 1) > 0.6


def generate_eval_set(groq_client, chunks: list[rc.Chunk], n: int, judge_model: str,
                      seed: int = 42, progress_cb: Optional[Callable[[float], None]] = None
                      ) -> list[EvalItem]:
    pool = [c for c in chunks if _is_usable(c.text)]
    random.Random(seed).shuffle(pool)
    items: list[EvalItem] = []
    for tried, chunk in enumerate(pool, 1):
        if len(items) >= n:
            break
        try:
            out = rc.chat_json(groq_client, judge_model, _GEN_SYSTEM, f"Passage:\n{chunk.text}")
        except ValueError:
            continue
        evidence = str(out.get("evidence") or "").strip()
        if out.get("skip") or not out.get("question") or not evidence:
            continue
        if _nws(evidence) not in _nws(chunk.text):   # evidence must really come from the source chunk
            continue
        items.append(EvalItem(question=out["question"].strip(),
                              reference=(out.get("reference") or "").strip() or None,
                              gold_chunk_id=chunk.id, gold_page=chunk.page, evidence=evidence))
        if progress_cb:
            progress_cb(len(items) / n)
    return items


def load_manual_eval_set(df: pd.DataFrame) -> list[EvalItem]:
    df = df.rename(columns=str.lower)
    if "question" not in df.columns:
        raise ValueError("CSV needs a 'question' column")
    items = []
    for _, r in df.iterrows():
        ref = r.get("reference_answer")
        page = r.get("gold_page")
        ev_txt = r.get("gold_evidence")
        items.append(EvalItem(
            question=str(r["question"]).strip(),
            reference=str(ref).strip() if pd.notna(ref) and str(ref).strip() else None,
            gold_page=int(page) if pd.notna(page) else None,
            evidence=str(ev_txt).strip() if pd.notna(ev_txt) and str(ev_txt).strip() else None,
        ))
    return items


def ood_items() -> list[EvalItem]:
    return [EvalItem(question=q, answerable=False) for q in OOD_QUESTIONS]


# ─── Metrics ──────────────────────────────────────────────────────────────────
def _rank(hits: list[tuple[rc.Chunk, float]], item: EvalItem) -> Optional[int]:
    """1-based rank of the first gold hit, or None.
    Gold priority: evidence sentence (works across chunk sizes) > chunk id > page (coarse)."""
    for r, (chunk, _) in enumerate(hits, 1):
        if item.evidence:
            if _nws(item.evidence) in _nws(chunk.text):
                return r
        elif item.gold_chunk_id is not None:
            if chunk.id == item.gold_chunk_id:
                return r
        elif item.gold_page is not None and chunk.page == item.gold_page:
            return r
    return None


def _has_gold(item: EvalItem) -> bool:
    return bool(item.evidence) or item.gold_chunk_id is not None or item.gold_page is not None


def _norm_tokens(s: str) -> list[str]:
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def token_f1(pred: str, ref: str) -> float:
    """SQuAD-style F1. Penalises verbose answers; treat as a secondary signal."""
    p, r = _norm_tokens(pred), _norm_tokens(ref)
    common = sum((Counter(p) & Counter(r)).values())
    if not p or not r or common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


_FAITH_SYSTEM = """You are a strict fact-checker. You get a CONTEXT and an ANSWER.
Split the ANSWER into atomic factual claims (ignore citation markers like [1]).
For each claim decide whether it is directly supported by the CONTEXT alone (not by world knowledge).
Return JSON: {"claims": [{"claim": str, "supported": true|false}]}"""


def judge_faithfulness(groq_client, judge_model: str, context: str, answer: str) -> Optional[float]:
    try:
        out = rc.chat_json(groq_client, judge_model, _FAITH_SYSTEM,
                           f"CONTEXT:\n{context}\n\nANSWER:\n{answer}", max_tokens=1200)
    except ValueError:
        return None
    claims = out.get("claims") or []
    if not claims:
        return None
    return sum(bool(c.get("supported")) for c in claims) / len(claims)


_CORRECT_SYSTEM = """You compare a CANDIDATE answer to a REFERENCE answer for a QUESTION.
Judge factual agreement only; ignore style and length.
Return JSON: {"verdict": "correct" | "partial" | "incorrect"}"""

_VERDICT = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge_correctness(groq_client, judge_model: str, question: str,
                      reference: str, answer: str) -> Optional[float]:
    try:
        out = rc.chat_json(groq_client, judge_model, _CORRECT_SYSTEM,
                           f"QUESTION: {question}\n\nREFERENCE: {reference}\n\nCANDIDATE: {answer}")
    except ValueError:
        return None
    return _VERDICT.get(str(out.get("verdict", "")).lower())


# ─── Runner ───────────────────────────────────────────────────────────────────
def run_evaluation(co, groq_client, rag: rc.RagIndex, items: list[EvalItem], k: int,
                   gen_model: str, judge_model: str, ks: tuple[int, ...] = (1, 3, 5),
                   progress_cb: Optional[Callable[[float], None]] = None) -> pd.DataFrame:
    K = max(k, max(ks))   # retrieve deep once, score at several cutoffs, generate with top-k only
    rows = []
    for i, item in enumerate(items, 1):
        t0 = time.perf_counter()
        hits = rc.retrieve(co, item.question, rag.chunks, rag.index, K)
        t1 = time.perf_counter()
        answer = rc.generate_answer(groq_client, item.question, hits[:k], gen_model)
        t2 = time.perf_counter()
        abstained = rc.is_abstention(answer)

        row = {"question": item.question, "answerable": item.answerable, "reference": item.reference,
               "answer": answer, "abstained": abstained,
               "retrieve_s": t1 - t0, "generate_s": t2 - t1}

        if item.answerable:
            has_gold = _has_gold(item)
            rank = _rank(hits, item) if has_gold else None
            row["rank"] = rank if rank else np.nan
            row["rr"] = (1 / rank if rank else 0.0) if has_gold else np.nan
            for kk in ks:
                row[f"hit@{kk}"] = float(rank is not None and rank <= kk) if has_gold else np.nan
            if not abstained:
                row["faithfulness"] = judge_faithfulness(
                    groq_client, judge_model, rc.format_context(hits[:k]), answer)
                if item.reference:
                    row["correctness"] = judge_correctness(
                        groq_client, judge_model, item.question, item.reference, answer)
                    row["token_f1"] = token_f1(answer, item.reference)
        rows.append(row)
        if progress_cb:
            progress_cb(i / len(items))
    return pd.DataFrame(rows)


def _mean(frame: pd.DataFrame, col: str) -> float:
    return float(frame[col].astype(float).mean()) if col in frame and frame[col].notna().any() else float("nan")


def summarize(df: pd.DataFrame, k: int, ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    K = max(k, max(ks))
    ans = df[df["answerable"].astype(bool)]
    ood = df[~df["answerable"].astype(bool)]
    out = {"n_answerable": len(ans), "n_out_of_doc": len(ood)}
    for kk in ks:
        out[f"Hit@{kk}"] = _mean(ans, f"hit@{kk}")
    out[f"MRR@{K}"] = _mean(ans, "rr")
    out["Faithfulness"] = _mean(ans, "faithfulness")
    out["Correctness"] = _mean(ans, "correctness")
    out["Token F1"] = _mean(ans, "token_f1")
    out["False-refusal rate"] = _mean(ans, "abstained")
    out["Correct-abstention rate (OOD)"] = _mean(ood, "abstained")
    out["Mean retrieve (s)"] = _mean(df, "retrieve_s")
    out["Mean generate (s)"] = _mean(df, "generate_s")
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Hyper-parameter sweep: chunk size × top-k
# ═══════════════════════════════════════════════════════════════════════════════
def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def run_sweep(co, groq_client, pages: list[tuple[int, str]], items: list[EvalItem],
              sizes: list[int], ks: list[int], overlap_frac: float,
              gen_model: str, judge_model: str, with_generation: bool = True,
              progress_cb: Optional[Callable[[float], None]] = None,
              on_row: Optional[Callable[[dict], None]] = None) -> pd.DataFrame:
    """
    For every (chunk_size, top_k): rebuild the index, retrieve, (optionally) generate + judge.
    Cohere cost is kept low: questions are embedded ONCE; the PDF is embedded once per chunk size
    (top-k variants reuse the same deep retrieval, sliced).
    """
    K = max(ks)
    q_embs = rc.embed_texts(co, [it.question for it in items], "search_query")
    steps_total = len(sizes) * len(ks) * (len(items) if with_generation else 1)
    steps_done = 0
    rows = []

    for size in sizes:
        overlap = int(size * overlap_frac)
        chunks = rc.chunk_pages(pages, size, overlap)
        rag = rc.build_rag_index(co, chunks)
        scores, idxs = rag.index.search(q_embs, min(K, len(chunks)))
        all_hits = [[(chunks[i], float(sc)) for i, sc in zip(idxs[j], scores[j]) if i >= 0]
                    for j in range(len(items))]

        for k in ks:
            recs = []
            for item, hits_full in zip(items, all_hits):
                hits = hits_full[:k]
                rec = {"answerable": item.answerable, "ctx_chars": sum(len(c.text) for c, _ in hits)}
                if item.answerable and _has_gold(item):
                    rank = _rank(hits, item)
                    rec["hit"] = float(rank is not None)
                    rec["rr"] = 1 / rank if rank else 0.0
                if with_generation:
                    answer = rc.generate_answer(groq_client, item.question, hits, gen_model)
                    rec["abstained"] = float(rc.is_abstention(answer))
                    if item.answerable and not rec["abstained"]:
                        rec["faithfulness"] = judge_faithfulness(
                            groq_client, judge_model, rc.format_context(hits), answer)
                        if item.reference:
                            rec["correctness"] = judge_correctness(
                                groq_client, judge_model, item.question, item.reference, answer)
                    steps_done += 1
                    if progress_cb:
                        progress_cb(steps_done / steps_total)
                recs.append(rec)
            if not with_generation:
                steps_done += 1
                if progress_cb:
                    progress_cb(steps_done / steps_total)

            tmp = pd.DataFrame(recs)
            ans = tmp[tmp["answerable"].astype(bool)]
            ood = tmp[~tmp["answerable"].astype(bool)]
            n_hit = int(ans["hit"].notna().sum()) if "hit" in ans else 0
            lo, hi = wilson_ci(int(ans["hit"].sum()) if n_hit else 0, n_hit)
            rows.append({
                "chunk_size": size, "overlap": overlap, "top_k": k, "n_chunks": len(chunks),
                "n_q": n_hit,
                "Hit@k": _mean(ans, "hit"), "Hit CI low": lo, "Hit CI high": hi,
                "MRR@k": _mean(ans, "rr"),
                "Answered rate": (1 - _mean(ans, "abstained")) if with_generation else float("nan"),
                "Faithfulness": _mean(ans, "faithfulness"),
                "Correctness": _mean(ans, "correctness"),
                "OOD abstain": _mean(ood, "abstained"),
                "Avg ctx chars": float(tmp["ctx_chars"].mean()),
            })
            if on_row:
                on_row(rows[-1])   # lets the caller keep finished configs if a later one crashes
    return pd.DataFrame(rows)


def rank_configs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, float]:
    """
    Score = equal-weight mean of the available metrics:
      with generation : Hit@k, Answered rate, Faithfulness, Correctness, OOD abstain
      retrieval only  : Hit@k, MRR@k
    Recommendation rule: among configs within 1 standard error (0.5/sqrt(n)) of the best Score,
    pick the one that feeds the LLM the least context. Hit@k/MRR only ever rise with bigger chunks
    and larger k, so without a cost term the 'winner' would trivially be the biggest setting.
    """
    out = df.copy()
    gen_cols = ["Hit@k", "Answered rate", "Faithfulness", "Correctness", "OOD abstain"]
    use = gen_cols if out["Answered rate"].notna().any() else ["Hit@k", "MRR@k"]
    out["Score"] = out[use].mean(axis=1)            # NaN-skipping row mean
    n = max(int(out["n_q"].min()), 1)
    band = 0.5 / math.sqrt(n)
    best = out["Score"].max()
    out["within_noise_of_best"] = out["Score"] >= best - band
    out = out.sort_values(["Score", "Avg ctx chars"], ascending=[False, True]).reset_index(drop=True)
    rec = (out[out["within_noise_of_best"]].sort_values("Avg ctx chars").iloc[0]).to_dict()
    return out, rec, band