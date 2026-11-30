# -*- coding: utf-8 -*-
"""Zero-embedding Lorebook + BM25/CJK-bigram read-only game knowledge base.

Inspired by SillyTavern World Info (primary/secondary keyword triggers) and
minirag/groundgate-lite (zero-embedding lexical retrieval). Strictly read-only.
"""

from __future__ import annotations

import math
from typing import Any

VALID_TOPICS = frozenset({"all", "crops", "recipes", "craft", "shop", "fishing", "reputation", "rules"})
MAX_QUERY_CHARS = 80


def _tokenize_cjk_bigrams(text: str) -> list[str]:
    clean = (text or "").strip().lower()
    tokens: list[str] = []
    word: list[str] = []
    for i, ch in enumerate(clean):
        code = ord(ch)
        if ("0" <= ch <= "9") or ("a" <= ch <= "z") or ch == "_":
            word.append(ch)
            continue
        if len(word) >= 2:
            tokens.append("".join(word))
        word.clear()
        if 0x4E00 <= code <= 0x9FFF:
            tokens.append(ch)
            if i + 1 < len(clean):
                nc = ord(clean[i + 1])
                if 0x4E00 <= nc <= 0x9FFF:
                    tokens.append(ch + clean[i + 1])
    if len(word) >= 2:
        tokens.append("".join(word))
    return tokens


def query_entries(
    entries: list[dict[str, Any]],
    raw_query: str,
    topic: str = "all",
    top_k: int = 3,
) -> dict[str, Any]:
    """Read-only Lorebook + BM25-style lexical retrieval over synced game entries."""
    q = (raw_query or "").strip()[:MAX_QUERY_CHARS]
    clean_topic = (topic or "all").strip().lower()
    if clean_topic not in VALID_TOPICS:
        clean_topic = "all"
    limit = max(1, min(int(top_k or 3), 5))
    if not q or not entries:
        return {"ok": True, "query": q, "topic": clean_topic, "hits": []}

    q_lower = q.lower()
    q_tokens = _tokenize_cjk_bigrams(q_lower)
    pool = [e for e in entries if clean_topic == "all" or str(e.get("topic", "")) == clean_topic]
    if not pool:
        return {"ok": True, "query": q, "topic": clean_topic, "hits": []}

    # Compute simple IDF across pool for BM25-like weighting
    n_docs = len(pool)
    df: dict[str, int] = {}
    doc_texts: list[str] = []
    for e in pool:
        dt = f"{e.get('title', '')} {e.get('content', '')}".lower()
        doc_texts.append(dt)
        seen = set()
        for tok in q_tokens:
            if tok not in seen and tok in dt:
                df[tok] = df.get(tok, 0) + 1
                seen.add(tok)

    scored: list[tuple[float, dict[str, Any]]] = []
    for e, dt in zip(pool, doc_texts):
        score = 0.0
        for k in e.get("keys", []) or []:
            ks = str(k).lower()
            if ks and ks in q_lower:
                score += 6.0 + min(3.0, len(ks) * 0.5)
        for a in e.get("aliases", []) or []:
            al = str(a).lower()
            if al and al in q_lower:
                score += 2.0
        for tok in q_tokens:
            if tok in dt:
                idf = math.log((n_docs - df.get(tok, 0) + 0.5) / (df.get(tok, 0) + 0.5) + 1.0)
                score += (1.4 if len(tok) >= 2 else 0.35) * max(0.5, idf)
        if score >= 1.5:
            scored.append((score, e))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    hits = [
        {
            "id": str(e.get("id", "")),
            "topic": str(e.get("topic", "")),
            "title": str(e.get("title", "")),
            "content": str(e.get("content", "")),
            "score": round(sc, 2),
        }
        for sc, e in scored[:limit]
    ]
    return {"ok": True, "query": q, "topic": clean_topic, "hits": hits}
