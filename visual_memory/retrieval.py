"""Cosine retrieval with optional feedback-trained reranking."""
import json
import re

import numpy as np

from .store import normalized


def overlap(query, value):
    words = set(re.findall(r"[a-z0-9]+", value.casefold()))
    query_words = set(re.findall(r"[a-z0-9]+", query.casefold()))
    return len(words & query_words) / max(1, len(words))


def search(store, encoder, query, top_k=5, min_similarity=0.20, location=None,
           use_feedback=True):
    if not query.strip():
        raise ValueError("Enter a question or object description.")
    if not 1 <= top_k <= 50 or not -1 <= min_similarity <= 1:
        raise ValueError("Invalid retrieval limits.")
    vector = normalized(encoder.text(query))
    ranker = store.ranker(encoder.model_id) if use_feedback else None
    results = []
    for row in store.list(model_id=encoder.model_id, location=location):
        candidate = np.array(json.loads(row["embedding"]), dtype=np.float32)
        if candidate.shape != vector.shape:
            raise ValueError("Stored embedding dimensions differ; use a new memory directory.")
        similarity = float(np.clip(vector @ candidate, -1, 1))
        if similarity < min_similarity:
            continue
        features = [similarity, overlap(query, row["note"]), overlap(query, row["location"])]
        score = similarity
        if ranker:
            prediction = float(np.clip(np.r_[1.0, features] @ ranker["weights"], 0, 1))
            score = 0.7 * similarity + 0.3 * prediction
        row.update(similarity=similarity, score=score, features=features)
        row.pop("embedding")
        row.pop("fingerprint")
        results.append(row)
    return sorted(results, key=lambda row: (row["score"], row["observed_at"]), reverse=True)[:top_k]
