"""Cosine retrieval with optional feedback-trained reranking."""
import json
import re

import numpy as np

from .store import normalized

_STOP_WORDS = set("annie hey have has had you your i me my we our ever seen see saw show find "
                 "please a an the of to for in on at from where when what which is was were "
                 "it this that any do did can could would last before previously photo image picture".split())


def terms(value):
    words = re.findall(r"[a-z0-9]+", value.casefold())
    return {word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
            for word in words if word not in _STOP_WORDS}


def text_evidence(row, query_terms):
    metadata = json.loads(row.get("metadata", "{}"))
    labels = " ".join(d.get("label", "") for d in metadata.get("detections", []))
    labels += " " + metadata.get("crop", {}).get("label", "")
    note = row["note"]
    sources = []
    if query_terms and not ({"no", "not", "without"} & terms(note)) and query_terms <= terms(note + " " + row["location"]):
        sources.append("notes")
    if query_terms and query_terms <= terms(labels + " " + row["location"]):
        sources.append("detector_labels")
    return sources


def overlap(query, value):
    words = set(re.findall(r"[a-z0-9]+", value.casefold()))
    query_words = set(re.findall(r"[a-z0-9]+", query.casefold()))
    return len(words & query_words) / max(1, len(words))


def search(store, encoder, query, top_k=5, min_similarity=0.20, location=None,
           use_feedback=True, include_candidates=False):
    if not query.strip():
        raise ValueError("Enter a question or object description.")
    if not 1 <= top_k <= 50 or not -1 <= min_similarity <= 1:
        raise ValueError("Invalid retrieval limits.")
    query_terms = terms(query)
    # CLIP aligns captions better than conversational prefixes such as "have you ever seen".
    caption_terms = [word for word in re.findall(r"[a-z0-9]+", query.casefold()) if terms(word)]
    visual_query = "a photo of " + " ".join(caption_terms) if caption_terms else query
    vector = normalized(encoder.text(visual_query))
    ranker = store.ranker(encoder.model_id) if use_feedback else None
    results = []
    for row in store.list(model_id=encoder.model_id, location=location):
        candidate = np.array(json.loads(row["embedding"]), dtype=np.float32)
        if candidate.shape != vector.shape:
            raise ValueError("Stored embedding dimensions differ; use a new memory directory.")
        similarity = float(np.clip(vector @ candidate, -1, 1))
        sources = text_evidence(row, query_terms)
        if similarity >= min_similarity:
            sources.append("image")
        if not sources and not include_candidates:
            continue
        features = [similarity, overlap(query, row["note"]), overlap(query, row["location"])]
        score = max(similarity, .55) if sources and "image" not in sources else similarity
        if ranker:
            prediction = float(np.clip(np.r_[1.0, features] @ ranker["weights"], 0, 1))
            score = 0.7 * score + 0.3 * prediction
        row.update(similarity=similarity, score=score, features=features,
                   match_sources=sources, qualified=bool(sources))
        row.pop("embedding")
        row.pop("fingerprint")
        results.append(row)
    return sorted(results, key=lambda row: (row["score"], row["observed_at"]), reverse=True)[:top_k]
