"""Ridge regression learns relevance ratings, not LLM weights or motor policies."""
import hashlib
import json

import numpy as np

from .store import utc_time


def fit(rows, alpha=1.0):
    x = np.array([[1.0, *json.loads(row["features"])] for row in rows])
    y = np.array([row["rating"] / 2 for row in rows])
    penalty = np.eye(4) * alpha
    penalty[0, 0] = 0  # Do not regularize the intercept.
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def train(store, model_id):
    rows = store.feedback(model_id)
    queries = sorted({row["query"] for row in rows},
                     key=lambda q: hashlib.sha256(q.encode()).hexdigest())
    if len(rows) < 12 or len(queries) < 3 or len({r["rating"] for r in rows}) < 2:
        raise ValueError("Collect at least 12 ratings across 3 questions and 2 rating values first.")
    report = {
        "ratings": len(rows), "questions": len(queries), "trained_at": utc_time(),
        "feature_names": ["intercept", "cosine_similarity", "note_overlap", "location_overlap"],
        "evaluation": None,
    }
    # Hold out entire questions so candidate pairs from one question cannot leak.
    if len(queries) >= 5:
        heldout = set(queries[:max(1, len(queries) // 5)])
        training = [row for row in rows if row["query"] not in heldout]
        testing = [row for row in rows if row["query"] in heldout]
        weights = fit(training)
        x_test = np.array([[1, *json.loads(row["features"])] for row in testing])
        y_test = np.array([row["rating"] / 2 for row in testing])
        predicted = np.clip(x_test @ weights, 0, 1)
        baseline = np.clip(x_test[:, 1], 0, 1)
        report["evaluation"] = {
            "heldout_questions": sorted(heldout), "heldout_ratings": len(testing),
            "baseline_rating_mae": float(np.mean(np.abs(baseline - y_test))),
            "regression_rating_mae": float(np.mean(np.abs(predicted - y_test))),
            "note": "Rating prediction error; does not establish retrieval or navigation accuracy.",
        }
    report["weights"] = fit(rows).tolist()
    store.save_ranker(model_id, report)
    return report
