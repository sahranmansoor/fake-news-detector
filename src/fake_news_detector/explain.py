"""Per-word explanations: TF-IDF weight x model coefficient.
Positive contribution pushes toward FAKE (class 1), negative toward REAL."""
from __future__ import annotations

import numpy as np

from .preprocess import clean_text


def explain(pipeline, raw_text: str, top_k: int = 10) -> dict:
    cleaned = clean_text(raw_text)
    if not cleaned.strip():
        raise ValueError("No usable words left after cleaning — paste a longer article.")

    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    x = vec.transform([cleaned])

    weights = x.toarray().ravel()
    names = vec.get_feature_names_out()

    if hasattr(clf, "coef_"):                      # LogisticRegression
        contributions = weights * clf.coef_[0]
    else:                                          # MultinomialNB
        contributions = weights * (clf.feature_log_prob_[1] - clf.feature_log_prob_[0])

    nz = np.flatnonzero(weights)
    order = nz[np.argsort(contributions[nz])]
    fake_evidence = [(str(names[i]), float(contributions[i]))
                     for i in order[::-1] if contributions[i] > 0][:top_k]
    real_evidence = [(str(names[i]), float(contributions[i]))
                     for i in order if contributions[i] < 0][:top_k]

    return {
        "prediction": int(clf.predict(x)[0]),
        "probabilities": clf.predict_proba(x)[0].tolist(),  # [P(REAL), P(FAKE)]
        "cleaned": cleaned,
        "fake_evidence": fake_evidence,
        "real_evidence": real_evidence,
    }
