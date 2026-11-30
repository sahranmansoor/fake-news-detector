"""Train TF-IDF + LogisticRegression / MultinomialNB, evaluate, save the best."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .data import load_data
from .preprocess import clean_text

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "fake_news_pipeline.joblib"
META_PATH = MODELS_DIR / "metadata.json"


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                           sublinear_tf=True, max_features=200_000)


def build_pipelines() -> dict[str, Pipeline]:
    return {
        "logreg": Pipeline([("tfidf", _tfidf()),
                            ("clf", LogisticRegression(C=4.0, max_iter=1000))]),
        "naive_bayes": Pipeline([("tfidf", _tfidf()),
                                 ("clf", MultinomialNB(alpha=0.1))]),
    }


def main() -> None:
    df = load_data()
    print(f"Loaded {len(df):,} articles | fake={int(df.label.sum()):,} "
          f"real={int((df.label == 0).sum()):,}")

    print("Cleaning text with NLTK (first run downloads stopwords)...")
    df["clean"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    results, fitted = {}, {}
    for name, pipe in build_pipelines().items():
        print(f"\n=== {name} ===")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "f1_macro": float(f1_score(y_test, pred, average="macro")),
            "f1_fake": float(f1_score(y_test, pred, pos_label=1)),
        }
        print(classification_report(y_test, pred, target_names=["REAL", "FAKE"], digits=4))
        fitted[name] = (pipe, pred)

    best = max(results, key=lambda k: results[k]["f1_macro"])
    pipe, pred = fitted[best]

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    META_PATH.write_text(json.dumps({
        "best_model": best,
        "labels": {"0": "REAL", "1": "FAKE"},
        "metrics": results,
        "n_train": len(X_train), "n_test": len(X_test),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }, indent=2))

    plt.switch_backend("Agg")
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["REAL", "FAKE"], cmap="Blues", colorbar=False)
    plt.title(f"Confusion matrix — {best}")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print(f"\nBest model: {best} -> {results[best]}")
    print(f"Saved: {MODEL_PATH}, {META_PATH}, {MODELS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
