"""NLTK text cleaning shared by training, notebook and the Streamlit app."""
from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

_TOKENIZER = RegexpTokenizer(r"[a-z]{2,}")  # fast; no punkt models needed
_STOPWORDS: set[str] = set()
_LEMMATIZER: WordNetLemmatizer | None = None
_READY = False

# Dataset artifacts that leak the label: every REAL article starts with
# "(Reuters)", FAKE ones often end with "pic.twitter.com" / "Getty".
_ARTIFACTS = {"reuters", "pic", "twitter", "com", "getty", "image",
              "images", "video", "via", "watch", "featured"}


def ensure_nltk(lemmatize: bool = False) -> None:
    global _READY, _STOPWORDS, _LEMMATIZER
    if not _READY:
        nltk.download("stopwords", quiet=True)
        _STOPWORDS = set(stopwords.words("english")) - {"no", "not", "nor", "never"}
        _STOPWORDS |= _ARTIFACTS
        _READY = True
    if lemmatize and _LEMMATIZER is None:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        _LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str, lemmatize: bool = False) -> str:
    """Lowercase -> strip URLs/emails -> tokenize -> stopwords -> (lemma)."""
    ensure_nltk(lemmatize)
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("(reuters)", " ")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\S*\.(?:com|org|net)\S*", " ", text)
    tokens = [t for t in _TOKENIZER.tokenize(text) if t not in _STOPWORDS]
    if lemmatize and _LEMMATIZER:
        tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)
