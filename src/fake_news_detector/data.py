"""Load Kaggle 'Fake and real news dataset' (Fake.csv / True.csv)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
KAGGLE_DATASET = "clmentbisaillon/fake-and-real-news-dataset"
LABEL_NAMES = {0: "REAL", 1: "FAKE"}


def load_data() -> pd.DataFrame:
    """DataFrame[text, label], label 1 = FAKE, 0 = REAL."""
    DATA_DIR.mkdir(exist_ok=True)
    fake_csv, true_csv = DATA_DIR / "Fake.csv", DATA_DIR / "True.csv"

    if not (fake_csv.exists() and true_csv.exists()):
        import kagglehub
        print("Downloading dataset from Kaggle via kagglehub...")
        src = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        for name in ("Fake.csv", "True.csv"):
            (DATA_DIR / name).write_bytes((src / name).read_bytes())

    fake, true = pd.read_csv(fake_csv), pd.read_csv(true_csv)
    fake["label"], true["label"] = 1, 0
    df = pd.concat([fake, true], ignore_index=True)
    df["text"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.strip()
    return (df[["text", "label"]]
            .drop_duplicates()
            .loc[lambda d: d["text"].str.len() > 20]
            .sample(frac=1, random_state=42)
            .reset_index(drop=True))
