# Fake News Detector

A small end-to-end ML project that classifies news articles as **FAKE** or **REAL**, with a Streamlit UI that shows word-level evidence for each prediction.

Trained on the Kaggle [Fake and real news dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (`Fake.csv` / `True.csv`).

> ⚠️ **Demo, not a fact-checker.** The model is trained on 2015–2018 articles and learns dataset artifacts (style, sources), not truth. Don't use it to make real-world decisions.

## Results

| Model | Accuracy | Macro F1 | Fake F1 |
| --- | ---: | ---: | ---: |
| **Logistic Regression** (best) | 98.49% | 98.48% | 98.34% |
| Multinomial Naive Bayes | 95.83% | 95.81% | 95.47% |

Evaluated on a stratified 20% holdout (7,821 test / 31,282 train articles). See `models/confusion_matrix.png` and `models/metadata.json`.

## How it works

1. **Load** — combines `Fake.csv` and `True.csv` into a shuffled, deduplicated `text` + `label` DataFrame (`1 = FAKE`, `0 = REAL`). Downloads the dataset via `kagglehub` on first run if `data/` is empty.
2. **Clean** — lowercase, strip URLs/emails, tokenize with a regex tokenizer, remove stopwords (keeping negation words), and drop dataset-leak artifacts like `reuters`, `pic.twitter.com`, `getty`.
3. **Vectorize & classify** — TF-IDF (1–2 grams, sublinear TF, up to 200k features) → Logistic Regression or Multinomial Naive Bayes. The better model by macro F1 is saved.
4. **Explain** — contribution of each word = TF-IDF weight × model coefficient (or NB log-prob difference). Positive values push toward FAKE, negative toward REAL.

## Project structure

```
app.py                          # Streamlit UI
src/fake_news_detector/
  data.py                       # Kaggle dataset loader
  preprocess.py                 # NLTK text cleaning
  train.py                      # training, evaluation, artifact saving
  explain.py                    # word-level prediction explanations
notebooks/01_fake_news.py       # EDA & training notebook (percent-format .py)
models/
  fake_news_pipeline.joblib     # trained pipeline
  metadata.json                 # metrics & run info
  confusion_matrix.png
data/                           # Fake.csv / True.csv (gitignored)
```

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

First training run downloads the dataset from Kaggle (configure Kaggle credentials for `kagglehub`, e.g. `~/.kaggle/kaggle.json`) and NLTK stopwords.

## Usage

### Run the Streamlit app

```bash
uv run streamlit run app.py
```

Paste an article (title + body works best) and click **Classify** to see the predicted label, probabilities, top evidence terms, and the cleaned text fed to the model.

### Train / retrain

```bash
uv run python -m fake_news_detector.train
```

This loads the data, trains both models, prints classification reports, and writes the best pipeline plus metadata and confusion matrix to `models/`.

### Notebook

```bash
uv run jupyter lab
```

Then open `notebooks/01_fake_news.py` (percent-format cells) with the project venv kernel.

### Python API

```python
import joblib
from fake_news_detector.explain import explain

pipe = joblib.load("models/fake_news_pipeline.joblib")
result = explain(pipe, "Your article text here...", top_k=8)

result["prediction"]      # 1 = FAKE, 0 = REAL
result["probabilities"]   # [P(REAL), P(FAKE)]
result["fake_evidence"]   # [(term, contribution), ...]
result["real_evidence"]   # [(term, contribution), ...]
```

## Limitations

- Performance reflects quirks of this dataset (e.g., Reuters datelines, social-media footers); the cleaning step removes some obvious leaks but not all of them.
- The model does not verify facts and may be overconfident on out-of-distribution text.
- Trained only on English-language political news from 2015–2018.
