# %% [markdown]
# # Fake vs Real News — EDA & Training
# Run: `uv run jupyter lab` (kernel = project venv, thanks to uv)

# %%
import matplotlib.pyplot as plt
from fake_news_detector.data import load_data, LABEL_NAMES

df = load_data()
print(df.shape)
df.head()

# %%
df["label"].value_counts().rename(index=LABEL_NAMES).plot.bar(
    title="Class balance", rot=0, color=["#30a46c", "#e5484d"])
plt.show()

# %%
from fake_news_detector.preprocess import clean_text

df["clean"] = df["text"].apply(clean_text)
df["n_words"] = df["clean"].str.split().str.len()
df.groupby("label")["n_words"].describe()

# %%
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(
    df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

# %%
from sklearn.metrics import accuracy_score, classification_report, f1_score
from fake_news_detector.train import build_pipelines

fitted = {}
for name, pipe in build_pipelines().items():
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    fitted[name] = pipe
    print(f"\n=== {name} === acc={accuracy_score(y_te, pred):.4f} "
          f"f1_macro={f1_score(y_te, pred, average='macro'):.4f}")
    print(classification_report(y_te, pred, target_names=["REAL", "FAKE"], digits=4))

# %%
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(
    y_te, fitted["logreg"].predict(X_te), display_labels=["REAL", "FAKE"], cmap="Blues")
plt.show()

# %% [markdown]
# ## Explain a prediction

# %%
from fake_news_detector.explain import explain

explain(fitted["logreg"],
        "SHOCKING secret plan revealed! Whistleblowers say the media is hiding "
        "the truth. Share before this gets deleted!")
