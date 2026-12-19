"""Train and evaluate a Persian-news classifier on a supplied CSV."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from nlp_lab.cleaning import clean_persian_text, persian_ratio


def load_news(path: str | Path, ratio_threshold: float = 0.3) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = {"body", "subgroup"} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    frame = frame.rename(columns={"body": "text", "subgroup": "label"})[["text", "label"]].dropna()
    frame = frame[frame["text"].str.strip().str.len() > 0].copy()
    label_counts = frame.groupby("text")["label"].transform("nunique")
    frame = frame[label_counts == 1].drop_duplicates(subset="text", keep="first").copy()
    frame = frame[frame["text"].map(persian_ratio) > ratio_threshold].copy()
    frame["clean_text"] = frame["text"].map(clean_persian_text)
    return frame[frame["clean_text"].str.len() > 0].reset_index(drop=True)


def clean_batch(texts):
    return [clean_persian_text(text) for text in texts]


def train_and_evaluate(frame: pd.DataFrame, cv_splits: int = 3, min_df: int = 3,
                       max_df: float = 0.9, n_jobs: int = 1):
    if frame["label"].nunique() < 2:
        raise ValueError("At least two classes are required for training.")
    train_text, test_text, train_labels, test_labels = train_test_split(
        frame["text"], frame["label"], test_size=0.2, random_state=42,
        stratify=frame["label"],
    )
    if train_labels.value_counts().min() < cv_splits:
        raise ValueError("Each class needs at least cv_splits examples in the training split.")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=min_df,
                                 max_df=max_df, max_features=50000, norm="l2", token_pattern=r"\S+")
    pipeline = Pipeline([("clean", FunctionTransformer(clean_batch, validate=False)),
                         ("tfidf", vectorizer), ("model", LogisticRegression(max_iter=1000))])
    grid = [
        {"model": [LogisticRegression(max_iter=1000)], "model__C": [0.5, 1, 4]},
        {"model": [LinearSVC()], "model__C": [0.1, 0.5, 1]},
    ]
    search = GridSearchCV(pipeline, grid, cv=StratifiedKFold(cv_splits, shuffle=True, random_state=42),
                          scoring="f1_macro", n_jobs=n_jobs)
    search.fit(train_text, train_labels)
    predictions = search.predict(test_text)
    report = classification_report(test_labels, predictions, zero_division=0, output_dict=True)
    return search, report


def save_classifier(search: GridSearchCV, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, target)
