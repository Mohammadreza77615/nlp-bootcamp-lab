"""Content-based movie recommendations using overview TF-IDF."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_movies(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = {"title", "overview"} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    frame = frame[["title", "overview"]].dropna(subset=["title", "overview"]).copy()
    frame["overview"] = frame["overview"].astype(str).str.strip()
    return frame[frame["overview"] != ""].drop_duplicates(subset="title").reset_index(drop=True)


def build_movie_matrix(frame: pd.DataFrame, min_df: int = 2, max_df: float = 0.85):
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, norm="l2",
                                 min_df=min_df, max_df=max_df, ngram_range=(1, 2))
    return vectorizer, vectorizer.fit_transform(frame["overview"])


def recommend(title: str, frame: pd.DataFrame, matrix, top_k: int = 5,
              similarity_threshold: float = 0.0) -> list[tuple[str, float]]:
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if len(frame) != matrix.shape[0]:
        raise ValueError("Movies and matrix must have the same number of rows")
    matches = frame["title"].astype(str).str.strip().str.lower().eq(title.strip().lower())
    positions = matches.to_numpy().nonzero()[0]
    if len(positions) == 0:
        raise ValueError(f"Movie {title!r} not found")
    position = positions[0]
    scores = cosine_similarity(matrix[position:position + 1], matrix).ravel()
    scores[position] = -1.0
    order = scores.argsort()[::-1][:top_k]
    return [(str(frame.iloc[index]["title"]), float(scores[index]))
            for index in order if scores[index] > similarity_threshold]
