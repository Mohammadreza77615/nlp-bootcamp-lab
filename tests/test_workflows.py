import pandas as pd
import pytest

from nlp_lab.cleaning import clean_persian_text, persian_ratio
from nlp_lab.classifier import load_news, train_and_evaluate
from nlp_lab.jobs import parse_job_cards
from nlp_lab.movies import build_movie_matrix, load_movies, recommend


def test_cleaning_handles_persian_and_noise():
    assert persian_ratio("خبر ورزشی") > 0.5
    cleaned = clean_persian_text("خبر ورزشی https://example.com ۱۴۰۲")
    assert "خبر" in cleaned
    assert "https" not in cleaned
    assert "۱۴۰۲" not in cleaned


def test_conflicting_labels_are_excluded_before_deduplication(tmp_path):
    path = tmp_path / "news.csv"
    pd.DataFrame({"body": ["خبر مشابه فارسی", "خبر مشابه فارسی", "خبر دیگر فارسی"],
                  "subgroup": ["الف", "ب", "الف"]}).to_csv(path, index=False)
    frame = load_news(path)
    assert frame["text"].tolist() == ["خبر دیگر فارسی"]


def test_training_smoke_with_stratified_holdout():
    frame = pd.DataFrame({
        "text": [f"ورزشی فوتبال بازی شماره{index}" for index in range(12)]
                      + [f"اقتصادی بانک بازار شماره{index}" for index in range(12)],
        "label": ["ورزشی"] * 12 + ["اقتصادی"] * 12,
    })
    search, report = train_and_evaluate(frame, cv_splits=2, min_df=1, max_df=1.0)
    assert search.best_estimator_.named_steps["tfidf"].vocabulary_
    assert report["macro avg"]["support"] == 5


def test_recommendations_exclude_input_and_respect_threshold(tmp_path):
    path = tmp_path / "movies.csv"
    pd.DataFrame({"title": ["Space", "Planet", "Sea"],
                  "overview": ["space planet journey", "planet space travel", "ocean water fish"]}).to_csv(path, index=False)
    frame = load_movies(path)
    _, matrix = build_movie_matrix(frame, min_df=1, max_df=1.0)
    results = recommend("space", frame, matrix)
    assert results[0][0] == "Planet"
    assert all(title != "Space" for title, _ in results)
    with pytest.raises(ValueError):
        recommend("unknown", frame, matrix)


def test_job_parser_handles_missing_fields():
    html = '<li class="o-listView__item"><a class="c-jobListView__titleLink">Python</a></li>'
    assert parse_job_cards(html) == [{"title": "Python", "company": "N/A", "location": "N/A"}]
