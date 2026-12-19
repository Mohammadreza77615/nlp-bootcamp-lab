"""Command-line entry point for the three notebook exercises."""

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="NLP bootcamp exercises")
    commands = parser.add_subparsers(dest="command", required=True)
    movies = commands.add_parser("movies", help="Find similar movies by overview")
    movies.add_argument("csv")
    movies.add_argument("title")
    movies.add_argument("--top-k", type=int, default=5)
    train = commands.add_parser("train", help="Train on a body/subgroup news CSV")
    train.add_argument("csv")
    train.add_argument("--output", default="artifacts/news-classifier.joblib")
    train.add_argument("--jobs", type=int, default=1)
    scrape = commands.add_parser("scrape", help="Collect job listings using Selenium and Chrome")
    scrape.add_argument("--query", default="برنامه نویس پایتون")
    scrape.add_argument("--pages", type=int, default=10)
    scrape.add_argument("--output", default="job_listings.csv")
    args = parser.parse_args()
    if args.command == "movies":
        from nlp_lab.movies import build_movie_matrix, load_movies, recommend
        frame = load_movies(args.csv)
        _, matrix = build_movie_matrix(frame)
        for title, score in recommend(args.title, frame, matrix, args.top_k):
            print(f"{title}: {score:.4f}")
    elif args.command == "train":
        from nlp_lab.classifier import load_news, save_classifier, train_and_evaluate
        search, report = train_and_evaluate(load_news(args.csv), n_jobs=args.jobs)
        save_classifier(search, args.output)
        print(json.dumps({"best_cv_macro_f1": search.best_score_, "test_report": report}, ensure_ascii=True, indent=2))
        print(f"Model saved to: {args.output}")
    else:
        from nlp_lab.jobs import ScraperConfig, save_jobs, scrape_jobs
        records = scrape_jobs(ScraperConfig(search_query=args.query, max_pages=args.pages))
        save_jobs(records, args.output)
        print(f"Saved {len(records)} listings to {args.output}")


if __name__ == "__main__":
    main()
