import argparse

from recommender.model import (
    MODEL_TYPES,
    artifacts_are_current,
    build_model,
    save_model,
    save_movies,
)
from recommender.preprocess import preprocess_data


def train(model_types: list[str], force: bool = False) -> None:
    """
    Preprocess the data, then build and save the chosen models.

    Models whose saved artifacts are already up to date are skipped,
    unless force is True. (MiniLM embeddings are slow to create, so
    this avoids regenerating them for no reason.)

    Args:
        model_types: Any of "count", "tfidf", "minilm".
        force: Rebuild even if saved artifacts look current.
    """

    print("Loading and preprocessing data...")
    movies = preprocess_data()
    save_movies(movies)
    print("Movies:", len(movies))

    for model_type in model_types:
        print(f"\n[{model_type}]")

        if not force and artifacts_are_current(movies, model_type):
            print("Saved artifacts are up to date. Skipping (use --force to rebuild).")
            continue

        print("Building model...")
        vectors, vectorizer = build_model(movies, model_type)

        save_model(movies, vectors, vectorizer, model_type)

        print("Saved. Vector shape:", vectors.shape)

    print("\nTraining finished.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the movie recommenders.")

    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_TYPES,
        default=["count", "tfidf"],
        help="Which models to build (default: count tfidf).",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if saved artifacts are up to date.",
    )

    args = parser.parse_args()

    train(args.models, args.force)


if __name__ == "__main__":
    main()