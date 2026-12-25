import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.model import (
    MODEL_TYPES,
    artifacts_are_current,
    find_movie_index,
    get_recommendation_indices,
    load_model,
    load_movies,
    recommend_by_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_SIZE = 50
SAMPLE_SEED = 42
TOP_N = 10

MANUAL_TEST_MOVIES = [
    "Avatar",
    "The Dark Knight",
    "Titanic",
    "Iron Man",
    "The Avengers",
]


def calculate_genre_overlap(
    original_genres: list[str],
    recommended_genres: list[str]
) -> bool:
    """
    Check whether two movies share at least one genre.
    """

    original = set(original_genres)
    recommended = set(recommended_genres)

    return bool(original.intersection(recommended))


def calculate_director_overlap(
    original_directors: list[str],
    recommended_directors: list[str]
) -> bool:
    """
    Check whether two movies share at least one director.
    """

    original = set(original_directors)
    recommended = set(recommended_directors)

    return bool(original.intersection(recommended))


def make_sample_indices(
    catalog_size: int,
    size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED
) -> np.ndarray:
    """Pick the same random movies every time (same seed = same sample)."""

    rng = np.random.default_rng(seed)

    return rng.choice(catalog_size, size=size, replace=False)


def calculate_relevance_metrics(
    movies: pd.DataFrame,
    query_indices: np.ndarray,
    recommended_indices: np.ndarray
) -> tuple[float, float]:
    """
    Measure how often recommendations share a genre / a director
    with the original movie.

    Args:
        movies: Processed movie DataFrame.
        query_indices: Row numbers of the original movies.
        recommended_indices: Array (len(query_indices), top_n) of row numbers.

    Returns:
        Tuple of (genre overlap rate %, same-director hit rate %).
        Each recommendation slot counts once.
    """

    genres = movies["genres"].tolist()
    directors = movies["director"].tolist()

    total_slots = 0
    genre_hits = 0
    director_hits = 0

    for query, recommended_row in zip(query_indices, recommended_indices):
        for recommended in recommended_row:
            total_slots += 1

            if calculate_genre_overlap(genres[query], genres[recommended]):
                genre_hits += 1

            if calculate_director_overlap(directors[query], directors[recommended]):
                director_hits += 1

    if total_slots == 0:
        return 0.0, 0.0

    return (
        genre_hits / total_slots * 100,
        director_hits / total_slots * 100,
    )


def calculate_recommendation_diversity(recommended_indices: np.ndarray) -> float:
    """
    Unique recommended movies as a percentage of all recommendation slots.

    100% means no movie was recommended twice.
    """

    total_slots = recommended_indices.size

    if total_slots == 0:
        return 0.0

    return len(np.unique(recommended_indices)) / total_slots * 100


def calculate_catalog_coverage(
    recommended_indices: np.ndarray,
    catalog_size: int
) -> float:
    """
    Unique recommended movies as a percentage of the whole catalogue.

    Only meaningful when recommendations were made for many movies
    (ideally all of them). With a small sample it is capped at
    sample_size * top_n / catalog_size.
    """

    return len(np.unique(recommended_indices)) / catalog_size * 100


def random_recommendation_indices(
    catalog_size: int,
    query_indices: np.ndarray,
    top_n: int = TOP_N,
    seed: int = SAMPLE_SEED
) -> np.ndarray:
    """
    Random recommendations, used as a baseline to compare real models against.
    """

    rng = np.random.default_rng(seed)
    all_rows = np.arange(catalog_size)

    result = []

    for query in query_indices:
        candidates = np.delete(all_rows, query)
        result.append(rng.choice(candidates, size=top_n, replace=False))

    return np.array(result)


def evaluate_recommendations(
    movies: pd.DataFrame,
    query_indices: np.ndarray,
    recommended_indices: np.ndarray
) -> dict:
    """
    Calculate all proxy metrics for one set of recommendations.

    These are proxy metrics, not user satisfaction. Genres and director
    are also part of the model input, so they are sanity checks only.
    """

    genre_rate, director_rate = calculate_relevance_metrics(
        movies, query_indices, recommended_indices
    )

    return {
        "genre_overlap_rate": genre_rate,
        "same_director_rate": director_rate,
        "unique_recommendation_rate": calculate_recommendation_diversity(
            recommended_indices
        ),
        "catalog_coverage": calculate_catalog_coverage(
            recommended_indices, len(movies)
        ),
    }


def compare_recommendations(
    movie_titles: list[str],
    movies: pd.DataFrame,
    models: dict[str, object],
    top_n: int = 5
) -> dict[str, dict[str, list[str]]]:
    """
    Get the top N recommendations of every model for each test movie.

    Returns:
        {movie title: {model name: [recommended titles]}}
    """

    comparison = {}

    for title in movie_titles:
        index = find_movie_index(title, movies)

        if index is None:
            print(f"Warning: '{title}' not found in the catalogue.")
            continue

        comparison[title] = {}

        for model_name, vectors in models.items():
            rows = recommend_by_index(index, vectors, top_n)
            comparison[title][model_name] = movies["title"].iloc[rows].tolist()

    return comparison


def comparison_to_markdown(comparison: dict[str, dict[str, list[str]]]) -> str:
    """Turn the manual comparison into a readable Markdown text."""

    lines = ["# Manual recommendation comparison", ""]

    for title, per_model in comparison.items():
        lines.append(f"## {title}")
        lines.append("")

        for model_name, recommendations in per_model.items():
            lines.append(f"**{model_name}**")
            lines.extend(f"- {name}" for name in recommendations)
            lines.append("")

    return "\n".join(lines)


def load_available_models(movies: pd.DataFrame) -> dict[str, object]:
    """Load every trained model whose artifacts match the movies table."""

    models = {}

    for model_type in MODEL_TYPES:
        if artifacts_are_current(movies, model_type):
            vectors, _ = load_model(movies, model_type)
            models[model_type] = vectors
        else:
            print(f"Skipping '{model_type}': no up-to-date artifacts found.")

    return models


def run_evaluation(output_dir: Path) -> None:
    """
    Evaluate every available model and save the results.

    Two protocols are used:
      - sample: 50 fixed random movies (same sample for every model).
      - full: every movie in the catalogue.
    A random-recommendation baseline is evaluated the same way.
    """

    movies = load_movies()
    models = load_available_models(movies)

    if not models:
        raise SystemExit("No trained models found. Run: python -m recommender.train")

    catalog_size = len(movies)
    sample_indices = make_sample_indices(catalog_size)
    full_indices = np.arange(catalog_size)

    protocols = {
        "sample_50": sample_indices,
        "full_catalog": full_indices,
    }

    rows = []

    for protocol, query_indices in protocols.items():
        baseline = random_recommendation_indices(catalog_size, query_indices, TOP_N)
        rows.append({
            "protocol": protocol,
            "model": "random_baseline",
            **evaluate_recommendations(movies, query_indices, baseline),
        })

        for model_name, vectors in models.items():
            recommended = get_recommendation_indices(vectors, query_indices, TOP_N)
            rows.append({
                "protocol": protocol,
                "model": model_name,
                **evaluate_recommendations(movies, query_indices, recommended),
            })

    results = pd.DataFrame(rows)

    # Small samples cannot measure coverage (capped), so leave it blank there.
    results.loc[results["protocol"] == "sample_50", "catalog_coverage"] = np.nan

    # On the full catalogue "unique rate" is just coverage divided by top_n.
    results.loc[results["protocol"] == "full_catalog", "unique_recommendation_rate"] = np.nan

    results = results.round(2)

    print("\n======== Evaluation results (proxy metrics) ========")
    print(f"Top-{TOP_N} recommendations. Sample: {SAMPLE_SIZE} movies, seed {SAMPLE_SEED}.\n")
    print(results.to_string(index=False))

    comparison = compare_recommendations(MANUAL_TEST_MOVIES, movies, models)

    for title, per_model in comparison.items():
        print(f"\nMovie: {title}")
        for model_name, recommendations in per_model.items():
            print(f"  {model_name}: {recommendations}")

    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "evaluation_results.csv", index=False)
    (output_dir / "manual_comparison.md").write_text(
        comparison_to_markdown(comparison), encoding="utf-8"
    )

    print(f"\nSaved results to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the movie recommenders.")

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Folder for the results files (default: <project>/results).",
    )

    args = parser.parse_args()

    run_evaluation(args.output_dir)


if __name__ == "__main__":
    main()