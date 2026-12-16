import numpy as np
import pandas as pd

from recommender.model import load_model, recommend

def calculate_genre_overlap(original_genres: list[str], recommended_genres: list[str]) -> bool:
    """
    Check whether two movies share at least one genre.
    """
    
    original = set(original_genres)
    recommended = set(recommended_genres)
    
    common_genres = original.intersection(recommended)
    
    if common_genres:
        return True
    else:
        return False
    
def calculate_director_overlap(
    original_directors: list[str],
    recommended_directors: list[str]
) -> bool:
    """
    Check whether two movies share at least one director.
    """

    original = set(original_directors)
    recommended = set(recommended_directors)

    common_directors = original.intersection(recommended)

    return bool(common_directors)


def evaluate_model(
    movies: pd.DataFrame,
    similarity: np.ndarray,
    sample_size: int = 50,
    top_n: int = 10
) -> tuple[float, float]:
    """
    Evaluate the recommendation model using genre overlap.

    Randomly selects movies, generates recommendations
    and calculates the percentage of recommendations
    sharing at least one genre with their original movie.
    """

    if sample_size > len(movies):
        raise ValueError("Sample size cannot exceed the number of movies.")

    rng = np.random.default_rng(42)

    sample_indices = rng.choice(
        len(movies),
        size=sample_size,
        replace=False
    )

    total_recommendations = 0
    matching_recommendations = 0
    total_director_recommendations = 0
    matching_director_recommendations = 0

    for i in sample_indices:

        original_movie = movies.iloc[i]
        original_genres = original_movie["genres"]

        recommended_titles = recommend(
            original_movie["title"],
            movies,
            similarity,
            top_n=top_n
        )

        for title in recommended_titles:

            recommended_movie = movies[movies["title"] == title]

            if recommended_movie.empty:
                continue

            recommended_genres = recommended_movie.iloc[0]["genres"]
            
            original_directors = original_movie["director"]
            recommended_directors = recommended_movie.iloc[0]["director"]

            total_director_recommendations += 1

            if calculate_director_overlap(original_directors, recommended_directors):
                matching_director_recommendations += 1

            total_recommendations += 1

            if calculate_genre_overlap(original_genres, recommended_genres):
                matching_recommendations += 1

    if total_recommendations == 0:
        return 0.0

    overlap_percentage = (
        matching_recommendations / total_recommendations
    ) * 100
    
    director_overlap_percentage = (
        matching_director_recommendations / total_director_recommendations
    ) * 100 if total_director_recommendations else 0.0

    return overlap_percentage, director_overlap_percentage

if __name__ == "__main__":
    movies, vectorizer, vectors, similarity = load_model()
    
    print("\nEvaluating recommendation model...")

    genre_score, director_score = evaluate_model(
        movies,
        similarity,
        sample_size=50,
        top_n=10
    )

    print(f"Genre Overlap Rate: {genre_score:.2f}%")
    print(f"Same-Director Hit Rate: {director_score:.2f}%")
    
    