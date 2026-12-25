import numpy as np
import pandas as pd

from recommender.model import (
    load_model,
    load_tfidf_model,
    recommend
)

def calculate_genre_overlap(original_genres: list[str], recommended_genres: list[str]) -> bool:
    """
    Check whether two movies share at least one genre.
    """
    
    original = set(original_genres)
    recommended = set(recommended_genres)
    
    common_genres = original.intersection(recommended)
    
    return bool(common_genres)
    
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
    sample_indices: np.ndarray,
    top_n: int = 10
) -> tuple[float, float]:
    """
    Evaluate a recommendation model using genre and director overlap.

    Args:
        movies: Processed movie DataFrame.
        similarity: Cosine similarity matrix.
        sample_indices: Indices of movies used for evaluation.
        top_n: Number of recommendations per movie.

    Returns:
        Tuple containing genre overlap percentage
        and same-director hit rate.
    """

    total_recommendations = 0
    matching_recommendations = 0

    total_director_recommendations = 0
    matching_director_recommendations = 0

    for i in sample_indices:

        original_movie = movies.iloc[i]

        original_genres = original_movie["genres"]
        original_directors = original_movie["director"]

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

            recommended_movie = recommended_movie.iloc[0]

            recommended_genres = recommended_movie["genres"]
            recommended_directors = recommended_movie["director"]

            total_recommendations += 1
            total_director_recommendations += 1

            if calculate_genre_overlap(
                original_genres,
                recommended_genres
            ):
                matching_recommendations += 1

            if calculate_director_overlap(
                original_directors,
                recommended_directors
            ):
                matching_director_recommendations += 1

    if total_recommendations == 0:
        return 0.0, 0.0

    genre_percentage = (
        matching_recommendations / total_recommendations
    ) * 100

    director_percentage = (
        matching_director_recommendations / total_director_recommendations
    ) * 100

    return genre_percentage, director_percentage

def compare_recommendations(
    movie_title: str,
    count_movies: pd.DataFrame,
    count_similarity: np.ndarray,
    tfidf_movies: pd.DataFrame,
    tfidf_similarity: np.ndarray,
    top_n: int = 5
) -> None:
    """
    Compare recommendations from CountVectorizer and TF-IDF.
    """

    count_recommendations = recommend(
        movie_title,
        count_movies,
        count_similarity,
        top_n
    )

    tfidf_recommendations = recommend(
        movie_title,
        tfidf_movies,
        tfidf_similarity,
        top_n
    )

    print(f"\nMovie: {movie_title}")

    print("\nCountVectorizer Recommendations:")
    for movie in count_recommendations:
        print("-", movie)

    print("\nTF-IDF Recommendations:")
    for movie in tfidf_recommendations:
        print("-", movie)

    common = set(count_recommendations).intersection(tfidf_recommendations)

    print(f"\nCommon recommendations: {len(common)}/{top_n}")

def calculate_recommendation_diveristy(
    movies: pd.DataFrame,
    similarities: np.ndarray,
    sample_indices: np.ndarray,
    top_n: int = 10
) -> float:
    """
    calculate recommendation diversity as the percentage
    of unique recommended movies.
    """
    recommended_movies = set()
    for i in sample_indices:
        movie_title = movies.iloc[i]['title']
        recommendations = recommend(
            movie_title,
            movies,
            similarities,
            top_n = top_n
        )
        
        recommended_movies.update(recommendations)
        
    total_unq_movies = len(recommended_movies)
        
    total_possible_recommendations = len(sample_indices) * top_n

    diversity = (
        total_unq_movies / total_possible_recommendations
    ) * 100

    return diversity
    

if __name__ == "__main__":
    
    # Load CountVectorizer model
    count_movies, _, _, count_similarity = load_model()
    
    # Load TF-IDF model
    tfidf_movies, _, _, tfidf_similarity = load_tfidf_model()
    
    # Ensuring both models contain movies in the sameee order
    if not count_movies['title'].equals(tfidf_movies['title']):
        raise ValueError("Movie order differs between the two models.")
    
    # Generate one common evaluation sample
    rng = np.random.default_rng(42)
    
    sample_indices = rng.choice(
        len(count_movies),
        size = 50,
        replace = False
    )
    
    print("\nEvaluating CountVectorizer model...")

    count_genre_score, count_director_score = evaluate_model(
        count_movies,
        count_similarity,
        sample_indices,
        top_n=10
    )
    
    print("\nEvaluating TF-IDF model...")
    
    tfidf_genre_score, tfidf_director_score = evaluate_model(
            tfidf_movies,
            tfidf_similarity,
            sample_indices,
            top_n=10
    )
    
    print("\n======== Model Comparison =========\n")
    
    print("CountVectorizer:")
    print(f"Genre Overlap rate: {count_genre_score:.2f}")
    print(f"Same-Director Hit rate: {count_director_score:.2f}")

    print("TF-IDF:")
    print(f"Genre Overlap rate: {tfidf_genre_score:.2f}")
    print(f"Same-Director Hit rate: {tfidf_director_score:.2f}")
    
    compare_recommendations(
        "Avatar",
        count_movies,
        count_similarity,
        tfidf_movies,
        tfidf_similarity,
        top_n=5
    )
    
    count_diversity = calculate_recommendation_diveristy(
        count_movies, 
        count_similarity,
        sample_indices
    )
    
    tfidf_diversity = calculate_recommendation_diveristy(
            tfidf_movies, 
            tfidf_similarity,
            sample_indices
    )
    print("\nRecommendation Diversity:")
    print(f"CountVectorizer: {count_diversity:.2f}%")
    print(f"TF-IDF: {tfidf_diversity:.2f}%")