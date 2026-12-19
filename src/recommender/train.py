from recommender.preprocess import preprocess_data
from recommender.model import (
    build_model, 
    save_model, 
    build_tfidf_model, 
    save_tfidf_model
)


def train() -> None:
    """Preprocess movie data, train both recommendation model, 
    and save their artifacts.
    """

    print("Loading and preprocessing data...")
    movies = preprocess_data()

    # CountVectorizer Model
    print("\nTraining CountVectorizer model...")
    count_movies, count_vectorizer, count_vectors, count_similarity = (
        build_model(movies)
    )

    print("Saving model artifacts...")
    save_model(count_movies, count_vectorizer, count_vectors, count_similarity)
    
    # TF-IDF Model
    print("\nTraining TF-IDF model...")

    tfidf_movies, tfidf_vectorizer, tfidf_vectors, tfidf_similarity = (
        build_tfidf_model(movies)
    )

    save_tfidf_model(
        tfidf_movies,
        tfidf_vectorizer,
        tfidf_vectors,
        tfidf_similarity
    )

    print("\nBoth models trained and saved successfully!")

    print("\nCountVectorizer:")
    print("Vector shape:", count_vectors.shape)
    print("Similarity shape:", count_similarity.shape)

    print("\nTF-IDF:")
    print("Vector shape:", tfidf_vectors.shape)
    print("Similarity shape:", tfidf_similarity.shape)


if __name__ == "__main__":
    train()
