from recommender.preprocess import preprocess_data
from recommender.model import build_model, save_model


def train() -> None:
    """Preprocess movie data, train the model, and save artifacts."""

    print("Loading and preprocessing data...")
    movies = preprocess_data()

    print("Building model...")
    movies, vectorizer, vectors, similarity = build_model(movies)

    print("Saving model artifacts...")
    save_model(movies, vectorizer, vectors, similarity)

    print("\nTraining completed successfully!")
    print(f"Movies processed: {len(movies)}")
    print(f"Vector shape: {vectors.shape}")
    print(f"Similarity matrix shape: {similarity.shape}")


if __name__ == "__main__":
    train()
