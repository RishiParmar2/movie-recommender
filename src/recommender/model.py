from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

PS = PorterStemmer()

def stem_text(text: str) -> str:
    """
    Apply Porter stemming to the words in a text string.

    Args:
        text: Input text containing multiple words.

    Returns:
        A string containing the stemmed words.
    """
    
    stemmed_words = []
    for word in text.split():
        stemmed_words.append(PS.stem(word))
        
    return " ".join(stemmed_words)

def build_model(
    movies: pd.DataFrame
) -> tuple[pd.DataFrame, CountVectorizer, np.ndarray, np.ndarray]:
    """
    Build the movie recommendation model using CountVectorizer
    and cosine similarity.

    Args:
        movies: Processed movie DataFrame containing title and tags.

    Returns:
        tuple:
            - Processed movie DataFrame.
            - Fitted CountVectorizer.
            - Vectors
            - Cosine similarity matrix.
    """

    movies = movies.copy()

    movies['title'] = movies['title'].apply(lambda x: x.lower())

    movies['tags'] = movies['tags'].apply(stem_text)

    vectorizer = CountVectorizer(
        max_features=7484,
        stop_words='english',
        min_df=2,
        max_df=0.95
    )

    vectors = vectorizer.fit_transform(movies['tags']).toarray()

    similarity = cosine_similarity(vectors)

    return movies, vectorizer, vectors, similarity

def recommend(
    movie: str,
    movies: pd.DataFrame,
    similarity: np.ndarray,
    top_n: int = 5 
) -> list[str]:
    """
    Recommend the Top N movies similar to the given movie.

    Args:
        movie: Title of the movie to search for.
        movies: Processed movie DataFrame.
        similarity: Cosine similarity matrix.
        top_n: Top N recommendation.

    Returns:
        List of recommended movie titles.
        Returns an empty list if the movie is not found.
    """

    movie = movie.lower()

    movie_positions = np.flatnonzero(
        movies['title'].eq(movie).to_numpy()
    )

    if len(movie_positions) == 0:
        return []

    movie_index = movie_positions[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:top_n+1]

    recommendations = []

    for i in movies_list:
        recommendations.append(movies.iloc[i[0]].title)

    return recommendations

def save_model(
    movies: pd.DataFrame,
    vectorizer: CountVectorizer,
    vectors: np.ndarray,
    similarity: np.ndarray
) -> None:
    """
    Save the processed movies, fitted vectorizer and similarity matrix.

    Args:
        movies: Processed movie DataFrame.
        vectorizer: Fitted CountVectorizer.
        vectors: For Unseen Movie.
        similarity: Cosine similarity matrix.
    """

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(movies, ARTIFACTS_DIR / "movies.pkl")
    joblib.dump(vectorizer, ARTIFACTS_DIR / "vectorizer.pkl")
    joblib.dump(vectors, ARTIFACTS_DIR / "vectors.pkl")
    joblib.dump(similarity, ARTIFACTS_DIR / "similarity.pkl")

def load_model() -> tuple[pd.DataFrame, CountVectorizer, np.ndarray, np.ndarray]:
    """
    Load the saved movies, fitted vectorizer and similarity matrix.

    Returns:
        Tuple containing the movies DataFrame, fitted vectorizer
        and cosine similarity matrix.

    Raises:
        FileNotFoundError: If any required artifact is missing.
    """

    movies_path = ARTIFACTS_DIR / "movies.pkl"
    vectorizer_path = ARTIFACTS_DIR / "vectorizer.pkl"
    vectors_path = ARTIFACTS_DIR / "vectors.pkl"
    similarity_path = ARTIFACTS_DIR / "similarity.pkl"

    if not movies_path.exists():
        raise FileNotFoundError(f"Movies artifact not found: {movies_path}")

    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer artifact not found: {vectorizer_path}")
    
    if not vectors_path.exists():
        raise FileNotFoundError(f"Vectorizer artifact not found: {vectors_path}")

    if not similarity_path.exists():
        raise FileNotFoundError(f"Similarity artifact not found: {similarity_path}")

    movies = joblib.load(movies_path)
    vectorizer = joblib.load(vectorizer_path)
    vectors = joblib.load(vectors_path)
    similarity = joblib.load(similarity_path)

    return movies, vectorizer, vectors, similarity

def build_tfidf_model(movies: pd.DataFrame) -> tuple[pd.DataFrame, TfidfVectorizer, object, np.ndarray]:
    """
    Build a movie recommendation model using TF-IDF
    and cosine similarity.
    """
    movies = movies.copy()
    movies['title'] = movies['title'].apply(lambda x: x.lower())
    movies['tags'] = movies['tags'].apply(stem_text)
    
    vectorizer = TfidfVectorizer(
        max_features=7484,
        stop_words='english',
        min_df=2,
        max_df=0.95
    )
    
    vectors = vectorizer.fit_transform(movies['tags'])
    
    similarity = cosine_similarity(vectors)
    
    return movies, vectorizer, vectors, similarity

if __name__ == "__main__":
    from recommender.preprocess import preprocess_data

    movies = preprocess_data()

    movies, vectorizer, vectors, similarity = build_tfidf_model(movies)

    print("TF-IDF training completed!")
    print("Movies:", len(movies))
    print("Vector shape:", vectors.shape)
    print("Similarity shape:", similarity.shape)