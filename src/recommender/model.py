import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from recommender.preprocess import normalize_title

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The three recommendation approaches used in this project.
MODEL_TYPES = ("count", "tfidf", "minilm")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

VECTORIZER_SETTINGS = {
    "max_features": 7484,
    "stop_words": "english",
    "min_df": 2,
    "max_df": 0.95,
}

# Vectors are sparse for count/tfidf and a normal array for embeddings.
Vectors = Union[csr_matrix, np.ndarray]

PS = PorterStemmer()


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def get_artifacts_dir() -> Path:
    """
    Return the folder where trained artifacts are stored.

    By default this is <project>/artifacts. Set the environment variable
    RECOMMENDER_ARTIFACTS_DIR to use another folder (for example Google Drive
    in Colab, so artifacts survive a runtime reset).
    """

    custom_dir = os.environ.get("RECOMMENDER_ARTIFACTS_DIR")

    if custom_dir:
        return Path(custom_dir)

    return PROJECT_ROOT / "artifacts"


def _check_model_type(model_type: str) -> None:
    """Raise ValueError if model_type is not supported."""

    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Choose from {MODEL_TYPES}."
        )


# ---------------------------------------------------------------------------
# Text preparation
# ---------------------------------------------------------------------------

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


def prepare_text(text: str, model_type: str) -> str:
    """
    Prepare one text the way the given model expects.

    CountVectorizer and TF-IDF use stemmed tags. MiniLM uses the text as is.
    Any new (unseen) movie must go through this same function.
    """

    _check_model_type(model_type)

    if model_type in ("count", "tfidf"):
        return stem_text(text)

    return text


def _source_column(model_type: str) -> str:
    """Name of the movies column each model is built from."""

    return "embed_text" if model_type == "minilm" else "tags"


def get_model_texts(movies: pd.DataFrame, model_type: str) -> list[str]:
    """Return the prepared text of every movie for the given model."""

    column = _source_column(model_type)

    return [prepare_text(text, model_type) for text in movies[column]]


# ---------------------------------------------------------------------------
# Building models
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_encoder():
    """
    Load the MiniLM sentence-transformer once and reuse it.

    The import is inside the function so CountVectorizer and TF-IDF work
    even when sentence-transformers is not installed.
    """

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def encode_with_minilm(
    texts: list[str],
    batch_size: int = 64,
    show_progress_bar: bool = False
) -> np.ndarray:
    """
    Convert texts into normalised MiniLM embeddings (float32).

    Because the vectors are normalised, cosine similarity equals the dot product.
    """

    encoder = load_encoder()

    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.astype("float32")


def build_model(
    movies: pd.DataFrame,
    model_type: str = "count"
) -> tuple[Vectors, Union[CountVectorizer, TfidfVectorizer, None]]:
    """
    Build the vectors for one recommendation model.

    Args:
        movies: Processed movie DataFrame (from preprocess_data).
        model_type: "count", "tfidf" or "minilm".

    Returns:
        tuple:
            - Vectors (one row per movie, same order as movies).
            - Fitted vectorizer (None for minilm).
    """

    _check_model_type(model_type)

    texts = get_model_texts(movies, model_type)

    if model_type == "count":
        vectorizer = CountVectorizer(**VECTORIZER_SETTINGS)
        return vectorizer.fit_transform(texts), vectorizer

    if model_type == "tfidf":
        vectorizer = TfidfVectorizer(**VECTORIZER_SETTINGS)
        return vectorizer.fit_transform(texts), vectorizer

    return encode_with_minilm(texts, show_progress_bar=True), None


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------

def _source_hash(movies: pd.DataFrame, model_type: str) -> str:
    """
    Fingerprint of the data and settings a model is built from.

    It changes when the movie text or the model settings change, so we can
    detect artifacts that are out of date.
    """

    if model_type == "minilm":
        settings = EMBEDDING_MODEL_NAME
    else:
        settings = json.dumps(VECTORIZER_SETTINGS, sort_keys=True)

    text = "\n".join(movies[_source_column(model_type)])

    return hashlib.sha1((settings + "\n" + text).encode("utf-8")).hexdigest()


def save_movies(movies: pd.DataFrame) -> None:
    """Save the processed movies table (shared by all models)."""

    artifacts_dir = get_artifacts_dir()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(movies, artifacts_dir / "movies.pkl")


def load_movies() -> pd.DataFrame:
    """
    Load the processed movies table.

    Raises:
        FileNotFoundError: If it has not been saved yet.
    """

    movies_path = get_artifacts_dir() / "movies.pkl"

    if not movies_path.exists():
        raise FileNotFoundError(
            f"Movies artifact not found: {movies_path}. "
            "Run: python -m recommender.train"
        )

    return joblib.load(movies_path)


def save_model(
    movies: pd.DataFrame,
    vectors: Vectors,
    vectorizer: Union[CountVectorizer, TfidfVectorizer, None],
    model_type: str
) -> None:
    """
    Save the vectors (and vectorizer) of one model.

    The big similarity matrix is NOT saved. It can be computed from the
    vectors in a fraction of a second.

    Args:
        movies: The movies table the vectors were built from.
        vectors: Sparse matrix (count/tfidf) or float32 array (minilm).
        vectorizer: Fitted vectorizer, or None for minilm.
        model_type: "count", "tfidf" or "minilm".
    """

    _check_model_type(model_type)

    model_dir = get_artifacts_dir() / model_type
    model_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "minilm":
        np.save(model_dir / "vectors.npy", vectors)
    else:
        save_npz(model_dir / "vectors.npz", vectors)
        joblib.dump(vectorizer, model_dir / "vectorizer.pkl")

    meta = {
        "model_type": model_type,
        "n_movies": int(vectors.shape[0]),
        "source_hash": _source_hash(movies, model_type),
    }

    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def artifacts_are_current(movies: pd.DataFrame, model_type: str) -> bool:
    """
    Check that saved artifacts exist and match the given movies table.

    Returns False when they are missing or out of date.
    """

    _check_model_type(model_type)

    meta_path = get_artifacts_dir() / model_type / "meta.json"

    if not meta_path.exists():
        return False

    meta = json.loads(meta_path.read_text())

    return (
        meta.get("n_movies") == len(movies)
        and meta.get("source_hash") == _source_hash(movies, model_type)
    )


def load_model(
    movies: pd.DataFrame,
    model_type: str
) -> tuple[Vectors, Union[CountVectorizer, TfidfVectorizer, None]]:
    """
    Load the saved vectors (and vectorizer) of one model.

    Args:
        movies: The movies table to use with these vectors. It is checked
            so the vectors always match the movies' order.
        model_type: "count", "tfidf" or "minilm".

    Raises:
        FileNotFoundError: If the artifacts are missing.
        ValueError: If the artifacts are out of date for these movies.
    """

    _check_model_type(model_type)

    model_dir = get_artifacts_dir() / model_type

    if not (model_dir / "meta.json").exists():
        raise FileNotFoundError(
            f"No saved '{model_type}' model in {model_dir}. "
            f"Run: python -m recommender.train --models {model_type}"
        )

    if not artifacts_are_current(movies, model_type):
        raise ValueError(
            f"Saved '{model_type}' artifacts do not match the movies data. "
            f"Retrain with: python -m recommender.train --models {model_type} --force"
        )

    if model_type == "minilm":
        return np.load(model_dir / "vectors.npy"), None

    vectors = load_npz(model_dir / "vectors.npz")
    vectorizer = joblib.load(model_dir / "vectorizer.pkl")

    return vectors, vectorizer


# ---------------------------------------------------------------------------
# Recommending
# ---------------------------------------------------------------------------

def find_movie_index(
    title: str,
    movies: pd.DataFrame,
    year: Union[int, None] = None
) -> Union[int, None]:
    """
    Find the row number of a movie by title (case-insensitive).

    Some titles exist twice (for example "Batman"). Pass year to choose one.
    Without a year, the first match is used.

    Returns:
        Row position, or None if the movie is not found.
    """

    mask = movies["title_key"].eq(normalize_title(title))

    if year is not None:
        mask = mask & movies["year"].eq(year).fillna(False).astype(bool)

    positions = np.flatnonzero(mask.to_numpy())

    if len(positions) == 0:
        return None

    return int(positions[0])


def similarity_scores(query_vector: Vectors, vectors: Vectors) -> np.ndarray:
    """
    Cosine similarity between ONE query vector (1 row) and all movies.

    Returns:
        1-D array with one score per movie.
    """

    return cosine_similarity(query_vector, vectors).ravel()


def get_recommendation_indices(
    vectors: Vectors,
    query_indices: np.ndarray,
    top_n: int = 10,
    chunk_size: int = 500
) -> np.ndarray:
    """
    Find the top N most similar movies for many movies at once.

    A movie is never recommended to itself. Ties are broken by row order,
    so results are always the same.

    Args:
        vectors: Vectors of all movies.
        query_indices: Row numbers of the movies to find recommendations for.
        top_n: Number of recommendations per movie.
        chunk_size: How many movies to process at a time (limits memory).

    Returns:
        Array of shape (len(query_indices), top_n) with movie row numbers.
    """

    query_indices = np.asarray(query_indices, dtype=int)
    result = np.empty((len(query_indices), top_n), dtype=int)

    for start in range(0, len(query_indices), chunk_size):
        chunk = query_indices[start:start + chunk_size]

        scores = cosine_similarity(vectors[chunk], vectors)
        scores[np.arange(len(chunk)), chunk] = -np.inf

        order = np.argsort(-scores, axis=1, kind="stable")

        result[start:start + len(chunk)] = order[:, :top_n]

    return result


def recommend_by_index(
    index: int,
    vectors: Vectors,
    top_n: int = 5
) -> list[int]:
    """Return the row numbers of the top N movies similar to one movie."""

    return get_recommendation_indices(vectors, [index], top_n)[0].tolist()


def recommend(
    movie: str,
    movies: pd.DataFrame,
    vectors: Vectors,
    top_n: int = 5,
    year: Union[int, None] = None
) -> list[str]:
    """
    Recommend the Top N movies similar to the given movie.

    Args:
        movie: Title of the movie to search for (any capitalisation).
        movies: Processed movie DataFrame.
        vectors: Vectors of all movies (same order as movies).
        top_n: Number of recommendations.
        year: Optional release year, to choose between movies with the same title.

    Returns:
        List of recommended movie titles (original capitalisation).
        Returns an empty list if the movie is not found.
    """

    index = find_movie_index(movie, movies, year)

    if index is None:
        return []

    recommended_rows = recommend_by_index(index, vectors, top_n)

    return movies["title"].iloc[recommended_rows].tolist()