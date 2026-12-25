import ast
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Columns that must exist for a movie to be usable (rows missing them are dropped).
TEXT_COLUMNS = ["overview", "genres", "keywords", "cast", "crew"]


def get_raw_data_dir() -> Path:
    """
    Return the folder that contains the raw CSV files.

    By default this is <project>/data/raw. Set the environment variable
    RECOMMENDER_DATA_DIR to use another folder (for example in Google Colab).
    """

    custom_dir = os.environ.get("RECOMMENDER_DATA_DIR")

    if custom_dir:
        return Path(custom_dir)

    return PROJECT_ROOT / "data" / "raw"


def normalize_title(title: str) -> str:
    """
    Convert a title into a lookup key: lowercase with single spaces.

    Used for searching only. The original title is kept for display.
    """

    return " ".join(title.casefold().split())


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load movie and credits datasets from the raw data directory.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            Movies DataFrame and Credits DataFrame.

    Raises:
        FileNotFoundError: If either dataset file is missing.
    """

    raw_dir = get_raw_data_dir()

    movies_path = raw_dir / "tmdb_5000_movies.csv"
    credits_path = raw_dir / "tmdb_5000_credits.csv"

    if not movies_path.exists():
        raise FileNotFoundError(f"File {movies_path} Not Found at load_data()")

    if not credits_path.exists():
        raise FileNotFoundError(f"File {credits_path} Not Found at load_data()")

    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    return movies, credits


def merge_data(
    movies: pd.DataFrame,
    credits: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge movie and credits datasets using their respective IDs.

    Args:
        movies: Movie dataset containing the 'id' column.
        credits: Credits dataset containing the 'movie_id' column.

    Returns:
        Merged movie and credits DataFrame.
    """

    merged_df = movies.merge(
        credits,
        left_on="id",
        right_on="movie_id",
        how="inner"
    )

    merged_df = merged_df.rename(columns={'title_x': 'title'})

    merged_df = merged_df.drop(columns=['id'])

    return merged_df


def select_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select required columns and remove rows with missing text information.

    Only the columns used to build the model text must be complete.
    Extra columns (release date, rating...) may be missing.

    Args:
        df: Merged movie dataset.

    Returns:
        Cleaned DataFrame containing selected columns.
    """

    required = [
        'movie_id',
        'title',
        'overview',
        'genres',
        'keywords',
        'cast',
        'crew',
        'release_date',
        'vote_average',
        'vote_count',
        'popularity'
    ]

    df = df[required].copy()
    df = df.dropna(subset=['movie_id', 'title'] + TEXT_COLUMNS)

    return df.reset_index(drop=True)


def _clean_name(name: str, keep_spaces: bool) -> str:
    """Remove spaces from a name unless keep_spaces is True."""

    if keep_spaces:
        return name

    return name.replace(" ", "")


def parse_names(obj: str, keep_spaces: bool = False) -> list[str]:
    """
    Extract names from a string containing a list of dictionaries.

    Args:
        obj: String representation of a list of dictionaries.
        keep_spaces: Keep spaces inside names ("Science Fiction").
            By default spaces are removed ("ScienceFiction") for the
            CountVectorizer / TF-IDF tags.

    Returns:
        List of extracted names.
    """

    names = []

    for item in ast.literal_eval(obj):
        names.append(_clean_name(item['name'], keep_spaces))

    return names


def parse_cast(obj: str, keep_spaces: bool = False) -> list[str]:
    """
    Extract the first three cast members from movie credits.

    Args:
        obj: String representation of cast dictionaries.
        keep_spaces: Keep spaces inside names.

    Returns:
        List containing the first three cast member names.
    """

    cast_data = ast.literal_eval(obj)

    cast_names = []

    for member in cast_data[:3]:
        cast_names.append(_clean_name(member['name'], keep_spaces))

    return cast_names


def parse_director(obj: str, keep_spaces: bool = False) -> list[str]:
    """
    Extract director names from movie crew information.

    Args:
        obj: String representation of crew dictionaries.
        keep_spaces: Keep spaces inside names.

    Returns:
        List containing director names.
    """

    crew_data = ast.literal_eval(obj)

    directors = []

    for member in crew_data:
        if member['job'] == "Director":
            directors.append(_clean_name(member['name'], keep_spaces))

    return directors


def parse_overview(overview: str) -> list[str]:
    """
    Split movie overview text into individual words.

    Args:
        overview: Movie description.

    Returns:
        List of words from the overview.
    """

    return overview.split()


def create_tags(movies: pd.DataFrame) -> pd.DataFrame:
    """
    Combine movie overview, genres, keywords, cast and crew
    into a single tags column.

    Args:
        movies: DataFrame containing the processed movie features.

    Returns:
        DataFrame with the newly created tags column.
    """

    movies = movies.copy()

    movies['tags'] = (
        movies['overview']
        + movies['genres']
        + movies['keywords']
        + movies['cast']
        + movies['crew']
    )

    return movies


def create_embedding_text(
    overview: str,
    genres: list[str],
    keywords: list[str],
    cast: list[str],
    directors: list[str]
) -> str:
    """
    Build a natural-language description for sentence embeddings.

    It uses the same information as the tags column (no title), but with
    normal spaces and labels, because language models read normal text
    better than glued words like "SamWorthington".

    Returns:
        A single text string describing the movie.
    """

    parts = [overview.strip()]

    if genres:
        parts.append("Genres: " + ", ".join(genres) + ".")

    if keywords:
        parts.append("Keywords: " + ", ".join(keywords) + ".")

    if cast:
        parts.append("Cast: " + ", ".join(cast) + ".")

    if directors:
        parts.append("Director: " + ", ".join(directors) + ".")

    return " ".join(parts)


def prepare_final_data(movies: pd.DataFrame) -> pd.DataFrame:
    """
    Select the final columns and convert tags into a single string.

    Args:
        movies: Processed movie DataFrame.

    Returns:
        Final DataFrame. 'title' keeps its original capitalisation;
        'title_key' is the lowercase version used for searching.
    """

    df = movies[[
        'movie_id',
        'title',
        'release_date',
        'vote_average',
        'vote_count',
        'popularity',
        'tags',
        'embed_text',
        'genres',
        'crew'
    ]].copy()

    df = df.rename(columns={"crew": "director"})

    df['title_key'] = df['title'].apply(normalize_title)

    release = pd.to_datetime(df['release_date'], errors='coerce')
    df['year'] = release.dt.year.astype("Int64")
    df = df.drop(columns=['release_date'])

    df['tags'] = df['tags'].apply(lambda x: " ".join(x))

    return df


def preprocess_data() -> pd.DataFrame:
    """
    Run the complete movie data preprocessing pipeline.

    Returns:
        DataFrame with movie_id, title, title_key, year, rating columns,
        tags, embed_text, genres and director.
    """

    # 1. Load datasets
    movies, credits = load_data()

    # 2. Merge datasets
    movies = merge_data(movies, credits)

    # 3. Select required columns and remove missing values
    movies = select_col(movies)

    # 4. Natural-language text for sentence embeddings (names keep spaces).
    #    Must be built BEFORE overview is split into words.
    genres_text = movies['genres'].apply(lambda x: parse_names(x, keep_spaces=True))
    keywords_text = movies['keywords'].apply(lambda x: parse_names(x, keep_spaces=True))
    cast_text = movies['cast'].apply(lambda x: parse_cast(x, keep_spaces=True))
    director_text = movies['crew'].apply(lambda x: parse_director(x, keep_spaces=True))

    movies['embed_text'] = [
        create_embedding_text(overview, genres, keywords, cast, directors)
        for overview, genres, keywords, cast, directors in zip(
            movies['overview'],
            genres_text,
            keywords_text,
            cast_text,
            director_text
        )
    ]

    # 5. Process genres and keywords (spaces removed, for the tags column)
    movies['genres'] = movies['genres'].apply(parse_names)
    movies['keywords'] = movies['keywords'].apply(parse_names)

    # 6. Process cast, director and overview
    movies['cast'] = movies['cast'].apply(parse_cast)
    movies['crew'] = movies['crew'].apply(parse_director)
    movies['overview'] = movies['overview'].apply(parse_overview)

    # 7. Combine processed features into tags
    movies = create_tags(movies)

    # 8. Prepare final DataFrame
    return prepare_final_data(movies)


if __name__ == "__main__":
    final_movies = preprocess_data()
    print(final_movies.shape)
    print(final_movies.head(3).T)