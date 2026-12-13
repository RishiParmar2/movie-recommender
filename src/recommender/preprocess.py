
from pathlib import Path

import pandas as pd
import numpy as np
import ast

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MOVIES_PATH = RAW_DATA_DIR / "tmdb_5000_movies.csv"
CREDITS_PATH = RAW_DATA_DIR / "tmdb_5000_credits.csv"

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load movie and credits datasets from the raw data directory.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            Movies DataFrame and Credits DataFrame.

    Raises:
        FileNotFoundError: If either dataset file is missing.
    """
    
    if not MOVIES_PATH.exists():
        raise FileNotFoundError(f"File {MOVIES_PATH} Not Found at load_data()")
    
    if not CREDITS_PATH.exists():
        raise FileNotFoundError(f"File {CREDITS_PATH} Not Found at load_data()")
    
    movies = pd.read_csv(MOVIES_PATH)
    credits = pd.read_csv(CREDITS_PATH)
         
    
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
    Select required columns and remove rows containing missing values.

    Args:
        movies: Merged movie dataset.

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
        'crew'
    ]
    
    df = df[required].copy()
    df = df.dropna()
    
    return df

def parse_names(obj: str)-> list[str]:
    """
    Extract names from a string containing a list of dictionaries.

    Args:
        obj (str): String representation of a list of dictionaries.

    Returns:
        list: List of extracted names.
    """
    
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'].replace(" ", ""))
    return L

def parse_cast(obj: str) -> list[str]:
    """
    Extract the first three cast members from movie credits.

    Args:
        obj: String representation of cast dictionaries.

    Returns:
        List containing the first three cast member names.
    """

    cast_data = ast.literal_eval(obj)

    cast_names = []

    for member in cast_data[:3]:
        cast_names.append(member['name'].replace(" ", ""))

    return cast_names

def parse_director(obj: str) -> list[str]:
    """
    Extract director names from movie crew information.

    Args:
        obj: String representation of crew dictionaries.

    Returns:
        List containing director names.
    """

    crew_data = ast.literal_eval(obj)

    directors = []

    for member in crew_data:
        if member['job'] == "Director":
            directors.append(member['name'].replace(" ", ""))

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

def prepare_final_data(movies: pd.DataFrame) -> pd.DataFrame:
    """
    Select the required columns and convert tags from a list
    of words into a single string.

    Args:
        movies: Processed movie DataFrame.

    Returns:
        Final DataFrame containing movie_id, title and tags.
    """

    df = movies[['movie_id', 'title', 'tags']].copy()

    df['tags'] = df['tags'].apply(lambda x: " ".join(x))

    return df

def preprocess_data() -> pd.DataFrame:
    """
    Run the complete movie data preprocessing pipeline.

    Returns:
        Final processed DataFrame containing movie_id, title and tags.
    """

    # 1. Load datasets
    movies, credits = load_data()

    # 2. Merge datasets
    movies = merge_data(movies, credits)

    # 3. Select required columns and remove missing values
    movies = select_col(movies)

    # 4. Process genres and keywords
    movies['genres'] = movies['genres'].apply(parse_names)
    movies['keywords'] = movies['keywords'].apply(parse_names)

    # 5. Process cast, director and overview
    movies['cast'] = movies['cast'].apply(parse_cast)
    movies['crew'] = movies['crew'].apply(parse_director)
    movies['overview'] = movies['overview'].apply(parse_overview)

    # 6. Combine processed features into tags
    movies = create_tags(movies)

    # 7. Prepare final DataFrame
    df = prepare_final_data(movies)

    return df

if __name__ == "__main__":
    df = preprocess_data()

    print(df.head(3))
    print("\nShape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print(df.isnull().sum())
    print(df.duplicated(subset=['movie_id']).sum())
    print(df.head(3).to_string())