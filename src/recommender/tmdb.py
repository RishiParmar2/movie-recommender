import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Union

import requests

from recommender.preprocess import create_embedding_text, normalize_title

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_URL = "https://api.themoviedb.org/3"
TIMEOUT_SECONDS = 10
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 1.0


class TMDBError(Exception):
    """Any problem while talking to TMDB (missing key, no internet, bad data...)."""


class MovieNotFoundError(TMDBError):
    """TMDB has no movie that matches the request."""


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------

def load_env_file(path: Union[Path, None] = None) -> None:
    """
    Read KEY=value lines from the .env file (if it exists) into os.environ.

    Variables that are already set in the environment are never overwritten.
    The default file is <project>/.env
    """

    path = path or PROJECT_ROOT / ".env"

    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        name, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")

        os.environ.setdefault(name.strip(), value)


def get_api_key() -> str:
    """
    Return the TMDB API key from the TMDB_API_KEY environment variable
    or from the .env file.

    Raises:
        TMDBError: If no key is found.
    """

    load_env_file()

    key = os.environ.get("TMDB_API_KEY", "").strip()

    if not key:
        raise TMDBError(
            "TMDB_API_KEY is not set. Put it in a .env file in the project root "
            "(see .env.example) or set it as an environment variable."
        )

    return key


# ---------------------------------------------------------------------------
# Talking to TMDB
# ---------------------------------------------------------------------------

def _get(endpoint: str, params: Union[dict, None] = None) -> dict:
    """
    Send one GET request to TMDB and return the JSON answer.

    Retries a few times when TMDB is busy (429) or down (5xx) or the
    internet drops. Error messages never contain the API key.

    Raises:
        MovieNotFoundError: For a 404.
        TMDBError: For every other problem.
    """

    request_params = dict(params or {})
    request_params["api_key"] = get_api_key()

    problem = "unknown problem"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(
                BASE_URL + endpoint,
                params=request_params,
                timeout=TIMEOUT_SECONDS
            )
        except requests.RequestException as error:
            # The error text contains the full URL (with the API key),
            # so only the error type is shown.
            problem = (
                f"Could not reach TMDB ({type(error).__name__}). "
                "Check your internet connection."
            )
        else:
            status = response.status_code

            if status == 200:
                try:
                    return response.json()
                except ValueError:
                    raise TMDBError("TMDB sent an answer that is not valid JSON.")

            if status == 401:
                raise TMDBError("TMDB rejected the API key (401). Check TMDB_API_KEY.")

            if status == 404:
                raise MovieNotFoundError("TMDB has no movie with that id.")

            if status == 429 or status >= 500:
                problem = f"TMDB is busy or unavailable (status {status})."
            else:
                raise TMDBError(f"TMDB returned an unexpected status: {status}.")

        if attempt < MAX_ATTEMPTS:
            time.sleep(RETRY_DELAY_SECONDS * attempt)

    raise TMDBError(f"{problem} Gave up after {MAX_ATTEMPTS} attempts.")


def _year_from_date(release_date: Union[str, None]) -> Union[int, None]:
    """Convert '2009-12-15' to 2009. Returns None if there is no valid date."""

    if release_date and release_date[:4].isdigit():
        return int(release_date[:4])

    return None


def search_movies(
    title: str,
    year: Union[int, None] = None,
    limit: int = 5
) -> list[dict]:
    """
    Search TMDB for movies by title.

    Args:
        title: Movie title (typos are tolerated by TMDB).
        year: Optional release year to narrow the search.
        limit: Maximum number of candidates to return.

    Returns:
        List of dicts with tmdb_id, title, year and popularity,
        best match first. Empty list if nothing was found.
    """

    params = {"query": title, "include_adult": "false"}

    if year is not None:
        params["year"] = year

    data = _get("/search/movie", params)

    candidates = []

    for item in (data.get("results") or [])[:limit]:
        candidates.append({
            "tmdb_id": item["id"],
            "title": item.get("title") or "",
            "year": _year_from_date(item.get("release_date")),
            "popularity": item.get("popularity", 0.0),
        })

    return candidates


def pick_best_match(title: str, candidates: list[dict]) -> dict:
    """
    Choose the best candidate: the first one whose title matches exactly
    (ignoring capitalisation), otherwise TMDB's first result.
    """

    key = normalize_title(title)

    for candidate in candidates:
        if normalize_title(candidate["title"]) == key:
            return candidate

    return candidates[0]


@lru_cache(maxsize=256)
def get_movie_details(tmdb_id: int) -> dict:
    """
    Get the details, credits and keywords of one movie in a single request.

    Results are cached, so the same movie is never fetched twice.
    Do not change the returned dict.
    """

    return _get(f"/movie/{tmdb_id}", {"append_to_response": "credits,keywords"})


# ---------------------------------------------------------------------------
# Turning a TMDB answer into the texts the models use
# ---------------------------------------------------------------------------

def _keyword_names(details: dict) -> list[str]:
    """Keyword names from a TMDB answer (movies use 'keywords', tv uses 'results')."""

    block = details.get("keywords") or {}
    items = block.get("keywords") or block.get("results") or []

    return [item["name"] for item in items if item.get("name")]


def build_movie_texts(details: dict) -> tuple[str, str]:
    """
    Build the same two texts that preprocess.py builds for dataset movies.

    Args:
        details: Answer of get_movie_details().

    Returns:
        Tuple (tags, embed_text):
            - tags: overview words + genres + keywords + first 3 actors +
              directors, names without spaces (for CountVectorizer / TF-IDF).
            - embed_text: natural-language text (for MiniLM).

    Raises:
        TMDBError: If TMDB knows too little about the movie.
    """

    overview = (details.get("overview") or "").strip()
    genres = [g["name"] for g in details.get("genres") or [] if g.get("name")]
    keywords = _keyword_names(details)

    credits = details.get("credits") or {}

    cast_members = sorted(
        credits.get("cast") or [],
        key=lambda member: member.get("order", 10**6)
    )
    cast = [m["name"] for m in cast_members[:3] if m.get("name")]

    directors = [
        m["name"]
        for m in credits.get("crew") or []
        if m.get("job") == "Director" and m.get("name")
    ]

    if not overview and not genres and not keywords:
        raise TMDBError(
            "TMDB has too little information about this movie to compare it."
        )

    def without_spaces(names: list[str]) -> list[str]:
        return [name.replace(" ", "") for name in names]

    tags = " ".join(
        overview.split()
        + without_spaces(genres)
        + without_spaces(keywords)
        + without_spaces(cast)
        + without_spaces(directors)
    )

    embed_text = create_embedding_text(overview, genres, keywords, cast, directors)

    return tags, embed_text