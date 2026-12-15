import numpy as np
import pandas as pd

from recommender.preprocess import preprocess_data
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

if __name__ == "__main__":

    # Test 1: At least one common genre
    result1 = calculate_genre_overlap(
        ["Action", "Adventure", "Fantasy"],
        ["Action", "Drama"]
    )
    print("Test 1:", result1)

    # Test 2: No common genres
    result2 = calculate_genre_overlap(
        ["Drama", "Romance"],
        ["Action", "Adventure"]
    )
    print("Test 2:", result2)

    # Test 3: All genres match
    result3 = calculate_genre_overlap(
        ["Action", "Comedy"],
        ["Action", "Comedy"]
    )
    print("Test 3:", result3)

    # Test 4: Empty genre lists
    result4 = calculate_genre_overlap([], [])
    print("Test 4:", result4)
    