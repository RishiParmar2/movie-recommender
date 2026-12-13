
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MOVIES_PATH = RAW_DATA_DIR / "tmdb_5000_movies.csv"
CREDITS_PATH = RAW_DATA_DIR / "tmdb_5000_credits.csv"
