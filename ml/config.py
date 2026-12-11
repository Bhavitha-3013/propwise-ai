"""Central settings for the whole ML side of PropWise AI.

Why this file exists: every later stage (features, training, the API) needs to
know where the data lives, which column is the target, and which random seed to
use. Keeping those answers in one place means you change them once, not in ten
files.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RAW_DATA_FILE = RAW_DATA_DIR / "kc_house_data.csv"

# ---------------------------------------------------------------- data source
# A public mirror of the Kaggle "House Sales in King County, USA" file
# (kaggle.com/datasets/harlfoxem/housesalesprediction). The same data is on
# OpenML as dataset 42092 "house_sales". Used when the CSV is not on disk yet.
DATA_URL = (
    "https://raw.githubusercontent.com/Shreyas3108/house-price-prediction/"
    "master/kc_house_data.csv"
)
# SHA-256 of the file shipped in data/raw/, so we can tell if it was changed.
DATA_SHA256 = "d0875baa0251b21d4bdc9d2ae940a4fe0bb6009824f23dd0e2a5b2bf04557b7e"

# ---------------------------------------------------------------- modelling
TARGET = "price"
RANDOM_STATE = 42  # one seed everywhere = reproducible results

# Downtown Seattle (Pike Place area). Used for the distance-to-city feature.
CITY_CENTER_LAT, CITY_CENTER_LON = 47.6097, -122.3422

# Column groups (the raw schema, after load_raw_data() parses types)
NUMERIC_COLS = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "sqft_above", "sqft_basement", "yr_built", "yr_renovated",
    "lat", "long", "sqft_living15", "sqft_lot15",
]
ORDINAL_COLS = ["view", "condition", "grade"]   # ordered ratings
BINARY_COLS = ["waterfront"]
CATEGORICAL_COLS = ["zipcode"]                    # 70 zip codes = neighbourhoods
DATE_COL = "date"
ID_COL = "id"
