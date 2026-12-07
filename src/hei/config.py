"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
SYNTHETIC = DATA / "synthetic"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"
MODELS = ROOT / "models"

HOTEL_BOOKINGS_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
    "data/2020/2020-02-11/hotels.csv"
)
HOTEL_BOOKINGS_FILE = RAW / "hotel_bookings.csv"

SEED = 42

for _p in (RAW, SYNTHETIC, PROCESSED, FIGURES, METRICS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)
