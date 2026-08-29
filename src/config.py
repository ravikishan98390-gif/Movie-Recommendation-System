"""Single source of truth for paths, hyper-parameters and tunable thresholds.

Every module imports from here rather than hard-coding constants, so a change
to (say) the neighbourhood size only has to happen in one place.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

try:  # optional dependency; the app must never crash because .env is missing
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:  # pragma: no cover - purely defensive
    pass

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
ARTIFACT_DIR: Path = ROOT_DIR / "artifacts"
PLOT_DIR: Path = ARTIFACT_DIR / "plots"
APP_DIR: Path = ROOT_DIR / "app"

STORE_PATH: Path = ARTIFACT_DIR / "store.pkl"
METRICS_PATH: Path = ARTIFACT_DIR / "metrics.json"
DB_PATH: Path = DATA_DIR / "app.db"

MOVIES_CSV: Path = DATA_DIR / "movies.csv"
RATINGS_CSV: Path = DATA_DIR / "ratings.csv"
LINKS_CSV: Path = DATA_DIR / "links.csv"
TAGS_CSV: Path = DATA_DIR / "tags.csv"

for _d in (DATA_DIR, ARTIFACT_DIR, PLOT_DIR, DATA_DIR / "imdb"):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
MOVIELENS_URL: str = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DOWNLOAD_TIMEOUT: int = 30

# --------------------------------------------------------------------------
# IMDb
# --------------------------------------------------------------------------
# IMDb publishes refreshed TSV dumps daily at datasets.imdbws.com. They are free
# for personal and non-commercial use; scraping the website is not permitted and
# this project never does it. See https://developer.imdb.com/non-commercial-datasets/
#
# The dumps carry titles, years, genres, runtimes and *aggregate* ratings - there
# are no per-user ratings in them, which is why the user-item matrix still comes
# from MovieLens or the generator. IMDb supplies the catalogue; MovieLens or the
# simulator supplies the behaviour.
IMDB_BASE_URL: str = "https://datasets.imdbws.com/"
IMDB_FILES: dict[str, str] = {
    "basics": "title.basics.tsv.gz",     # ~200 MB gz: every title IMDb knows about
    "ratings": "title.ratings.tsv.gz",   # ~7 MB gz: averageRating + numVotes
    "crew": "title.crew.tsv.gz",         # ~60 MB gz: director ids (optional)
    "names": "name.basics.tsv.gz",       # ~250 MB gz: id -> person name (optional)
}
IMDB_DIR: Path = DATA_DIR / "imdb"
IMDB_CATALOGUE_CSV: Path = IMDB_DIR / "catalogue.csv"

# Filters applied while streaming title.basics. The vote floor is what keeps the
# catalogue to films people have actually seen: IMDb holds ~700k feature films,
# most with a handful of votes and no useful signal.
IMDB_MIN_VOTES: int = 25_000
IMDB_MIN_YEAR: int = 1920
IMDB_MAX_TITLES: int = 4_000
IMDB_CHUNK_ROWS: int = 250_000
IMDB_INCLUDE_CREW: bool = False   # directors cost another ~300 MB of download

# IMDb's genre vocabulary is wider than MovieLens's. Anything not mapped here is
# dropped rather than invented, so the content model keeps one vocabulary.
IMDB_GENRE_MAP: dict[str, str] = {
    "Action": "Action", "Adventure": "Adventure", "Animation": "Animation",
    "Biography": "Drama", "Comedy": "Comedy", "Crime": "Crime",
    "Documentary": "Documentary", "Drama": "Drama", "Family": "Children",
    "Fantasy": "Fantasy", "Film-Noir": "Film-Noir", "History": "Drama",
    "Horror": "Horror", "Music": "Musical", "Musical": "Musical",
    "Mystery": "Mystery", "Romance": "Romance", "Sci-Fi": "Sci-Fi",
    "Sport": "Drama", "Thriller": "Thriller", "War": "War", "Western": "Western",
}

# Synthetic fallback shape (used when the download fails, so the app always boots).
# The titles come from the curated real-film catalogue in src/catalogue.py; only
# the ratings are generated. 173 films is the whole catalogue - lower the number
# and the generator samples across it rather than taking a prefix.
SYNTHETIC_MOVIES: int = 173
SYNTHETIC_USERS: int = 320
SYNTHETIC_RATINGS: int = 14000
SYNTHETIC_SEED: int = 7

# --------------------------------------------------------------------------
# Content model
# --------------------------------------------------------------------------
TFIDF_MAX_FEATURES: int = 6000
TFIDF_MIN_DF: int = 1
CONTENT_TOPK: int = 60          # neighbours kept per item in the content sim matrix
CONTENT_LIKE_THRESHOLD: float = 4.0  # ratings >= this feed the user taste profile

# --------------------------------------------------------------------------
# Collaborative models
# --------------------------------------------------------------------------
CF_TOPK: int = 60               # neighbours stored per item for item-item CF
CF_NEIGHBOURS_K: int = 30       # neighbours actually used at prediction time
CF_SHRINKAGE: float = 25.0      # shrink similarity for items with few co-ratings
CF_MIN_CO_RATINGS: int = 2

BASELINE_REG_USER: float = 10.0
BASELINE_REG_ITEM: float = 25.0

SVD_COMPONENTS: int = 48
SVD_RANDOM_STATE: int = 42
NMF_COMPONENTS: int = 24
TRY_NMF: bool = False           # NMF is slow; evaluate.py can switch it on

# --------------------------------------------------------------------------
# Hybrid blending
# --------------------------------------------------------------------------
ALPHA_DEFAULT: float = 0.5      # weight on the *content* score in the blend
COLD_START_MAX_RATINGS: int = 5    # below this -> lean content
WARM_START_MIN_RATINGS: int = 20   # above this -> lean collaborative
ALPHA_COLD: float = 0.85
ALPHA_WARM: float = 0.25

# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
N_CANDIDATES: int = 300
MMR_LAMBDA: float = 0.7         # 1.0 = pure accuracy, 0.0 = pure diversity
DEFAULT_N: int = 24
ONBOARDING_N: int = 10
MIN_VOTES_FOR_POPULAR: int = 5
LONG_TAIL_PERCENTILE: float = 0.8   # items below this popularity rank are long tail
FUZZY_SCORE_CUTOFF: int = 60

# Mood -> genre weights. Kept deliberately small and hand-tuned; the engine adds
# `MOOD_STRENGTH * weight` to the normalised score of a matching movie.
MOODS: dict[str, dict[str, float]] = {
    "cozy": {"Comedy": 1.0, "Romance": 0.8, "Animation": 0.7, "Children": 0.6, "Musical": 0.5},
    "tense": {"Thriller": 1.0, "Horror": 0.8, "Crime": 0.7, "Mystery": 0.6},
    "mind-bending": {"Sci-Fi": 1.0, "Mystery": 0.8, "Fantasy": 0.6, "Film-Noir": 0.5},
    "epic": {"Adventure": 1.0, "Action": 0.8, "War": 0.7, "Western": 0.5, "Fantasy": 0.5},
    "tearjerker": {"Drama": 1.0, "Romance": 0.7, "War": 0.4},
    "laugh": {"Comedy": 1.0, "Animation": 0.5, "Children": 0.4},
    "true-story": {"Documentary": 1.0, "Drama": 0.6, "War": 0.4},
}
MOOD_STRENGTH: float = 0.35

# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
TEST_SIZE: float = 0.2
TOP_K: int = 10
RELEVANCE_THRESHOLD: float = 4.0
EVAL_MAX_USERS: int = 200
K_SWEEP: tuple[int, ...] = (5, 10, 20, 30, 50, 80)
COMPONENT_SWEEP: tuple[int, ...] = (4, 8, 16, 32, 48, 64)

# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
CACHE_SIZE: int = 512
TMDB_API_KEY: str | None = os.getenv("TMDB_API_KEY") or None
TMDB_IMAGE_BASE: str = "https://image.tmdb.org/t/p/w500"
TMDB_TIMEOUT: float = 4.0

# --------------------------------------------------------------------------
# OMDb (optional)
# --------------------------------------------------------------------------
# OMDb is keyed by IMDb id, which this project already has for every film, so it
# is the natural partner to the IMDb dumps: one request by tconst returns a
# poster, a plot, the director, the cast and the Rotten Tomatoes score.
# Free tier: 1,000 requests/day. Key by email from https://www.omdbapi.com/apikey.aspx
OMDB_API_KEY: str | None = os.getenv("OMDB_API_KEY") or None
OMDB_BASE_URL: str = "https://www.omdbapi.com/"
OMDB_TIMEOUT: float = 4.0
# The daily quota is small, so successful lookups are cached to disk and survive
# restarts. Delete the file to force a refresh.
OMDB_CACHE_PATH: Path = DATA_DIR / "omdb_cache.json"

LOG_FORMAT: str = "%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once. Library code uses ``logging``, never ``print``."""
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")
