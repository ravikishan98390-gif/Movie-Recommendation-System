"""FastAPI application.

Artifacts are loaded once in the lifespan handler, never per request. Read-only
recommendation calls go through an LRU cache keyed on a per-user "ratings
version" counter, so a new rating invalidates exactly that user's cached lists
and nobody else's.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import artwork, config, omdb, tmdb
from src.engine import METHODS, Filters, RecommendationEngine
from src.storage import Database
from src.store import ModelStore

logger = logging.getLogger("api")

MethodName = Literal["content", "cf", "svd", "hybrid", "baseline"]


# ==========================================================================
# Response models
# ==========================================================================
class Movie(BaseModel):
    movieId: int
    title: str
    fullTitle: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    avgRating: float = 0.0
    nRatings: int = 0
    tmdbId: int | None = None
    wiki: str | None = Field(
        default=None,
        description="English Wikipedia article slug; the client resolves the poster from it.",
    )
    imdbId: int | None = Field(default=None, description="IMDb id without the 'tt' prefix.")
    imdbRating: float | None = Field(default=None, description="IMDb average, out of 10.")
    imdbVotes: int | None = Field(default=None, description="Number of IMDb votes.")
    runtime: int | None = Field(default=None, description="Runtime in minutes, from IMDb.")
    longTail: bool = False
    predicted: float | None = None
    score: float | None = None
    reason: str | None = None
    userRating: float | None = None


class MovieDetail(Movie):
    poster: str | None = None
    overview: str | None = None
    cast: list[str] = Field(default_factory=list)
    director: str | None = None
    tagline: str | None = None
    rated: str | None = Field(default=None, description="Certification, e.g. PG-13 (OMDb).")
    awards: str | None = Field(default=None, description="Awards summary (OMDb).")
    rottenTomatoes: str | None = Field(default=None, description="Rotten Tomatoes score (OMDb).")
    metascore: float | None = Field(default=None, description="Metacritic score (OMDb).")
    enriched: bool = False
    similar: list[Movie] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    results: list[Movie]
    suggestions: list[dict[str, Any]] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    user_id: int
    method: str
    count: int
    alpha: float
    cold_start: bool
    n_user_ratings: int
    diversity: float
    mood: str | None = None
    long_tail_share: float = 0.0
    items: list[Movie]


class SimilarResponse(BaseModel):
    query: str
    source: Movie | None = None
    count: int = 0
    items: list[Movie] = Field(default_factory=list)
    suggestions: list[dict[str, Any]] = Field(default_factory=list)


class GenreResponse(BaseModel):
    genres: list[str]
    count: int
    items: list[Movie]


class CompareResponse(BaseModel):
    user_id: int
    a: dict[str, Any]
    b: dict[str, Any]
    overlap_pct: float
    shared: list[int]


class RatingIn(BaseModel):
    user_id: int = Field(..., ge=1)
    movie_id: int = Field(..., ge=1)
    rating: float = Field(..., ge=0.5, le=5.0)


class BulkRatingsIn(BaseModel):
    user_id: int = Field(..., ge=1)
    ratings: dict[int, float]


class RatingAck(BaseModel):
    ok: bool
    user_id: int
    movie_id: int | None = None
    rating: float | None = None
    n_user_ratings: int
    message: str


class WatchlistIn(BaseModel):
    user_id: int = Field(..., ge=1)
    movie_id: int = Field(..., ge=1)


# ==========================================================================
# Application state
# ==========================================================================
class State:
    """Holds the singletons created at startup."""

    engine: RecommendationEngine | None = None
    db: Database | None = None
    store: ModelStore | None = None
    versions: defaultdict[int, int] = defaultdict(int)


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load artifacts once, before the first request."""
    config.setup_logging()
    state.store = ModelStore.load()
    state.db = Database()
    state.engine = RecommendationEngine(state.store, state.db)
    logger.info(
        "API ready | %d movies | dataset=%s | TMDB=%s",
        state.store.n_movies, state.store.source, "on" if tmdb.enabled() else "off",
    )
    yield
    state.db.close()


app = FastAPI(
    title="Cinegraph Recommender API",
    version="1.0.0",
    description="Content, collaborative and hybrid movie recommendations.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # the SPA may be served from any origin in dev
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_engine() -> RecommendationEngine:
    if state.engine is None:  # pragma: no cover - only before startup completes
        raise HTTPException(status_code=503, detail="Model artifacts are still loading.")
    return state.engine


def get_db() -> Database:
    if state.db is None:  # pragma: no cover
        raise HTTPException(status_code=503, detail="Storage is still starting up.")
    return state.db


# ==========================================================================
# Cached recommendation path
# ==========================================================================
@lru_cache(maxsize=config.CACHE_SIZE)
def _cached_recommend(
    version: int,
    user_id: int,
    method: str,
    n: int,
    diversity: float,
    mood: str | None,
    genres: tuple[str, ...],
    min_year: int | None,
    max_year: int | None,
    min_rating: float | None,
) -> dict:
    """Pure function of its arguments, which is what makes it cacheable.

    ``version`` is bumped whenever the user writes a rating, so their cached
    entries fall out of use without a global flush.
    """
    engine = get_engine()
    filters = Filters(
        genres=list(genres) or None,
        min_year=min_year,
        max_year=max_year,
        min_rating=min_rating,
    )
    return engine.recommend_for_user(
        user_id, n=n, method=method, diversity=diversity, mood=mood, filters=filters
    )


def _bump(user_id: int) -> None:
    state.versions[int(user_id)] += 1


# ==========================================================================
# Movies
# ==========================================================================
@app.get("/movies/search", response_model=SearchResponse, tags=["movies"])
def search_movies(
    q: str = Query("", description="Free-text title query; fuzzy-matched."),
    limit: int = Query(10, ge=1, le=50),
    engine: RecommendationEngine = Depends(get_engine),
) -> SearchResponse:
    """Fuzzy title search. Returns 'did you mean' suggestions when nothing matches."""
    return SearchResponse(**engine.search(q, limit=limit))


@app.get("/movies/{movie_id}", response_model=MovieDetail, tags=["movies"])
def get_movie(
    movie_id: int,
    n_similar: int = Query(12, ge=0, le=40),
    engine: RecommendationEngine = Depends(get_engine),
) -> MovieDetail:
    """Full detail for one movie, TMDB-enriched when a key is configured."""
    idx = engine.store.index_of(movie_id)
    if idx is None:
        raise HTTPException(status_code=404, detail=f"No movie with id {movie_id}.")
    # TMDB first (richer when a key is present), then OMDb fills whatever gaps
    # are left. Both are no-ops without their key.
    payload = omdb.enrich(tmdb.enrich(engine.payload(idx)))
    similar = engine.recommend_by_movie(movie_id, n=n_similar)["items"] if n_similar else []
    return MovieDetail(**payload, similar=[Movie(**s) for s in similar])


@app.get("/genres", tags=["movies"])
def list_genres(engine: RecommendationEngine = Depends(get_engine)) -> dict[str, list[str]]:
    """Every genre present in the catalogue."""
    return {"genres": engine.store.genre_vocab}


@app.get("/moods", tags=["movies"])
def list_moods() -> dict[str, Any]:
    """Mood names and the genre weights behind them."""
    return {"moods": [{"name": k, "genres": list(v)} for k, v in config.MOODS.items()]}


@app.get("/artwork", tags=["movies"])
def get_artwork(
    title: str = Query(..., min_length=1, max_length=200),
    year: int | None = Query(None, ge=1870, le=2100),
) -> dict[str, str | None]:
    """Resolve a poster URL without TMDB. Tries iTunes first, then OMDb."""
    url = artwork.poster_url(title, year)
    if not url and omdb.enabled():
        details = omdb.fetch_by_title(title, year)
        if details:
            url = details.get("poster")
    return {"url": url}


# ==========================================================================
# Recommendations
# ==========================================================================
@app.get("/recommend/user/{user_id}", response_model=RecommendationResponse, tags=["recommend"])
def recommend_user(
    user_id: int,
    method: MethodName = Query("hybrid"),
    n: int = Query(config.DEFAULT_N, ge=1, le=100),
    diversity: float = Query(1.0 - config.MMR_LAMBDA, ge=0.0, le=1.0,
                             description="0 = pure accuracy, 1 = maximum variety (MMR lambda = 1 - diversity)."),
    mood: str | None = Query(None),
    genres: list[str] = Query(default_factory=list),
    min_year: int | None = Query(None),
    max_year: int | None = Query(None),
    min_rating: float | None = Query(None, ge=0.0, le=5.0),
) -> RecommendationResponse:
    """Personalised recommendations through the full four-stage pipeline."""
    if mood and mood not in config.MOODS:
        raise HTTPException(status_code=400, detail=f"Unknown mood '{mood}'. See GET /moods.")
    result = _cached_recommend(
        state.versions[int(user_id)], user_id, method, n, round(float(diversity), 2),
        mood, tuple(sorted(genres)), min_year, max_year, min_rating,
    )
    return RecommendationResponse(**result)


@app.get("/recommend/similar/{movie_id}", response_model=SimilarResponse, tags=["recommend"])
def recommend_similar(
    movie_id: int,
    n: int = Query(12, ge=1, le=50),
    engine: RecommendationEngine = Depends(get_engine),
) -> SimilarResponse:
    """'More like this' for a known movie id."""
    if engine.store.index_of(movie_id) is None:
        raise HTTPException(status_code=404, detail=f"No movie with id {movie_id}.")
    return SimilarResponse(**engine.recommend_by_movie(movie_id, n=n))


@app.get("/recommend/title", response_model=SimilarResponse, tags=["recommend"])
def recommend_by_title(
    title: str = Query(..., min_length=1),
    n: int = Query(12, ge=1, le=50),
    engine: RecommendationEngine = Depends(get_engine),
) -> SimilarResponse:
    """'More like this' by title, with fuzzy matching and suggestions."""
    return SimilarResponse(**engine.recommend_by_movie(title, n=n))


@app.get("/recommend/genre", response_model=GenreResponse, tags=["recommend"])
def recommend_genre(
    genres: list[str] = Query(..., description="Repeat the parameter for multiple genres."),
    n: int = Query(config.DEFAULT_N, ge=1, le=100),
    diversity: float = Query(0.3, ge=0.0, le=1.0),
    engine: RecommendationEngine = Depends(get_engine),
) -> GenreResponse:
    """Best-of list for one or more genres."""
    result = engine.recommend_by_genre(genres, n=n, diversity=diversity)
    if result["count"] == 0:
        raise HTTPException(status_code=404, detail=f"No movies for genres {genres}.")
    return GenreResponse(**result)


@app.get("/recommend/surprise/{user_id}", tags=["recommend"])
def surprise(
    user_id: int,
    n: int = Query(1, ge=1, le=10),
    engine: RecommendationEngine = Depends(get_engine),
) -> dict[str, Any]:
    """Novelty-weighted random pick from the long tail."""
    return engine.surprise_me(user_id, n=n)


@app.get("/recommend/compare/{user_id}", response_model=CompareResponse, tags=["recommend"])
def compare(
    user_id: int,
    a: MethodName = Query("cf"),
    b: MethodName = Query("content"),
    n: int = Query(10, ge=1, le=50),
    engine: RecommendationEngine = Depends(get_engine),
) -> CompareResponse:
    """Two methods side by side for the same user, with list overlap."""
    return CompareResponse(**engine.compare_methods(user_id, a, b, n=n))


@app.get("/onboarding", response_model=list[Movie], tags=["users"])
def onboarding(
    n: int = Query(config.ONBOARDING_N, ge=3, le=30),
    engine: RecommendationEngine = Depends(get_engine),
) -> list[Movie]:
    """Diverse popular titles for a brand-new user to rate."""
    return [Movie(**m) for m in engine.onboarding_movies(n=n)]


# ==========================================================================
# Users, ratings, watchlist
# ==========================================================================
@app.post("/users/new", tags=["users"])
def new_user(db: Database = Depends(get_db)) -> dict[str, int]:
    """Allocate an id for a new visitor, above the dataset's own id range."""
    return {"user_id": db.next_user_id()}


@app.get("/users/{user_id}/ratings", response_model=list[Movie], tags=["users"])
def user_ratings(
    user_id: int, engine: RecommendationEngine = Depends(get_engine)
) -> list[Movie]:
    """Everything this user has rated, dataset history plus live ratings."""
    return [Movie(**m) for m in engine.rated_payloads(user_id)]


@app.get("/users/{user_id}/profile", tags=["users"])
def user_profile(user_id: int, engine: RecommendationEngine = Depends(get_engine)) -> dict[str, Any]:
    """Taste summary used by the insights page: rating spread and genre mix."""
    rated = engine.rated_payloads(user_id)
    histogram: dict[str, int] = {}
    genres: dict[str, float] = {}
    for item in rated:
        key = f"{item['userRating']:.1f}"
        histogram[key] = histogram.get(key, 0) + 1
        for g in item["genres"]:
            genres[g] = genres.get(g, 0.0) + float(item["userRating"])
    top_genres = sorted(genres.items(), key=lambda kv: -kv[1])[:10]
    return {
        "user_id": user_id,
        "n_ratings": len(rated),
        "cold_start": engine.is_cold_start(user_id),
        "avg_rating": round(sum(i["userRating"] for i in rated) / len(rated), 2) if rated else 0.0,
        "rating_histogram": histogram,
        "genre_affinity": [{"genre": g, "weight": round(w, 1)} for g, w in top_genres],
    }


@app.post("/ratings", response_model=RatingAck, tags=["ratings"])
def post_rating(
    payload: RatingIn,
    engine: RecommendationEngine = Depends(get_engine),
    db: Database = Depends(get_db),
) -> RatingAck:
    """Save one rating. It affects the very next recommendation - no retraining."""
    if engine.store.index_of(payload.movie_id) is None:
        raise HTTPException(status_code=404, detail=f"No movie with id {payload.movie_id}.")
    db.add_rating(payload.user_id, payload.movie_id, payload.rating)
    _bump(payload.user_id)
    n = len(engine.user_ratings(payload.user_id))
    return RatingAck(
        ok=True, user_id=payload.user_id, movie_id=payload.movie_id, rating=payload.rating,
        n_user_ratings=n, message="Rating saved",
    )


@app.post("/ratings/bulk", response_model=RatingAck, tags=["ratings"])
def post_ratings_bulk(
    payload: BulkRatingsIn,
    engine: RecommendationEngine = Depends(get_engine),
    db: Database = Depends(get_db),
) -> RatingAck:
    """Save the onboarding batch in one call."""
    unknown = [m for m in payload.ratings if engine.store.index_of(m) is None]
    if unknown:
        raise HTTPException(status_code=404, detail=f"Unknown movie ids: {unknown}")
    db.add_ratings(payload.user_id, payload.ratings)
    _bump(payload.user_id)
    n = len(engine.user_ratings(payload.user_id))
    return RatingAck(
        ok=True, user_id=payload.user_id, n_user_ratings=n,
        message=f"Saved {len(payload.ratings)} ratings",
    )


@app.get("/watchlist/{user_id}", response_model=list[Movie], tags=["watchlist"])
def get_watchlist(
    user_id: int,
    engine: RecommendationEngine = Depends(get_engine),
    db: Database = Depends(get_db),
) -> list[Movie]:
    """The user's saved movies, most recently added first."""
    items = []
    for movie_id in db.get_watchlist(user_id):
        idx = engine.store.index_of(movie_id)
        if idx is not None:
            items.append(Movie(**engine.payload(idx)))
    return items


@app.post("/watchlist", tags=["watchlist"])
def add_watchlist(
    payload: WatchlistIn,
    engine: RecommendationEngine = Depends(get_engine),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    """Save a movie to the watchlist."""
    if engine.store.index_of(payload.movie_id) is None:
        raise HTTPException(status_code=404, detail=f"No movie with id {payload.movie_id}.")
    db.add_to_watchlist(payload.user_id, payload.movie_id)
    return {"ok": True, "count": len(db.get_watchlist(payload.user_id)), "message": "Saved to watchlist"}


@app.delete("/watchlist/{user_id}/{movie_id}", tags=["watchlist"])
def remove_watchlist(user_id: int, movie_id: int, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Remove a movie from the watchlist."""
    db.remove_from_watchlist(user_id, movie_id)
    return {"ok": True, "count": len(db.get_watchlist(user_id)), "message": "Removed from watchlist"}


# ==========================================================================
# Metrics and health
# ==========================================================================
@app.get("/metrics", tags=["meta"])
def metrics(engine: RecommendationEngine = Depends(get_engine)) -> dict[str, Any]:
    """Evaluation summary produced by the last training run."""
    payload = dict(engine.store.metrics or {})
    if not payload and config.METRICS_PATH.exists():
        import json

        payload = json.loads(config.METRICS_PATH.read_text())
    if not payload:
        raise HTTPException(status_code=404, detail="No metrics yet. Run `python train.py`.")
    return payload


@app.get("/health", tags=["meta"])
def health() -> dict[str, Any]:
    """Liveness probe plus a summary of what is loaded."""
    ready = state.engine is not None
    return {
        "status": "ok" if ready else "loading",
        "movies": state.store.n_movies if state.store else 0,
        "dataset": state.store.source if state.store else None,
        "trained_at": state.store.trained_at if state.store else None,
        "tmdb": tmdb.enabled(),
        "omdb": omdb.enabled(),
        "methods": list(METHODS),
    }


@app.exception_handler(404)
async def not_found(request, exc) -> JSONResponse:  # noqa: ANN001
    """Consistent JSON shape for unknown routes and ids."""
    detail = getattr(exc, "detail", "Not found")
    return JSONResponse(status_code=404, content={"error": "not_found", "detail": detail})


# --------------------------------------------------------------------------
# Static single-page app. Mounted last so every API route above wins.
# --------------------------------------------------------------------------
if config.PLOT_DIR.exists():
    app.mount("/plots", StaticFiles(directory=str(config.PLOT_DIR)), name="plots")

if config.APP_DIR.exists():
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(config.APP_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(config.APP_DIR), html=True), name="app")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host=config.API_HOST, port=config.API_PORT, reload=False)
