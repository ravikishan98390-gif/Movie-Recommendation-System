"""Data ingestion layer.

Responsibilities
----------------
1. Make sure ``data/`` contains movies.csv / ratings.csv / links.csv.
   Preferred source is MovieLens ml-latest-small; if the download fails for any
   reason (offline machine, GroupLens down, proxy) we synthesise a small but
   *structured* dataset so the rest of the system always has something to train
   on. The synthetic ratings come from a latent-factor generative model, which
   means collaborative filtering has real signal to find rather than noise.
2. Clean and merge the raw frames into one tidy movie catalogue.
3. Produce a chronological train/test split (never random - a random split
   leaks the future into the training set and inflates every metric).
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from src import catalogue, config, imdb

logger = logging.getLogger(__name__)

GENRE_VOCAB: tuple[str, ...] = (
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
)


# ==========================================================================
# 1. Acquiring the data
# ==========================================================================
def _data_present() -> bool:
    """True when the three required CSVs already exist and are non-empty."""
    required = (config.MOVIES_CSV, config.RATINGS_CSV, config.LINKS_CSV)
    return all(p.exists() and p.stat().st_size > 0 for p in required)


def download_data(force: bool = False) -> str:
    """Ensure ``data/`` is populated. Returns the source used.

    Parameters
    ----------
    force:
        Re-download even if files already exist.

    Returns
    -------
    ``"cache"``, ``"movielens"`` or ``"synthetic"``.
    """
    marker = config.DATA_DIR / ".source"
    if _data_present() and not force:
        logger.info("Dataset already present in %s", config.DATA_DIR)
        return marker.read_text().strip() if marker.exists() else "cache"

    try:
        import urllib.request

        logger.info("Downloading MovieLens ml-latest-small ...")
        with urllib.request.urlopen(config.MOVIELENS_URL, timeout=config.DOWNLOAD_TIMEOUT) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            wanted = {"movies.csv", "ratings.csv", "links.csv", "tags.csv"}
            for member in zf.namelist():
                name = member.rsplit("/", 1)[-1]
                if name in wanted:
                    (config.DATA_DIR / name).write_bytes(zf.read(member))
        (config.DATA_DIR / ".source").write_text("movielens")
        logger.info("MovieLens extracted to %s", config.DATA_DIR)
        return "movielens"
    except Exception as exc:  # network, zip, permission - all handled the same way
        logger.warning("MovieLens download failed (%s).", exc)

    # No MovieLens means no real user-item matrix. IMDb cannot supply one - its
    # dumps have no per-user rows at all - but it can supply a real catalogue for
    # the simulator to hang ratings on, which is strictly better than inventing
    # the titles too. Only try if the dumps are already cached, so a training run
    # never silently starts a 200 MB download.
    if imdb.cached_catalogue() is None:
        try:
            imdb.build_catalogue()
        except Exception as exc:
            logger.info("IMDb catalogue unavailable (%s); using the curated one.", exc)

    generate_synthetic_data()
    marker = config.DATA_DIR / ".source"
    return marker.read_text().strip() if marker.exists() else "synthetic"


def catalogue_frame(n_movies: int = config.SYNTHETIC_MOVIES) -> pd.DataFrame:
    """The film catalogue the simulator will hang ratings on.

    Two sources, in order of preference:

    1. **IMDb** - if ``data/imdb/catalogue.csv`` exists (built by
       ``python -m src.imdb``), every column is real: titles, years, genres,
       IMDb's own average rating and its vote count. That is the best case,
       because the item biases and the popularity skew stop being guesses.
    2. **The curated catalogue** in :mod:`src.catalogue` - 173 films written by
       hand, used when IMDb has not been fetched, so the project still runs
       offline with recognisable titles.

    Returns a frame with ``title, year, genres, wiki, regard, votes, imdbId``,
    where ``regard`` is on IMDb's ten-point scale either way.
    """
    imdb_catalogue = imdb.cached_catalogue()

    if imdb_catalogue is not None:
        df = imdb_catalogue.sort_values("imdbVotes", ascending=False).head(n_movies).copy()
        logger.info("Catalogue source: IMDb (%d films)", len(df))
        return pd.DataFrame({
            "title": df["title"].to_numpy(),
            "year": df["year"].to_numpy(),
            "genres": df["genres"].to_numpy(),
            # IMDb dumps carry no Wikipedia slug; the client falls back to a
            # title search, which is what it already does for MovieLens rows.
            "wiki": "",
            "regard": df["imdbRating"].to_numpy(),
            "votes": df["imdbVotes"].to_numpy(),
            "imdbId": df["tconst"].str.removeprefix("tt").astype(int).to_numpy(),
        }).reset_index(drop=True)

    entries = list(catalogue.entries())
    if n_movies < len(entries):
        # Sample across the catalogue rather than taking a prefix, which would
        # be all Marvel and would give the content model nothing to separate.
        keep = np.linspace(0, len(entries) - 1, n_movies).round().astype(int)
        entries = [entries[i] for i in dict.fromkeys(keep.tolist())]
    logger.info("Catalogue source: curated (%d films)", len(entries))
    return pd.DataFrame({
        "title": [e[0] for e in entries],
        "year": [e[1] for e in entries],
        "genres": [e[2] for e in entries],
        "wiki": [e[3] for e in entries],
        "regard": [e[4] for e in entries],
        "votes": np.nan,
        # The curated catalogue carries no IMDb ids and inventing sequential
        # ones would render bogus imdb.com links in the interface, so this stays
        # empty until the real dumps are fetched.
        "imdbId": np.nan,
    })


def generate_synthetic_data(
    n_movies: int = config.SYNTHETIC_MOVIES,
    n_users: int = config.SYNTHETIC_USERS,
    n_ratings: int = config.SYNTHETIC_RATINGS,
    seed: int = config.SYNTHETIC_SEED,
) -> None:
    """Write a MovieLens-shaped dataset built on the real catalogue in
    :mod:`src.catalogue`.

    The titles, years and genres are *real*; only the ratings are generated.
    They come from a rank-3 latent factor model plus user and item biases, where
    each film's item bias is seeded from its real-world regard. That buys three
    things at once: RMSE behaves like a real dataset, collaborative filtering
    genuinely beats the global-mean baseline, and the average ratings the
    interface displays are recognisable rather than random.
    """
    rng = np.random.default_rng(seed)

    frame = catalogue_frame(n_movies)
    n_movies = len(frame)
    regard = frame["regard"].to_numpy(dtype=float)
    years = frame["year"].to_numpy(dtype=float)
    votes = frame["votes"].to_numpy(dtype=float)

    movie_ids = np.arange(1, n_movies + 1)
    movies = pd.DataFrame({
        "movieId": movie_ids,
        "title": [f"{t} ({int(y)})" for t, y in zip(frame["title"], frame["year"])],
        "genres": frame["genres"].to_numpy(),
        "wiki": frame["wiki"].to_numpy(),
    })
    links = pd.DataFrame({
        "movieId": movie_ids,
        "imdbId": frame["imdbId"].to_numpy(),
        "tmdbId": np.nan,
    })

    k = 3
    user_f = rng.normal(0, 0.55, size=(n_users, k))
    item_f = rng.normal(0, 0.55, size=(n_movies, k))
    user_b = rng.normal(0, 0.35, size=n_users)
    global_mean = 3.55

    # Item bias is anchored to real-world regard (a 10-point scale mapped onto
    # the residual around the global mean) with a little noise, so the models
    # are not simply recovering a lookup table.
    item_b = (regard - regard.mean()) * 0.42 + rng.normal(0, 0.12, size=n_movies)

    # Popularity. With IMDb vote counts we use the real shape of attention -
    # log votes, because raw votes span four orders of magnitude - and only fall
    # back to a Pareto draw when there is nothing real to lean on.
    span = float(years.max() - years.min()) or 1.0
    recency = (years - years.min()) / span
    if np.isfinite(votes).all() and votes.max() > 0:
        log_votes = np.log1p(votes)
        pop = np.exp(1.6 * (log_votes - log_votes.mean()) / (log_votes.std() or 1.0))
    else:
        pop = (rng.pareto(1.4, size=n_movies) + 1.0) * np.exp(
            0.55 * (regard - regard.mean()) + 0.8 * recency
        )
    pop = pop / pop.sum()

    # Oversample, because (user, movie) collisions are dropped below and we
    # still want to land on the requested number of unique interactions.
    draws = int(n_ratings * 2.5)
    users = rng.integers(1, n_users + 1, size=draws)
    items = rng.choice(movie_ids, size=draws, p=pop)
    raw = (
        global_mean
        + user_b[users - 1]
        + item_b[items - 1]
        + np.einsum("ij,ij->i", user_f[users - 1], item_f[items - 1])
        + rng.normal(0, 0.45, size=draws)
    )
    values = np.clip(np.round(raw * 2) / 2, 0.5, 5.0)
    base_ts = 1_100_000_000
    timestamps = base_ts + rng.integers(0, 400_000_000, size=draws)

    ratings = (
        pd.DataFrame(
            {"userId": users, "movieId": items, "rating": values, "timestamp": timestamps}
        )
        .drop_duplicates(subset=["userId", "movieId"], keep="last")
        .sort_values("timestamp")
        .head(n_ratings)
        .reset_index(drop=True)
    )

    movies.to_csv(config.MOVIES_CSV, index=False)
    ratings.to_csv(config.RATINGS_CSV, index=False)
    links.to_csv(config.LINKS_CSV, index=False)
    pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"]).to_csv(
        config.TAGS_CSV, index=False
    )
    source = "imdb-simulated" if imdb.cached_catalogue() is not None else "synthetic"
    (config.DATA_DIR / ".source").write_text(source)
    logger.info(
        "Dataset written (%s): %d real films, %d users, %d ratings",
        source, len(movies), ratings.userId.nunique(), len(ratings),
    )


# ==========================================================================
# 2. Cleaning and merging
# ==========================================================================
def _extract_year(title: str) -> float:
    """Pull the trailing ``(YYYY)`` year out of a MovieLens title."""
    title = title.strip()
    if title.endswith(")") and "(" in title:
        candidate = title[title.rfind("(") + 1: -1]
        if len(candidate) == 4 and candidate.isdigit():
            return float(candidate)
    return float("nan")


def _strip_year(title: str) -> str:
    """Title without the trailing year, used for search and display."""
    title = title.strip()
    if title.endswith(")") and "(" in title:
        head = title[: title.rfind("(")].strip()
        return head or title
    return title


def _content_text_row(row: pd.Series) -> str:
    """The string the TF-IDF vectoriser consumes for one film.

    Genres are repeated so they outweigh the much noisier tag vocabulary, and a
    decade token gives the content model a weak sense of era.
    """
    genre_part = " ".join(g.replace("-", "") for g in row["genre_list"])
    decade = f"decade{int(row['year'] // 10 * 10)}" if pd.notna(row.get("year")) else ""
    keywords = row.get("keywords", "") or ""
    director = str(row.get("director", "") or "").lower().replace(" ", "")
    return f"{genre_part} {genre_part} {keywords} {decade} {director}".strip()


def clean_movies(movies: pd.DataFrame, tags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Normalise the movie catalogue.

    Adds ``year``, ``clean_title``, ``genre_list`` and ``content_text`` (the raw
    string the TF-IDF vectoriser consumes).
    """
    df = movies.copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["year"] = df["title"].map(_extract_year)
    df["clean_title"] = df["title"].map(_strip_year)
    df["genres"] = df["genres"].fillna("(no genres listed)")
    df["genre_list"] = df["genres"].str.split("|").map(
        lambda gs: [g for g in gs if g and g != "(no genres listed)"]
    )
    # Wikipedia article slug, present only for the curated catalogue. The client
    # uses it as the fast path for poster lookup and falls back to a title
    # search when it is missing (which is the case for every MovieLens row).
    if "wiki" in df.columns:
        df["wiki"] = df["wiki"].fillna("").astype(str)
    else:
        df["wiki"] = ""

    # Genres are the backbone of the content signal; user tags (when the dataset
    # ships them) add a second, much sparser vocabulary.
    keyword_map: dict[int, str] = {}
    if tags is not None and not tags.empty:
        grouped = (
            tags.dropna(subset=["tag"])
            .assign(tag=lambda t: t["tag"].astype(str).str.lower().str.replace(" ", "-"))
            .groupby("movieId")["tag"]
            .apply(lambda s: " ".join(s.unique()[:20]))
        )
        keyword_map = grouped.to_dict()
    df["keywords"] = df["movieId"].map(keyword_map).fillna("")

    df["content_text"] = df.apply(_content_text_row, axis=1)
    return df.reset_index(drop=True)


def clean_ratings(ratings: pd.DataFrame, valid_movie_ids: Iterable[int]) -> pd.DataFrame:
    """Drop malformed rows and ratings pointing at movies outside the catalogue."""
    df = ratings.copy()
    df = df.dropna(subset=["userId", "movieId", "rating"])
    df["userId"] = df["userId"].astype(int)
    df["movieId"] = df["movieId"].astype(int)
    df["rating"] = df["rating"].astype(float).clip(0.5, 5.0)
    if "timestamp" not in df.columns:
        df["timestamp"] = np.arange(len(df))
    df["timestamp"] = df["timestamp"].astype("int64")
    df = df[df["movieId"].isin(set(valid_movie_ids))]
    df = df.drop_duplicates(subset=["userId", "movieId"], keep="last")
    return df.sort_values("timestamp").reset_index(drop=True)


@dataclass
class Dataset:
    """Everything downstream code needs from the ingestion layer."""

    movies: pd.DataFrame
    ratings: pd.DataFrame
    links: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    source: str

    @property
    def n_movies(self) -> int:
        return len(self.movies)

    @property
    def n_users(self) -> int:
        return int(self.ratings["userId"].nunique())


def chronological_split(
    ratings: pd.DataFrame, test_size: float = config.TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split on time, not at random.

    The oldest ``1 - test_size`` of the interactions become the training set; the
    most recent slice is held out. Test rows whose user or movie never appears in
    training are dropped, because no model can be fairly asked about them.
    """
    df = ratings.sort_values("timestamp").reset_index(drop=True)
    cut = int(len(df) * (1.0 - test_size))
    train = df.iloc[:cut].copy()
    test = df.iloc[cut:].copy()

    known_users = set(train["userId"])
    known_items = set(train["movieId"])
    test = test[test["userId"].isin(known_users) & test["movieId"].isin(known_items)].copy()
    logger.info(
        "Chronological split: %d train / %d test (%d cold rows dropped)",
        len(train), len(test), len(df) - cut - len(test),
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_dataset(test_size: float = config.TEST_SIZE) -> Dataset:
    """Full ingestion pipeline: acquire -> load -> clean -> merge -> split."""
    source = download_data()
    movies_raw = pd.read_csv(config.MOVIES_CSV)
    ratings_raw = pd.read_csv(config.RATINGS_CSV)
    links = (
        pd.read_csv(config.LINKS_CSV)
        if config.LINKS_CSV.exists()
        else pd.DataFrame(columns=["movieId", "imdbId", "tmdbId"])
    )
    tags = pd.read_csv(config.TAGS_CSV) if config.TAGS_CSV.exists() else None

    movies = clean_movies(movies_raw, tags)
    ratings = clean_ratings(ratings_raw, movies["movieId"])

    # Merge the external-id table onto the catalogue so the API can hand TMDB ids
    # straight to the poster resolver.
    if not links.empty:
        links = links.copy()
        links["movieId"] = links["movieId"].astype(int)
        movies = movies.merge(links[["movieId", "tmdbId", "imdbId"]], on="movieId", how="left")
    else:
        movies["tmdbId"] = np.nan
        movies["imdbId"] = np.nan

    # IMDb metadata, joined on the id MovieLens already stores. Adds the IMDb
    # score, the vote count and the runtime, and upgrades the genre strings where
    # IMDb has better ones. A no-op when the dumps have not been fetched.
    movies = imdb.enrich(movies)
    for column in ("imdbRating", "imdbVotes", "runtime"):
        if column not in movies.columns:
            movies[column] = np.nan

    # Genres may have been replaced above, so the derived columns are rebuilt
    # rather than left stale.
    movies["genre_list"] = movies["genres"].fillna("").str.split("|").map(
        lambda gs: [g for g in gs if g and g != "(no genres listed)"]
    )
    movies["content_text"] = movies.apply(_content_text_row, axis=1)

    # Popularity statistics are used for candidate generation, cold start and the
    # popularity-bias report.
    stats = ratings.groupby("movieId")["rating"].agg(["count", "mean"])
    movies = movies.merge(
        stats.rename(columns={"count": "n_ratings", "mean": "avg_rating"}),
        on="movieId", how="left",
    )
    movies["n_ratings"] = movies["n_ratings"].fillna(0).astype(int)
    movies["avg_rating"] = movies["avg_rating"].fillna(0.0)

    train, test = chronological_split(ratings, test_size)
    logger.info("Catalogue: %d movies | %d users | %d ratings (source=%s)",
                len(movies), ratings["userId"].nunique(), len(ratings), source)
    return Dataset(movies=movies, ratings=ratings, links=links, train=train, test=test, source=source)
