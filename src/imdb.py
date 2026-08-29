"""IMDb as the metadata source.

What IMDb gives us, and what it does not
---------------------------------------
IMDb publishes refreshed TSV dumps every day at ``datasets.imdbws.com``, free for
personal and non-commercial use. They contain titles, years, genres, runtimes,
directors, and an **aggregate** rating per title: ``averageRating`` out of ten
and ``numVotes``.

What they do not contain is a single per-user rating. There is no ``userId``
anywhere in the IMDb corpus, so there is no user-item matrix, so collaborative
filtering has nothing to learn from. That is a property of the data, not a gap in
this module, and no amount of engineering makes it go away.

The split this project therefore uses:

* **IMDb supplies the catalogue** - which films exist, what they are called, what
  genres they belong to, how long they run, and how the world scored them.
* **MovieLens or the simulator supplies the behaviour** - who rated what, which
  is the only thing item-item CF and SVD can be trained on.

When both are present they are joined on the IMDb id: MovieLens ``links.csv``
carries ``imdbId`` for every film, and ``tconst = "tt" + str(imdbId).zfill(7)``.
That combination is the best of both - real users rating real films, described
with IMDb's metadata rather than MovieLens's thinner genre strings.

Scraping
--------
This module only ever reads the published dumps. It does not fetch
``imdb.com`` pages, which IMDb's terms of use prohibit.
"""

from __future__ import annotations

import csv
import gzip
import logging
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# IMDb writes this sentinel instead of leaving a field empty.
NULL_SENTINEL = "\\N"

BASICS_COLUMNS = [
    "tconst", "titleType", "primaryTitle", "originalTitle",
    "isAdult", "startYear", "endYear", "runtimeMinutes", "genres",
]


# ==========================================================================
# 1. Acquiring the dumps
# ==========================================================================
def dump_path(key: str) -> Path:
    """Local path for one IMDb dump, e.g. ``data/imdb/title.basics.tsv.gz``."""
    return config.IMDB_DIR / config.IMDB_FILES[key]


def download_dump(key: str, force: bool = False) -> Path:
    """Fetch one IMDb dump if it is not already on disk.

    Raises
    ------
    RuntimeError
        If the download fails. Callers are expected to catch this and fall back;
        nothing in this project treats IMDb as mandatory.
    """
    dest = dump_path(key)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        logger.info("IMDb %s already downloaded (%.1f MB)", key, dest.stat().st_size / 1e6)
        return dest

    url = config.IMDB_BASE_URL + config.IMDB_FILES[key]
    logger.info("Downloading IMDb %s from %s ...", key, url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=config.DOWNLOAD_TIMEOUT) as resp, \
                tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp.replace(dest)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"could not download IMDb {key}: {exc}") from exc

    logger.info("IMDb %s saved (%.1f MB)", key, dest.stat().st_size / 1e6)
    return dest


def _read_tsv(path: Path, usecols: list[str] | None = None, chunksize: int | None = None):
    """Read one IMDb TSV.

    Two details matter and both bite silently if missed: the files use ``\\N``
    for nulls, and film titles contain unescaped double quotes, so quoting has to
    be switched off or pandas swallows whole rows.
    """
    return pd.read_csv(
        path,
        sep="\t",
        usecols=usecols,
        na_values=[NULL_SENTINEL],
        keep_default_na=False,
        quoting=csv.QUOTE_NONE,
        dtype=str,
        chunksize=chunksize,
        compression="gzip" if path.suffix == ".gz" else None,
        on_bad_lines="skip",
    )


# ==========================================================================
# 2. Parsing
# ==========================================================================
def load_ratings_table(path: Path | None = None) -> pd.DataFrame:
    """``title.ratings`` as ``tconst | imdbRating | imdbVotes``.

    Small enough (~1.5M rows) to read whole, and reading it first lets the vote
    filter be applied to ``title.basics`` while streaming, which is what keeps
    peak memory at a few hundred megabytes instead of several gigabytes.
    """
    path = path or dump_path("ratings")
    df = _read_tsv(path, usecols=["tconst", "averageRating", "numVotes"])
    df = df.rename(columns={"averageRating": "imdbRating", "numVotes": "imdbVotes"})
    df["imdbRating"] = pd.to_numeric(df["imdbRating"], errors="coerce")
    df["imdbVotes"] = pd.to_numeric(df["imdbVotes"], errors="coerce")
    return df.dropna(subset=["imdbRating", "imdbVotes"])


def translate_genres(raw: str | float) -> str:
    """IMDb's comma-separated genres to the pipe-separated MovieLens vocabulary.

    Genres outside the mapping (``Short``, ``Reality-TV``, ``Game-Show`` ...) are
    dropped rather than invented, so the content model keeps one vocabulary and
    the mood filters keep working.
    """
    if not isinstance(raw, str) or not raw:
        return ""
    mapped = [config.IMDB_GENRE_MAP.get(g.strip()) for g in raw.split(",")]
    kept = [g for g in mapped if g]
    return "|".join(dict.fromkeys(kept))


def stream_movies(
    ratings: pd.DataFrame,
    path: Path | None = None,
    min_votes: int = config.IMDB_MIN_VOTES,
    min_year: int = config.IMDB_MIN_YEAR,
    chunksize: int = config.IMDB_CHUNK_ROWS,
) -> pd.DataFrame:
    """Stream ``title.basics`` and keep the feature films worth recommending.

    Filters, in the order they cut the most: only ``titleType == "movie"``, then
    the vote floor, then adult titles, missing years and titles that map to no
    usable genre. IMDb holds roughly 700,000 features, the large majority with a
    handful of votes and no signal in them.
    """
    path = path or dump_path("basics")
    keep_ids = set(ratings.loc[ratings["imdbVotes"] >= min_votes, "tconst"])
    logger.info("%d titles clear the %d-vote floor", len(keep_ids), min_votes)

    frames: list[pd.DataFrame] = []
    scanned = 0
    for chunk in _read_tsv(path, usecols=BASICS_COLUMNS, chunksize=chunksize):
        scanned += len(chunk)
        chunk = chunk[
            (chunk["titleType"] == "movie")
            & (chunk["isAdult"] == "0")
            & (chunk["tconst"].isin(keep_ids))
        ]
        if not chunk.empty:
            frames.append(chunk)

    logger.info("Scanned %d IMDb titles, kept %d",
                scanned, sum(len(f) for f in frames))
    if not frames:
        return pd.DataFrame(columns=BASICS_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    df["year"] = pd.to_numeric(df["startYear"], errors="coerce")
    df["runtime"] = pd.to_numeric(df["runtimeMinutes"], errors="coerce")
    df["genres"] = df["genres"].map(translate_genres)
    df = df[(df["year"] >= min_year) & (df["genres"] != "")]
    return df.dropna(subset=["year"]).reset_index(drop=True)


def attach_directors(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``director`` column from ``title.crew`` + ``name.basics``.

    Optional and off by default: it costs another ~300 MB of download for one
    extra content-text token per film.
    """
    try:
        crew = _read_tsv(download_dump("crew"), usecols=["tconst", "directors"])
        names = _read_tsv(download_dump("names"), usecols=["nconst", "primaryName"])
    except Exception as exc:
        logger.warning("Director enrichment skipped (%s)", exc)
        df["director"] = ""
        return df

    crew = crew[crew["tconst"].isin(set(df["tconst"]))].copy()
    crew["nconst"] = crew["directors"].fillna("").str.split(",").str[0]
    lookup = names.set_index("nconst")["primaryName"]
    crew["director"] = crew["nconst"].map(lookup).fillna("")
    return df.merge(crew[["tconst", "director"]], on="tconst", how="left")


# ==========================================================================
# 3. Building the catalogue
# ==========================================================================
def build_catalogue(
    min_votes: int = config.IMDB_MIN_VOTES,
    max_titles: int = config.IMDB_MAX_TITLES,
    include_crew: bool = config.IMDB_INCLUDE_CREW,
    force: bool = False,
) -> pd.DataFrame:
    """Download, parse and cache an IMDb film catalogue.

    Returns
    -------
    DataFrame with ``tconst, title, year, genres, runtime, imdbRating,
    imdbVotes`` (and ``director`` when ``include_crew``), ordered by votes
    descending and capped at ``max_titles``.
    """
    if config.IMDB_CATALOGUE_CSV.exists() and not force:
        cached = pd.read_csv(config.IMDB_CATALOGUE_CSV)
        logger.info("IMDb catalogue loaded from cache: %d films", len(cached))
        return cached

    ratings = load_ratings_table(download_dump("ratings", force=force))
    movies = stream_movies(ratings, download_dump("basics", force=force), min_votes=min_votes)
    if movies.empty:
        raise RuntimeError("no IMDb titles survived filtering")

    df = movies.merge(ratings, on="tconst", how="inner")
    df = df.rename(columns={"primaryTitle": "title"})
    df = df.sort_values("imdbVotes", ascending=False).head(max_titles)

    if include_crew:
        df = attach_directors(df)

    columns = ["tconst", "title", "year", "genres", "runtime", "imdbRating", "imdbVotes"]
    if "director" in df.columns:
        columns.append("director")
    df = df[columns].reset_index(drop=True)
    df["year"] = df["year"].astype(int)

    config.IMDB_CATALOGUE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.IMDB_CATALOGUE_CSV, index=False)
    logger.info("IMDb catalogue built: %d films, %d..%d, cached at %s",
                len(df), df["year"].min(), df["year"].max(), config.IMDB_CATALOGUE_CSV)
    return df


def cached_catalogue() -> pd.DataFrame | None:
    """The cached catalogue if one exists, else ``None``. Never downloads."""
    if not config.IMDB_CATALOGUE_CSV.exists():
        return None
    try:
        df = pd.read_csv(config.IMDB_CATALOGUE_CSV)
        return df if not df.empty else None
    except Exception as exc:  # pragma: no cover - corrupt cache
        logger.warning("Ignoring unreadable IMDb cache (%s)", exc)
        return None


# ==========================================================================
# 4. Joining to MovieLens
# ==========================================================================
def tconst_from_imdb_id(imdb_id) -> str | None:
    """MovieLens stores ``114709``; IMDb uses ``tt0114709``."""
    if imdb_id is None or (isinstance(imdb_id, float) and np.isnan(imdb_id)):
        return None
    try:
        return "tt" + str(int(imdb_id)).zfill(7)
    except (TypeError, ValueError):
        return None


def enrich(movies: pd.DataFrame, catalogue: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach IMDb columns to a MovieLens-shaped catalogue, joining on the id.

    Adds ``tconst``, ``imdbRating``, ``imdbVotes`` and ``runtime``. Rows with no
    IMDb match keep NaN rather than being dropped - a film missing from the
    dump is still perfectly recommendable, it just shows no IMDb score.

    IMDb genres replace MovieLens genres **only where IMDb has some**, because
    IMDb's are consistently richer and MovieLens's ``(no genres listed)`` rows
    are otherwise invisible to the content model.
    """
    catalogue = catalogue if catalogue is not None else cached_catalogue()
    if catalogue is None or "imdbId" not in movies.columns:
        return movies

    df = movies.copy()
    df["tconst"] = df["imdbId"].map(tconst_from_imdb_id)

    cols = ["tconst", "imdbRating", "imdbVotes", "runtime", "genres"]
    right = catalogue[[c for c in cols if c in catalogue.columns]].rename(
        columns={"genres": "imdb_genres"}
    )
    df = df.merge(right, on="tconst", how="left")

    if "imdb_genres" in df.columns:
        replace = df["imdb_genres"].notna() & (df["imdb_genres"] != "")
        df.loc[replace, "genres"] = df.loc[replace, "imdb_genres"]
        df = df.drop(columns=["imdb_genres"])

    matched = int(df["imdbRating"].notna().sum())
    logger.info("IMDb enrichment matched %d/%d films (%.0f%%)",
                matched, len(df), 100 * matched / max(len(df), 1))
    return df


def to_movielens_frames(catalogue: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert an IMDb catalogue into ``movies``/``links`` frames.

    Used when IMDb is the *only* source available: it provides the catalogue and
    the ratings are simulated on top of it. ``movieId`` is a dense 1..n index,
    because everything downstream indexes matrices by position.
    """
    df = catalogue.reset_index(drop=True)
    movie_ids = np.arange(1, len(df) + 1)
    movies = pd.DataFrame({
        "movieId": movie_ids,
        "title": [f"{t} ({y})" for t, y in zip(df["title"], df["year"])],
        "genres": df["genres"],
    })
    links = pd.DataFrame({
        "movieId": movie_ids,
        "imdbId": df["tconst"].str.removeprefix("tt").astype(int),
        "tmdbId": np.nan,
    })
    return movies, links


# ==========================================================================
# CLI: python -m src.imdb [--min-votes N] [--max-titles N] [--crew] [--force]
# ==========================================================================
def main() -> None:  # pragma: no cover - thin CLI wrapper
    import argparse

    parser = argparse.ArgumentParser(description="Download and cache an IMDb film catalogue.")
    parser.add_argument("--min-votes", type=int, default=config.IMDB_MIN_VOTES)
    parser.add_argument("--max-titles", type=int, default=config.IMDB_MAX_TITLES)
    parser.add_argument("--crew", action="store_true", help="also fetch director names (+300 MB)")
    parser.add_argument("--force", action="store_true", help="re-download and rebuild")
    args = parser.parse_args()

    config.setup_logging()
    df = build_catalogue(
        min_votes=args.min_votes,
        max_titles=args.max_titles,
        include_crew=args.crew,
        force=args.force,
    )
    print(f"\n{len(df)} films cached at {config.IMDB_CATALOGUE_CSV}\n")
    print(df.head(15).to_string(index=False))


if __name__ == "__main__":  # pragma: no cover
    main()
