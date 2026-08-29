"""Optional OMDb enrichment, keyed by IMDb id.

Why OMDb and not only TMDB
--------------------------
This project already knows every film's IMDb id, and OMDb is queried *by* that
id — one request with ``i=tt0111161`` returns a poster URL, a plot, the director,
the cast and the Rotten Tomatoes score. TMDB needs its own id, which the IMDb
dumps do not carry, so OMDb is the cheaper join.

The trade is quota. The free tier allows 1,000 requests a day and OMDb has no
bulk endpoint, so it is used for the **detail drawer only**, never to fill a grid
of twenty-four posters. Successful lookups are cached to disk, so the quota
accumulates into a permanent cache rather than being spent again on every
restart.

Everything here is best-effort. No key, no network, a rate-limit response, or a
malformed payload all produce ``None``; no call site needs a try/except and the
app never fails because a key is absent.

Getting a key (free, about two minutes)
---------------------------------------
    https://www.omdbapi.com/apikey.aspx   -> pick "FREE", confirm the email
    echo "OMDB_API_KEY=yourkey" >> .env
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from src import config

logger = logging.getLogger(__name__)

# OMDb writes this string instead of omitting a field, in every field, including
# the poster URL. Treating it as a value is the classic way to end up rendering
# a broken image with the alt text "N/A".
NOT_AVAILABLE = "N/A"

_lock = threading.Lock()
_cache: dict[str, dict[str, Any]] | None = None


# ==========================================================================
# Cache
# ==========================================================================
def _load_cache() -> dict[str, dict[str, Any]]:
    """Read the on-disk cache once per process."""
    global _cache
    if _cache is not None:
        return _cache
    try:
        _cache = json.loads(config.OMDB_CACHE_PATH.read_text())
    except Exception:  # missing, empty or corrupt - all mean "start fresh"
        _cache = {}
    return _cache


def _save_cache() -> None:
    """Persist the cache, ignoring any filesystem problem."""
    try:
        config.OMDB_CACHE_PATH.write_text(json.dumps(_load_cache(), indent=0))
    except Exception as exc:  # pragma: no cover - read-only volume, full disk
        logger.debug("Could not write the OMDb cache (%s)", exc)


def clear_cache() -> None:
    """Drop the cache from memory and disk. Used by tests and the CLI."""
    global _cache
    with _lock:
        _cache = {}
        config.OMDB_CACHE_PATH.unlink(missing_ok=True)


# ==========================================================================
# Fetching
# ==========================================================================
def enabled() -> bool:
    """True when an OMDb key is configured."""
    return bool(config.OMDB_API_KEY)


def _clean(value: Any) -> str | None:
    """OMDb's ``"N/A"`` and empty strings both mean "no data"."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return None if not text or text == NOT_AVAILABLE else text


def _number(value: Any) -> float | None:
    """Parse ``"8.4"`` or ``"2,900,123"`` into a number, or ``None``."""
    text = _clean(value)
    if text is None:
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def _rating_from(ratings: Any, source: str) -> str | None:
    """Pull one entry out of OMDb's ``Ratings`` list, e.g. Rotten Tomatoes."""
    if not isinstance(ratings, list):
        return None
    for entry in ratings:
        if isinstance(entry, dict) and entry.get("Source") == source:
            return _clean(entry.get("Value"))
    return None


def parse(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Normalise one OMDb response into this project's field names.

    Split out from the HTTP call so it can be tested without a network or a key.
    """
    if not isinstance(payload, dict) or payload.get("Response") == "False":
        return None

    runtime = _clean(payload.get("Runtime"))  # e.g. "142 min"
    minutes = None
    if runtime:
        head = runtime.split()[0]
        minutes = int(head) if head.isdigit() else None

    cast = _clean(payload.get("Actors"))
    return {
        "poster": _clean(payload.get("Poster")),
        "overview": _clean(payload.get("Plot")),
        "director": _clean(payload.get("Director")),
        "cast": [name.strip() for name in cast.split(",")] if cast else [],
        "runtime": minutes,
        "rated": _clean(payload.get("Rated")),
        "awards": _clean(payload.get("Awards")),
        "imdbRating": _number(payload.get("imdbRating")),
        "imdbVotes": int(_number(payload.get("imdbVotes")) or 0) or None,
        "rottenTomatoes": _rating_from(payload.get("Ratings"), "Rotten Tomatoes"),
        "metascore": _number(payload.get("Metascore")),
    }


def fetch(tconst: str) -> dict[str, Any] | None:
    """Look one film up by IMDb id, e.g. ``tt0111161``.

    Returns ``None`` when there is no key, no network, or no such film. Cached
    to disk on success, so a given film costs one request ever.
    """
    if not enabled() or not tconst:
        return None

    cache = _load_cache()
    if tconst in cache:
        return cache[tconst]

    try:
        import httpx

        with httpx.Client(timeout=config.OMDB_TIMEOUT) as client:
            resp = client.get(
                config.OMDB_BASE_URL,
                params={"apikey": config.OMDB_API_KEY, "i": tconst, "plot": "short"},
            )
        if resp.status_code == 401:
            logger.warning("OMDb rejected the API key; check OMDB_API_KEY in .env")
            return None
        if resp.status_code != 200:
            logger.debug("OMDb %s returned %s", tconst, resp.status_code)
            return None
        parsed = parse(resp.json())
    except Exception as exc:
        logger.debug("OMDb lookup failed for %s (%s)", tconst, exc)
        return None

    if parsed is None:
        return None

    with _lock:
        cache[tconst] = parsed
        _save_cache()
    return parsed


def fetch_by_title(title: str, year: int | None = None) -> dict[str, Any] | None:
    """Look a film up by title (and optionally year), for movies without an IMDb id.

    This is the fallback path for the synthetic catalogue, where no ``imdbId``
    exists. Results are cached the same way as :func:`fetch`.
    """
    if not enabled() or not title:
        return None

    cache_key = f"t:{title}:{year or ''}"
    cache = _load_cache()
    if cache_key in cache:
        return cache[cache_key]

    try:
        import httpx

        params: dict[str, Any] = {
            "apikey": config.OMDB_API_KEY,
            "t": title,
            "type": "movie",
            "plot": "short",
        }
        if year:
            params["y"] = year
        with httpx.Client(timeout=config.OMDB_TIMEOUT) as client:
            resp = client.get(config.OMDB_BASE_URL, params=params)
        if resp.status_code == 401:
            logger.warning("OMDb rejected the API key; check OMDB_API_KEY in .env")
            return None
        if resp.status_code != 200:
            logger.debug("OMDb title search for %s returned %s", title, resp.status_code)
            return None
        parsed = parse(resp.json())
    except Exception as exc:
        logger.debug("OMDb title lookup failed for %s (%s)", title, exc)
        return None

    if parsed is None:
        return None

    with _lock:
        cache[cache_key] = parsed
        _save_cache()
    return parsed


def enrich(payload: dict) -> dict:
    """Fill gaps in a movie payload from OMDb, returning it.

    Gap-filling only: a field that already has a value is never overwritten, so
    running this after TMDB tops up whatever TMDB could not supply rather than
    trampling it. Keys are always present afterwards, so the response shape does
    not change depending on whether a key is configured.
    """
    payload.setdefault("rottenTomatoes", None)
    payload.setdefault("rated", None)
    payload.setdefault("awards", None)

    imdb_id = payload.get("imdbId")
    if imdb_id is not None:
        details = fetch(f"tt{int(imdb_id):07d}")
    else:
        # Fallback: search by title + year for movies without an IMDb id
        # (e.g. the synthetic catalogue).
        title = payload.get("title") or payload.get("clean_title")
        year = payload.get("year")
        details = fetch_by_title(title, year) if title else None

    if not details:
        return payload

    for key, value in details.items():
        if value and not payload.get(key):
            payload[key] = value

    payload["enriched"] = True
    return payload
