"""Optional TasteDive enrichment: an outside opinion on what is similar.

How this differs from OMDb and TMDB
-----------------------------------
Those return *metadata* about one film — a poster, a plot, a runtime. TasteDive
returns *other films people also liked*. That is a recommendation signal, not a
description, and it comes from human curation rather than from this project's
rating matrix.

Which makes it useful for the two things the trained models are worst at:

* **Cold-start items.** A film nobody in the matrix has rated has no co-rating
  neighbours at all. TasteDive still has an opinion about it.
* **An outside benchmark.** The comparison view can put an external, differently
  sourced list next to the model's own and report the overlap. Low overlap is
  informative rather than embarrassing — the two are measuring different things.

It is deliberately **never blended into the model scores**. Mixing an external
service into `hybrid` would make the evaluation table meaningless: RMSE and
NDCG@10 are computed offline against a held-out split, and a network call cannot
participate in that. TasteDive is presented as its own labelled source.

The awkward part: string matching
---------------------------------
TasteDive returns titles as free text, with no IMDb id and no year. Mapping
"The Dark Knight" back to a catalogue row is a fuzzy match, and against a
173-film catalogue most suggestions will simply not exist locally. Both facts
are reported rather than hidden — :func:`resolve` returns the misses alongside
the hits, and the UI says how many were dropped.

Getting a key (free)
--------------------
    https://tastedive.com/account/api_access
    echo "TASTEDIVE_API_KEY=yourkey" >> .env
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from src import config

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_cache: dict[str, list[dict[str, Any]]] | None = None


# ==========================================================================
# Cache
# ==========================================================================
def _load_cache() -> dict[str, list[dict[str, Any]]]:
    """Read the on-disk cache once per process."""
    global _cache
    if _cache is not None:
        return _cache
    try:
        _cache = json.loads(config.TASTEDIVE_CACHE_PATH.read_text())
    except Exception:  # missing, empty or corrupt all mean "start fresh"
        _cache = {}
    return _cache


def _save_cache() -> None:
    try:
        config.TASTEDIVE_CACHE_PATH.write_text(json.dumps(_load_cache(), indent=0))
    except Exception as exc:  # pragma: no cover - read-only volume, full disk
        logger.debug("Could not write the TasteDive cache (%s)", exc)


def clear_cache() -> None:
    """Drop the cache from memory and disk. Used by tests and the CLI."""
    global _cache
    with _lock:
        _cache = {}
        config.TASTEDIVE_CACHE_PATH.unlink(missing_ok=True)


# ==========================================================================
# Parsing
# ==========================================================================
def _get(mapping: Any, *names: str) -> Any:
    """Fetch the first present key out of several spellings.

    TasteDive has shipped both ``{"Similar": {"Results": [{"Name": ...}]}}`` and
    an all-lowercase variant. Rather than betting on which one the account is
    served, both are accepted — the cost is one helper and the alternative is a
    silent empty list when they change it again.
    """
    if not isinstance(mapping, dict):
        return None
    for name in names:
        if name in mapping:
            return mapping[name]
    lowered = {k.lower(): v for k, v in mapping.items()}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def parse(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalise a TasteDive response into a list of suggestions.

    Each item is ``{name, teaser, wikipedia, youtube}``; missing fields are
    ``None``. Anything that is not a movie is dropped — asking for films can
    still return a book or a band.
    """
    similar = _get(payload, "Similar", "similar")
    results = _get(similar, "Results", "results") or []
    if not isinstance(results, list):
        return []

    out: list[dict[str, Any]] = []
    for entry in results:
        if not isinstance(entry, dict):
            continue
        kind = _get(entry, "Type", "type")
        if kind and str(kind).lower() != "movie":
            continue
        name = _get(entry, "Name", "name")
        if not name:
            continue
        out.append({
            "name": str(name).strip(),
            "teaser": _get(entry, "wTeaser", "teaser") or None,
            "wikipedia": _get(entry, "wUrl", "wUrl", "wikipedia") or None,
            "youtube": _get(entry, "yUrl", "youtube") or None,
        })
    return out


def wiki_slug(url: str | None) -> str | None:
    """Turn a Wikipedia URL from TasteDive into the slug the poster client wants.

    ``https://en.wikipedia.org/wiki/The_Prestige_(film)`` -> ``The_Prestige_(film)``.
    Worth doing: it is a *verified* slug, better than the title guess the client
    would otherwise fall back to.
    """
    if not url or "/wiki/" not in url:
        return None
    slug = url.rsplit("/wiki/", 1)[-1].split("#", 1)[0].split("?", 1)[0]
    return slug or None


# ==========================================================================
# Fetching
# ==========================================================================
def enabled() -> bool:
    """True when a TasteDive key is configured."""
    return bool(config.TASTEDIVE_API_KEY)


def fetch_similar(title: str, limit: int = config.TASTEDIVE_LIMIT) -> list[dict[str, Any]]:
    """Films TasteDive considers similar to ``title``.

    Returns an empty list when there is no key, no network, or no match. Results
    are cached to disk, so the rate limit is spent once per title ever rather
    than once per page view.
    """
    if not enabled() or not title:
        return []

    key = f"{title.lower()}::{limit}"
    cache = _load_cache()
    if key in cache:
        return cache[key]

    try:
        import httpx

        with httpx.Client(timeout=config.TASTEDIVE_TIMEOUT) as client:
            resp = client.get(
                config.TASTEDIVE_BASE_URL,
                params={
                    "q": title,
                    "type": "movie",
                    "info": 1,          # include the teaser and the Wikipedia URL
                    "limit": int(limit),
                    "k": config.TASTEDIVE_API_KEY,
                },
            )
        if resp.status_code == 401:
            logger.warning("TasteDive rejected the API key; check TASTEDIVE_API_KEY in .env")
            return []
        if resp.status_code == 429:
            logger.warning("TasteDive rate limit reached; serving what is cached")
            return []
        if resp.status_code != 200:
            logger.debug("TasteDive returned %s for %r", resp.status_code, title)
            return []
        results = parse(resp.json())
    except Exception as exc:
        logger.debug("TasteDive lookup failed for %r (%s)", title, exc)
        return []

    with _lock:
        cache[key] = results
        _save_cache()
    return results


# ==========================================================================
# Mapping back onto the catalogue
# ==========================================================================
def resolve(engine, suggestions: list[dict[str, Any]], n: int | None = None) -> dict:
    """Match TasteDive's free-text titles against the local catalogue.

    Uses the engine's fuzzy resolver in **strict** mode: whole-string similarity
    at a high cutoff, rather than the forgiving partial matching the search box
    uses. That matters here - with partial matching "Primer" resolves happily to
    "Oppenheimer", and the wrong film ends up wearing someone else's teaser.

    Returns
    -------
    dict with ``items`` (catalogue payloads, each carrying TasteDive's teaser as
    the reason) and ``unmatched`` (the titles that are not in this catalogue).
    The misses are returned rather than swallowed: against a small catalogue most
    suggestions will not exist locally, and hiding that would make the feature
    look better than it is.
    """
    items: list[dict] = []
    unmatched: list[str] = []
    seen: set[int] = set()

    for suggestion in suggestions:
        # strict: these titles come from a service, not from a keyboard.
        idx = engine._resolve_movie(suggestion["name"], strict=True)
        if idx is None:
            unmatched.append(suggestion["name"])
            continue
        if idx in seen:
            continue
        seen.add(idx)

        payload = engine.payload(idx, reason=suggestion.get("teaser") or "Suggested by TasteDive")
        slug = wiki_slug(suggestion.get("wikipedia"))
        if slug:
            # A verified slug beats the title search the poster client would
            # otherwise fall back to.
            payload["wiki"] = slug
        items.append(payload)
        if n and len(items) >= n:
            break

    return {"items": items, "unmatched": unmatched}


def similar_to(engine, title_or_id: str | int, n: int | None = None) -> dict:
    """End to end: catalogue film in, TasteDive's take on it out."""
    idx = engine._resolve_movie(title_or_id)
    if idx is None:
        return {"query": str(title_or_id), "enabled": enabled(), "returned": 0,
                "items": [], "unmatched": []}

    title = str(engine.store.movies.iloc[idx]["clean_title"])
    suggestions = fetch_similar(title)
    resolved = resolve(engine, suggestions, n)
    return {
        "query": title,
        "enabled": enabled(),
        "returned": len(suggestions),
        **resolved,
    }