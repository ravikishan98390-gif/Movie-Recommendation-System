"""Optional TMDB enrichment.

Everything here is best-effort. If ``TMDB_API_KEY`` is missing from ``.env``, if
the network is down, or if TMDB returns anything unexpected, the functions return
``None`` and the UI falls back to a generated placeholder card. No call site ever
needs a try/except, and the app never crashes because a key is absent.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from src import config

logger = logging.getLogger(__name__)

_BASE = "https://api.themoviedb.org/3"


def enabled() -> bool:
    """True when a TMDB key is configured."""
    return bool(config.TMDB_API_KEY)


@lru_cache(maxsize=2048)
def fetch_details(tmdb_id: int) -> dict[str, Any] | None:
    """Poster, overview, cast and director for one TMDB id, or ``None``.

    Results are cached in-process; TMDB is only ever hit once per movie per
    server lifetime.
    """
    if not enabled() or not tmdb_id:
        return None
    try:
        import httpx

        with httpx.Client(timeout=config.TMDB_TIMEOUT) as client:
            resp = client.get(
                f"{_BASE}/movie/{int(tmdb_id)}",
                params={"api_key": config.TMDB_API_KEY, "append_to_response": "credits"},
            )
            if resp.status_code != 200:
                logger.debug("TMDB %s returned %s", tmdb_id, resp.status_code)
                return None
            data = resp.json()
    except Exception as exc:  # network, json, import - all non-fatal
        logger.debug("TMDB lookup failed for %s: %s", tmdb_id, exc)
        return None

    credits = data.get("credits") or {}
    cast = [c.get("name") for c in (credits.get("cast") or [])[:6] if c.get("name")]
    director = next(
        (c.get("name") for c in (credits.get("crew") or []) if c.get("job") == "Director"), None
    )
    poster_path = data.get("poster_path")
    return {
        "poster": f"{config.TMDB_IMAGE_BASE}{poster_path}" if poster_path else None,
        "backdrop": (
            f"{config.TMDB_IMAGE_BASE}{data['backdrop_path']}" if data.get("backdrop_path") else None
        ),
        "overview": data.get("overview") or None,
        "runtime": data.get("runtime"),
        "tagline": data.get("tagline") or None,
        "cast": cast,
        "director": director,
    }


def enrich(payload: dict) -> dict:
    """Attach TMDB fields to a movie payload, returning it.

    TMDB only ever *fills gaps*. Fields the payload already carries - notably
    ``runtime``, which IMDb supplies - are left alone unless TMDB has a real
    value for them, because a missing key would otherwise blank out data that
    was already correct.
    """
    details = fetch_details(payload.get("tmdbId") or 0) if enabled() else None
    details = details or {}

    payload.setdefault("runtime", None)
    for key in ("poster", "overview", "cast", "director", "tagline"):
        payload.setdefault(key, [] if key == "cast" else None)

    for key, value in details.items():
        if value:  # empty string, empty list, None and 0 all mean "no data"
            payload[key] = value

    payload["enriched"] = bool(details)
    return payload
