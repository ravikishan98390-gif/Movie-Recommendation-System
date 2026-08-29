"""Keyless movie artwork via Apple's iTunes Search API.

Wikipedia's pageimage endpoint usually omits film posters (they are fair-use
and the API hides them). iTunes ships commercial artwork with CORS and no key,
so it is the reliable source when TMDB/OMDb are not configured.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache

import httpx

logger = logging.getLogger(__name__)

ITUNES = "https://itunes.apple.com/search"


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def upscale(url: str) -> str:
    """Ask Apple for a poster-sized thumb rather than the 100px search icon."""
    return re.sub(r"\d+x\d+bb", "600x900bb", url)


def _score(result: dict, title: str, year: int | None) -> int:
    name = _norm(result.get("trackName") or result.get("collectionName") or "")
    want = _norm(title)
    if not name or not result.get("artworkUrl100"):
        return -1
    score = 0
    if name == want:
        score += 12
    elif want in name or name in want:
        score += 6
    else:
        overlap = set(want.split()) & set(name.split())
        if len(overlap) >= 2:
            score += 3
        else:
            return -1
    if year:
        released = str(result.get("releaseDate") or "")[:4]
        if released.isdigit():
            delta = abs(int(released) - int(year))
            if delta == 0:
                score += 8
            elif delta == 1:
                score += 3
    return score


def _pick(payload: dict, title: str, year: int | None) -> str | None:
    rows = payload.get("results") or []
    best_url = None
    best_score = 0
    for row in rows:
        score = _score(row, title, year)
        if score > best_score:
            best_score = score
            best_url = row.get("artworkUrl100")
    if not best_url and rows:
        first = next((r.get("artworkUrl100") for r in rows if r.get("artworkUrl100")), None)
        best_url = first
    return upscale(best_url) if best_url else None


@lru_cache(maxsize=1024)
def poster_url(title: str, year: int | None = None) -> str | None:
    """Return a poster URL for ``title``, or None if Apple has no match."""
    title = (title or "").strip()
    if not title:
        return None
    terms = [f"{title} {year}" if year else title, title]
    seen: set[str] = set()
    try:
        with httpx.Client(timeout=7.0, follow_redirects=True) as client:
            for term in terms:
                if term in seen:
                    continue
                seen.add(term)
                res = client.get(
                    ITUNES,
                    params={"term": term, "media": "movie", "entity": "movie", "limit": 8},
                )
                if res.status_code != 200:
                    continue
                url = _pick(res.json(), title, year)
                if url:
                    return url
    except Exception:
        logger.debug("iTunes artwork lookup failed for %s (%s)", title, year, exc_info=True)
    return None
