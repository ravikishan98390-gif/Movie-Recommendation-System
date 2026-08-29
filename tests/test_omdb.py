"""OMDb client tests.

No key and no network here, so these drive :func:`src.omdb.parse` and
:func:`src.omdb.enrich` directly with recorded-shape payloads. The parts worth
testing are the ones that fail quietly in production: OMDb's ``"N/A"`` sentinel
appearing in *any* field including the poster URL, the free tier's small quota
making the disk cache load-bearing, and enrichment overwriting data that a
previous source already supplied correctly.
"""

from __future__ import annotations

import json

import pytest

from src import config, omdb


# A response in OMDb's real shape, with N/A scattered where it really appears.
FULL = {
    "Title": "The Shawshank Redemption",
    "Year": "1994",
    "Rated": "R",
    "Runtime": "142 min",
    "Genre": "Drama",
    "Director": "Frank Darabont",
    "Actors": "Tim Robbins, Morgan Freeman, Bob Gunton",
    "Plot": "Two imprisoned men bond over a number of years.",
    "Poster": "https://m.media-amazon.com/images/M/example.jpg",
    "Ratings": [
        {"Source": "Internet Movie Database", "Value": "9.3/10"},
        {"Source": "Rotten Tomatoes", "Value": "89%"},
        {"Source": "Metacritic", "Value": "82/100"},
    ],
    "Metascore": "82",
    "imdbRating": "9.3",
    "imdbVotes": "2,900,123",
    "imdbID": "tt0111161",
    "Awards": "Nominated for 7 Oscars.",
    "Response": "True",
}

SPARSE = {
    "Title": "Some Obscure Film",
    "Rated": "N/A",
    "Runtime": "N/A",
    "Director": "N/A",
    "Actors": "N/A",
    "Plot": "N/A",
    "Poster": "N/A",
    "Ratings": [],
    "Metascore": "N/A",
    "imdbRating": "N/A",
    "imdbVotes": "N/A",
    "Awards": "N/A",
    "Response": "True",
}


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Never touch the real cache file."""
    monkeypatch.setattr(config, "OMDB_CACHE_PATH", tmp_path / "omdb_cache.json")
    omdb.clear_cache()
    yield
    omdb.clear_cache()


# -------------------------------------------------------------------- parsing
def test_parses_a_full_response():
    out = omdb.parse(FULL)
    assert out["director"] == "Frank Darabont"
    assert out["cast"] == ["Tim Robbins", "Morgan Freeman", "Bob Gunton"]
    assert out["runtime"] == 142
    assert out["imdbRating"] == pytest.approx(9.3)
    assert out["imdbVotes"] == 2_900_123      # comma-separated in the source
    assert out["rottenTomatoes"] == "89%"
    assert out["metascore"] == pytest.approx(82.0)


@pytest.mark.parametrize(
    "field", ["poster", "overview", "director", "runtime", "imdbRating",
              "imdbVotes", "rated", "awards", "metascore"],
)
def test_na_sentinel_becomes_none_not_the_string(field):
    """A poster of "N/A" rendered as a URL is a broken image on every card."""
    out = omdb.parse(SPARSE)
    assert out[field] is None, f"{field} kept OMDb's N/A sentinel"


def test_na_cast_becomes_an_empty_list_not_a_list_containing_na():
    assert omdb.parse(SPARSE)["cast"] == []


def test_failed_lookup_returns_none():
    assert omdb.parse({"Response": "False", "Error": "Movie not found!"}) is None
    assert omdb.parse("not a dict") is None


def test_missing_rating_source_is_none():
    payload = dict(FULL, Ratings=[{"Source": "Internet Movie Database", "Value": "9.3/10"}])
    assert omdb.parse(payload)["rottenTomatoes"] is None


# ------------------------------------------------------------------ disabled
def test_fetch_is_a_no_op_without_a_key(monkeypatch):
    monkeypatch.setattr(config, "OMDB_API_KEY", None)
    assert omdb.enabled() is False
    assert omdb.fetch("tt0111161") is None


def test_enrich_without_a_key_still_normalises_the_shape(monkeypatch):
    """The response shape must not depend on whether a key is configured."""
    monkeypatch.setattr(config, "OMDB_API_KEY", None)
    out = omdb.enrich({"movieId": 1, "imdbId": 111161})
    assert out["rottenTomatoes"] is None
    assert "rated" in out and "awards" in out


def test_enrich_without_an_imdb_id_does_nothing(monkeypatch):
    monkeypatch.setattr(config, "OMDB_API_KEY", "test-key")
    out = omdb.enrich({"movieId": 1, "imdbId": None})
    assert out["movieId"] == 1


# ----------------------------------------------------------------- enriching
def test_enrich_fills_gaps_but_never_overwrites(monkeypatch):
    """IMDb dumps already gave us a runtime; OMDb must not clobber it."""
    monkeypatch.setattr(config, "OMDB_API_KEY", "test-key")
    monkeypatch.setattr(omdb, "fetch", lambda tconst: omdb.parse(FULL))

    payload = {
        "movieId": 1,
        "imdbId": 111161,
        "runtime": 999,          # already known, deliberately different
        "overview": None,        # gap
        "director": "",          # falsy, counts as a gap
    }
    out = omdb.enrich(payload)

    assert out["runtime"] == 999, "an existing value was overwritten"
    assert out["overview"].startswith("Two imprisoned men")
    assert out["director"] == "Frank Darabont"
    assert out["rottenTomatoes"] == "89%"


def test_enrich_builds_the_padded_tconst(monkeypatch):
    """MovieLens stores 111161; OMDb needs tt0111161."""
    seen = {}
    monkeypatch.setattr(config, "OMDB_API_KEY", "test-key")
    monkeypatch.setattr(omdb, "fetch", lambda tconst: seen.setdefault("id", tconst) and None)

    omdb.enrich({"imdbId": 111161})
    assert seen["id"] == "tt0111161"


# -------------------------------------------------------------------- cache
def test_successful_lookups_are_cached_to_disk(monkeypatch):
    """The free tier allows 1,000 requests a day, so the cache is load-bearing."""
    monkeypatch.setattr(config, "OMDB_API_KEY", "test-key")
    calls = []

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            calls.append(1)
            return FULL

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, *args, **kwargs):
            return FakeResponse()

    import httpx

    monkeypatch.setattr(httpx, "Client", FakeClient)

    first = omdb.fetch("tt0111161")
    second = omdb.fetch("tt0111161")

    assert first == second
    assert len(calls) == 1, "the second lookup should have been served from cache"
    assert config.OMDB_CACHE_PATH.exists()
    assert "tt0111161" in json.loads(config.OMDB_CACHE_PATH.read_text())


def test_a_corrupt_cache_file_is_survivable(monkeypatch):
    config.OMDB_CACHE_PATH.write_text("{ this is not json")
    omdb._cache = None  # force a reload
    monkeypatch.setattr(config, "OMDB_API_KEY", None)
    assert omdb.fetch("tt0111161") is None  # no crash
