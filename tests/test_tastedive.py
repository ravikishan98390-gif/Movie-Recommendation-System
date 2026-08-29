"""TasteDive client tests.

No key and no network here, so these drive the parser and the catalogue
resolver directly. The interesting failures are all in the seams:

* TasteDive has shipped two different key casings for the same response, so
  parsing is tested against both;
* asking for movies can still return a band or a book;
* and the titles come back as free text with no id and no year, so matching them
  onto a 173-film catalogue is fuzzy and mostly *misses* — which the code has to
  report rather than hide.
"""

from __future__ import annotations

import json

import pytest

from src import config, tastedive


TITLE_CASED = {
    "Similar": {
        "Info": [{"Name": "Inception", "Type": "movie"}],
        "Results": [
            {
                "Name": "The Prestige",
                "Type": "movie",
                "wTeaser": "Two magicians engage in a bitter rivalry.",
                "wUrl": "https://en.wikipedia.org/wiki/The_Prestige_(film)",
                "yUrl": "https://www.youtube.com/watch?v=example",
            },
            {"Name": "Memento", "Type": "movie", "wTeaser": "A man with amnesia."},
        ],
    }
}

LOWER_CASED = {
    "similar": {
        "info": [{"name": "Inception", "type": "movie"}],
        "results": [
            {"name": "The Prestige", "type": "movie", "wTeaser": "Rival magicians."},
            {"name": "Memento", "type": "movie"},
        ],
    }
}

MIXED_TYPES = {
    "Similar": {
        "Results": [
            {"Name": "The Prestige", "Type": "movie"},
            {"Name": "Hans Zimmer", "Type": "music"},
            {"Name": "The Three-Body Problem", "Type": "book"},
        ]
    }
}


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TASTEDIVE_CACHE_PATH", tmp_path / "tastedive_cache.json")
    tastedive.clear_cache()
    yield
    tastedive.clear_cache()


# -------------------------------------------------------------------- parsing
@pytest.mark.parametrize("payload", [TITLE_CASED, LOWER_CASED], ids=["TitleCase", "lowercase"])
def test_both_key_casings_parse_identically(payload):
    """TasteDive has shipped both spellings; neither should return an empty list."""
    out = tastedive.parse(payload)
    assert [item["name"] for item in out] == ["The Prestige", "Memento"]


def test_non_movie_results_are_dropped():
    out = tastedive.parse(MIXED_TYPES)
    assert [item["name"] for item in out] == ["The Prestige"]


def test_teaser_and_links_are_carried_through():
    item = tastedive.parse(TITLE_CASED)[0]
    assert item["teaser"].startswith("Two magicians")
    assert item["wikipedia"].endswith("The_Prestige_(film)")
    assert item["youtube"]


def test_missing_optional_fields_become_none():
    item = tastedive.parse(TITLE_CASED)[1]
    assert item["wikipedia"] is None
    assert item["youtube"] is None


@pytest.mark.parametrize(
    "payload", [{}, {"Similar": {}}, {"Similar": {"Results": "not a list"}}, "not a dict"],
)
def test_malformed_payloads_return_an_empty_list(payload):
    assert tastedive.parse(payload) == []


# ---------------------------------------------------------------- wiki slugs
@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://en.wikipedia.org/wiki/The_Prestige_(film)", "The_Prestige_(film)"),
        ("https://en.wikipedia.org/wiki/Memento_(film)#Plot", "Memento_(film)"),
        ("https://tastedive.com/movies/the-prestige", None),
        (None, None),
        ("", None),
    ],
)
def test_wiki_slug_extraction(url, expected):
    assert tastedive.wiki_slug(url) == expected


# ------------------------------------------------------------------ disabled
def test_fetch_is_a_no_op_without_a_key(monkeypatch):
    monkeypatch.setattr(config, "TASTEDIVE_API_KEY", None)
    assert tastedive.enabled() is False
    assert tastedive.fetch_similar("Inception") == []


def test_similar_to_reports_disabled_rather_than_failing(engine, monkeypatch):
    monkeypatch.setattr(config, "TASTEDIVE_API_KEY", None)
    movie_id = int(engine.store.movies.iloc[0]["movieId"])
    out = tastedive.similar_to(engine, movie_id)
    assert out["enabled"] is False
    assert out["items"] == []


def test_unknown_movie_id_does_not_raise(engine):
    out = tastedive.similar_to(engine, 10**9)
    assert out["items"] == [] and out["unmatched"] == []


# ----------------------------------------------------------------- resolving
def test_resolve_matches_real_titles_and_reports_the_rest(engine):
    """Most of what TasteDive returns will not be in a small catalogue."""
    known = str(engine.store.movies.iloc[3]["clean_title"])
    suggestions = [
        {"name": known, "teaser": "A teaser.", "wikipedia": None},
        {"name": "A Film This Catalogue Has Never Heard Of", "teaser": None, "wikipedia": None},
    ]

    out = tastedive.resolve(engine, suggestions)

    assert len(out["items"]) == 1
    assert out["items"][0]["title"] == known
    assert out["items"][0]["reason"] == "A teaser."
    assert out["unmatched"] == ["A Film This Catalogue Has Never Heard Of"]


def test_a_missing_title_does_not_attach_to_a_longer_one(engine):
    """Regression: "Primer" used to resolve to "Oppenheimer".

    WRatio scores a short title highly against any longer title that contains
    it, so a film this catalogue does not have would silently arrive wearing
    another film's identity - and the user would see TasteDive's teaser for
    Primer printed under Oppenheimer.
    """
    out = tastedive.resolve(engine, [
        {"name": "Primer", "teaser": "Two engineers build a box.", "wikipedia": None},
    ])
    assert out["items"] == []
    assert out["unmatched"] == ["Primer"]


@pytest.mark.parametrize(
    "suggested",
    ["Primer", "Her", "Up in the Air", "Room", "It Follows", "Drive My Car"],
)
def test_short_titles_are_not_force_matched(engine, suggested):
    """Short titles are where loose matching does the most damage."""
    out = tastedive.resolve(engine, [{"name": suggested, "teaser": None, "wikipedia": None}])
    for item in out["items"]:
        # Anything that did match must actually look like what was asked for.
        assert item["title"].lower().startswith(suggested.lower()[:4])


def test_resolve_survives_a_typo(engine):
    known = str(engine.store.movies.iloc[5]["clean_title"])
    typo = known[:-1] + "x" if len(known) > 4 else known
    out = tastedive.resolve(engine, [{"name": typo, "teaser": None, "wikipedia": None}])
    assert len(out["items"]) == 1


def test_resolve_deduplicates(engine):
    known = str(engine.store.movies.iloc[2]["clean_title"])
    suggestions = [{"name": known, "teaser": None, "wikipedia": None}] * 3
    assert len(tastedive.resolve(engine, suggestions)["items"]) == 1


def test_resolve_prefers_a_verified_wikipedia_slug(engine):
    """A slug from TasteDive beats the title guess the poster client would make."""
    known = str(engine.store.movies.iloc[1]["clean_title"])
    out = tastedive.resolve(engine, [{
        "name": known,
        "teaser": None,
        "wikipedia": "https://en.wikipedia.org/wiki/A_Verified_Slug",
    }])
    assert out["items"][0]["wiki"] == "A_Verified_Slug"


def test_resolve_respects_the_limit(engine):
    titles = engine.store.movies["clean_title"].head(6).tolist()
    suggestions = [{"name": t, "teaser": None, "wikipedia": None} for t in titles]
    assert len(tastedive.resolve(engine, suggestions, n=2)["items"]) == 2


# --------------------------------------------------------------------- cache
def test_results_are_cached_to_disk(monkeypatch):
    monkeypatch.setattr(config, "TASTEDIVE_API_KEY", "test-key")
    calls = []

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            calls.append(1)
            return TITLE_CASED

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

    first = tastedive.fetch_similar("Inception")
    second = tastedive.fetch_similar("Inception")

    assert first == second and len(first) == 2
    assert len(calls) == 1, "the second lookup should have been served from cache"
    assert "inception::20" in json.loads(config.TASTEDIVE_CACHE_PATH.read_text())


def test_rate_limited_response_is_not_cached_as_empty(monkeypatch):
    """A 429 must not poison the cache with an empty result for that title."""
    monkeypatch.setattr(config, "TASTEDIVE_API_KEY", "test-key")

    class FakeResponse:
        status_code = 429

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

    assert tastedive.fetch_similar("Inception") == []
    assert not config.TASTEDIVE_CACHE_PATH.exists()