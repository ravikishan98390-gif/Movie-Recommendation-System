"""The curated catalogue is data, and data rots quietly - so it gets tests.

These check the shape of the catalogue and that the poster hint survives the
whole path from CSV to API payload, which is the bit that breaks silently: a
dropped column shows up as a grid of grey placeholders, not as an exception.
"""

from __future__ import annotations

import pytest

from src import catalogue
from src.ingest import GENRE_VOCAB


def test_catalogue_is_not_trivially_small():
    assert catalogue.size() >= 100


def test_titles_are_unique():
    titles = [(t, y) for t, y, *_ in catalogue.entries()]
    assert len(titles) == len(set(titles))


@pytest.mark.parametrize("entry", catalogue.entries(), ids=lambda e: e[0])
def test_entry_is_well_formed(entry):
    title, year, genres, wiki, regard = entry

    assert title and title == title.strip()
    assert 1900 < year <= 2030
    assert wiki and " " not in wiki, "slugs use underscores, not spaces"
    assert 0 < regard <= 10

    parsed = genres.split("|")
    assert parsed, "every film needs at least one genre"
    assert len(parsed) == len(set(parsed)), "no duplicate genres"
    unknown = set(parsed) - set(GENRE_VOCAB)
    assert not unknown, f"genres outside the MovieLens vocabulary: {unknown}"


def test_generated_ratings_track_real_world_regard(dataset):
    """A film the world likes should end up with a high average here too.

    This is what makes the interface believable, and it is the one property of
    the generator that a refactor could quietly destroy.
    """
    regard = {f"{t} ({y})": r for t, y, _, _, r in catalogue.entries()}
    movies = dataset.movies
    if not movies["title"].isin(regard).any():  # running against real MovieLens
        pytest.skip("catalogue titles not in use - MovieLens data present")

    merged = movies.assign(regard=movies["title"].map(regard)).dropna(subset=["regard"])
    popular = merged[merged["n_ratings"] >= 10]
    correlation = popular["avg_rating"].corr(popular["regard"])
    assert correlation > 0.5, f"generated averages ignore real regard (r={correlation:.2f})"


def test_wiki_slug_reaches_the_api_payload(engine):
    """The client resolves posters from this field; it must not be dropped."""
    item = engine.payload(0)
    assert "wiki" in item
    if engine.store.movies.loc[0, "wiki"]:
        assert item["wiki"], "a catalogue row should carry its slug through"
