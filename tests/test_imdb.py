"""IMDb ingestion tests.

The real dumps are ~450 MB and this machine has no route to
``datasets.imdbws.com``, so these build fixture TSVs in the exact published
schema instead - including the parts that bite in production:

* ``\\N`` as the null sentinel rather than an empty field,
* unescaped double quotes inside titles, which silently eat rows unless quoting
  is disabled,
* IMDb genres that have no MovieLens equivalent,
* the ``tt0000123`` / ``123`` mismatch between IMDb and MovieLens ids.

They exercise the parsing, filtering and joining logic end to end. What they
cannot verify is that the live files still look like this; that is stated in the
README rather than pretended away.
"""

from __future__ import annotations

import gzip

import pandas as pd
import pytest

from src import imdb


BASICS_HEADER = (
    "tconst\ttitleType\tprimaryTitle\toriginalTitle\tisAdult\t"
    "startYear\tendYear\truntimeMinutes\tgenres"
)
BASICS_ROWS = [
    # a normal film
    "tt0111161\tmovie\tThe Shawshank Redemption\tThe Shawshank Redemption\t0\t1994\t\\N\t142\tDrama",
    # a real IMDb title that begins with an unescaped quote - the classic TSV
    # trap, and the reason quoting has to be switched off
    'tt0090555\tmovie\t"Crocodile" Dundee\t"Crocodile" Dundee\t0\t1986\t\\N\t97\tAdventure,Comedy',
    # IMDb-only genres that must be mapped or dropped
    "tt0169547\tmovie\tAmerican Beauty\tAmerican Beauty\t0\t1999\t\\N\t122\tDrama,Romance",
    "tt1285016\tmovie\tThe Social Network\tThe Social Network\t0\t2010\t\\N\t120\tBiography,Drama,History",
    # a TV episode: right vote count, wrong titleType
    "tt0959621\ttvEpisode\tOzymandias\tOzymandias\t0\t2013\t\\N\t48\tCrime,Drama,Thriller",
    # adult title
    "tt9999991\tmovie\tExcluded\tExcluded\t1\t2001\t\\N\t90\tDrama",
    # under the vote floor
    "tt9999992\tmovie\tObscure Short Feature\tObscure\t0\t2015\t\\N\t80\tDrama",
    # missing year
    "tt9999993\tmovie\tUndated\tUndated\t0\t\\N\t\\N\t95\tDrama",
    # nothing but unmappable genres
    "tt9999994\tmovie\tPure Reality\tPure Reality\t0\t2018\t\\N\t60\tReality-TV,Game-Show",
    # too old for the year floor
    "tt9999995\tmovie\tSilent Era\tSilent Era\t0\t1912\t\\N\t70\tDrama",
]

RATINGS_HEADER = "tconst\taverageRating\tnumVotes"
RATINGS_ROWS = [
    "tt0111161\t9.3\t2900000",
    "tt0090555\t6.6\t420000",
    "tt0169547\t8.3\t1200000",
    "tt1285016\t7.8\t760000",
    "tt0959621\t10.0\t230000",
    "tt9999991\t6.0\t99000",
    "tt9999992\t7.0\t120",       # below the floor
    "tt9999993\t7.5\t88000",
    "tt9999994\t5.0\t95000",
    "tt9999995\t8.0\t150000",
]


@pytest.fixture(scope="module")
def dumps(tmp_path_factory):
    """Fixture ``title.basics`` / ``title.ratings`` in the published format."""
    d = tmp_path_factory.mktemp("imdb")

    basics = d / "title.basics.tsv.gz"
    with gzip.open(basics, "wt", encoding="utf-8") as fh:
        fh.write("\n".join([BASICS_HEADER, *BASICS_ROWS]) + "\n")

    ratings = d / "title.ratings.tsv.gz"
    with gzip.open(ratings, "wt", encoding="utf-8") as fh:
        fh.write("\n".join([RATINGS_HEADER, *RATINGS_ROWS]) + "\n")

    return {"basics": basics, "ratings": ratings}


# ------------------------------------------------------------------ parsing
def test_ratings_table_parses_and_types_correctly(dumps):
    df = imdb.load_ratings_table(dumps["ratings"])
    assert len(df) == len(RATINGS_ROWS)
    assert df["imdbRating"].dtype.kind == "f"
    assert df["imdbVotes"].dtype.kind in "if"
    row = df.loc[df["tconst"] == "tt0111161"].iloc[0]
    assert row["imdbRating"] == pytest.approx(9.3)
    assert row["imdbVotes"] == 2_900_000


def test_titles_containing_quotes_are_not_corrupted(dumps):
    """IMDb does not escape quotes.

    With pandas' default quoting the row still parses - it just comes back as
    ``Crocodile Dundee``, quietly wrong. Asserting the row *exists* would pass
    either way, so this asserts the exact title instead.
    """
    ratings = imdb.load_ratings_table(dumps["ratings"])
    df = imdb.stream_movies(ratings, dumps["basics"], min_votes=25_000, min_year=1920)

    row = df.loc[df["tconst"] == "tt0090555"]
    assert not row.empty, "a title containing a double quote was dropped"
    assert row.iloc[0]["primaryTitle"] == '"Crocodile" Dundee'


def test_null_sentinel_becomes_nan_not_a_string(dumps):
    ratings = imdb.load_ratings_table(dumps["ratings"])
    df = imdb.stream_movies(ratings, dumps["basics"], min_votes=25_000, min_year=1920)
    assert not (df["endYear"].astype(str) == imdb.NULL_SENTINEL).any()


# ---------------------------------------------------------------- filtering
@pytest.mark.parametrize(
    "tconst, why",
    [
        ("tt0959621", "tvEpisode, not a movie"),
        ("tt9999991", "adult title"),
        ("tt9999992", "below the vote floor"),
        ("tt9999993", "no year"),
        ("tt9999994", "no mappable genre"),
        ("tt9999995", "before the year floor"),
    ],
)
def test_excluded_titles_are_excluded(dumps, tconst, why):
    ratings = imdb.load_ratings_table(dumps["ratings"])
    df = imdb.stream_movies(ratings, dumps["basics"], min_votes=25_000, min_year=1920)
    assert tconst not in set(df["tconst"]), f"should have been dropped: {why}"


def test_expected_films_are_kept(dumps):
    ratings = imdb.load_ratings_table(dumps["ratings"])
    df = imdb.stream_movies(ratings, dumps["basics"], min_votes=25_000, min_year=1920)
    assert set(df["tconst"]) == {"tt0111161", "tt0090555", "tt0169547", "tt1285016"}


def test_chunked_reading_gives_the_same_answer(dumps):
    """Chunk size is an optimisation; it must not change the result."""
    ratings = imdb.load_ratings_table(dumps["ratings"])
    whole = imdb.stream_movies(ratings, dumps["basics"], chunksize=1_000_000)
    chunked = imdb.stream_movies(ratings, dumps["basics"], chunksize=2)
    assert list(whole["tconst"]) == list(chunked["tconst"])


# ------------------------------------------------------------------ genres
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Drama", "Drama"),
        ("Adventure,Family,Sci-Fi", "Adventure|Children|Sci-Fi"),   # Family -> Children
        ("Adventure,Comedy", "Adventure|Comedy"),
        ("Biography,Drama,History", "Drama"),                       # both map to Drama, deduped
        ("Music,Musical", "Musical"),
        ("Reality-TV,Game-Show", ""),                               # nothing survives
        ("", ""),
        (float("nan"), ""),
    ],
)
def test_genre_translation(raw, expected):
    assert imdb.translate_genres(raw) == expected


def test_translation_never_invents_a_genre():
    from src.ingest import GENRE_VOCAB

    for imdb_genre in ["Action", "Sport", "News", "Adult", "Short", "Western"]:
        for out in filter(None, imdb.translate_genres(imdb_genre).split("|")):
            assert out in GENRE_VOCAB


# ------------------------------------------------------------- id handling
@pytest.mark.parametrize(
    "movielens_id, expected",
    [(114709, "tt0114709"), (111161, "tt0111161"), (1285016, "tt1285016"),
     ("114709", "tt0114709"), (None, None), (float("nan"), None), ("junk", None)],
)
def test_tconst_conversion(movielens_id, expected):
    assert imdb.tconst_from_imdb_id(movielens_id) == expected


# ---------------------------------------------------------------- enriching
def test_enrich_joins_on_id_and_keeps_unmatched_rows():
    catalogue = pd.DataFrame({
        "tconst": ["tt0111161", "tt1285016"],
        "title": ["The Shawshank Redemption", "The Social Network"],
        "year": [1994, 2010],
        "genres": ["Drama", "Drama"],
        "runtime": [142, 120],
        "imdbRating": [9.3, 7.8],
        "imdbVotes": [2_900_000, 760_000],
    })
    movies = pd.DataFrame({
        "movieId": [1, 2, 3],
        "title": ["Shawshank (1994)", "Social Network (2010)", "Not On IMDb (2024)"],
        "genres": ["Drama", "(no genres listed)", "Comedy"],
        "imdbId": [111161, 1285016, 9999999],
    })

    out = imdb.enrich(movies, catalogue)

    assert len(out) == 3, "an unmatched film must not be dropped"
    assert out.loc[0, "imdbRating"] == pytest.approx(9.3)
    assert pd.isna(out.loc[2, "imdbRating"])
    # IMDb genres replace the placeholder, and the untouched row keeps its own.
    assert out.loc[1, "genres"] == "Drama"
    assert out.loc[2, "genres"] == "Comedy"


def test_enrich_is_a_no_op_without_a_catalogue():
    movies = pd.DataFrame({"movieId": [1], "title": ["X (2000)"], "genres": ["Drama"]})
    assert imdb.enrich(movies, None).equals(movies)


def test_to_movielens_frames_produces_a_dense_index():
    catalogue = pd.DataFrame({
        "tconst": ["tt0111161", "tt1285016"],
        "title": ["The Shawshank Redemption", "The Social Network"],
        "year": [1994, 2010],
        "genres": ["Drama", "Drama"],
    })
    movies, links = imdb.to_movielens_frames(catalogue)

    assert list(movies["movieId"]) == [1, 2]
    assert movies.loc[0, "title"] == "The Shawshank Redemption (1994)"
    assert list(links["imdbId"]) == [111161, 1285016]
