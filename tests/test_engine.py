"""Engine behaviour: the four stages, cold start, filters and unknown ids."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.engine import Filters


# ------------------------------------------------------------------ stages
def test_candidate_generation_is_capped_and_unique(engine, known_user):
    rated = engine.user_ratings(known_user)
    candidates = engine.candidate_generation(rated, Filters())
    assert len(candidates) <= config.N_CANDIDATES
    assert len(set(candidates.tolist())) == len(candidates)


def test_scoring_returns_one_score_per_candidate(engine, known_user):
    rated = engine.user_ratings(known_user)
    candidates = engine.candidate_generation(rated, Filters())
    scores = engine.score(rated, candidates, method="hybrid")
    assert len(scores["ranking"]) == len(candidates)
    assert len(scores["predicted"]) == len(candidates)


def test_filtering_removes_seen_movies(engine, known_user):
    rated = engine.user_ratings(known_user)
    assert rated, "fixture user should have history"
    result = engine.recommend_for_user(known_user, n=10)
    recommended = {item["movieId"] for item in result["items"]}
    assert recommended.isdisjoint(set(rated))


def test_higher_diversity_changes_the_list(engine, known_user):
    tight = engine.recommend_for_user(known_user, n=10, diversity=0.0)
    loose = engine.recommend_for_user(known_user, n=10, diversity=1.0)
    assert [i["movieId"] for i in tight["items"]] != [i["movieId"] for i in loose["items"]]


@pytest.mark.parametrize("method", ["content", "cf", "svd", "hybrid", "baseline"])
def test_every_method_returns_a_full_list(engine, known_user, method):
    result = engine.recommend_for_user(known_user, n=8, method=method)
    assert result["count"] == 8
    assert all(item["reason"] for item in result["items"])


# --------------------------------------------------------------- cold start
def test_cold_start_user_still_gets_recommendations(engine):
    """A user with no history at all must not error - popularity carries the list."""
    result = engine.recommend_for_user(user_id=987_654, n=10)
    assert result["cold_start"] is True
    assert result["n_user_ratings"] == 0
    assert result["count"] == 10
    assert result["alpha"] == config.ALPHA_COLD


def test_cold_start_leans_content_after_one_rating(engine, store):
    user_id = 987_655
    movie_id = int(store.movie_ids[0])
    engine.db.add_rating(user_id, movie_id, 5.0)
    result = engine.recommend_for_user(user_id, n=5)
    assert result["n_user_ratings"] == 1
    assert result["alpha"] == config.ALPHA_COLD
    assert movie_id not in {i["movieId"] for i in result["items"]}


def test_onboarding_set_is_diverse(engine):
    movies = engine.onboarding_movies(n=10)
    assert len(movies) == 10
    assert len({m["movieId"] for m in movies}) == 10
    genres = {g for m in movies for g in m["genres"]}
    assert len(genres) >= 4


def test_new_item_with_no_ratings_can_still_be_recommended(engine, store):
    """Item cold start: a movie nobody has rated must still be reachable by content."""
    unrated = np.where(store.movies["n_ratings"].to_numpy() == 0)[0]
    if len(unrated) == 0:
        pytest.skip("every movie in this fixture has ratings")
    movie_id = int(store.movie_ids[unrated[0]])
    similar = engine.recommend_by_movie(movie_id, n=5)
    assert similar["count"] > 0


# ------------------------------------------------------------ unknown input
def test_unknown_movie_id_returns_suggestions_not_an_exception(engine):
    result = engine.recommend_by_movie("a title that does not exist anywhere", n=5)
    assert result["items"] == []
    assert result["source"] is None
    assert len(result["suggestions"]) > 0


def test_unknown_movie_id_resolves_to_none(engine):
    assert engine._resolve_movie(10_000_000) is None


def test_search_with_a_typo_still_finds_the_movie(engine, store):
    title = str(store.movies["clean_title"].iat[0])
    typo = title[:-2] + "x"
    results = engine.search(typo, limit=5)["results"]
    assert any(r["title"] == title for r in results)


def test_empty_query_returns_empty_results(engine):
    result = engine.search("   ")
    assert result["results"] == [] and result["suggestions"] == []


def test_unknown_genre_returns_an_empty_list(engine):
    result = engine.recommend_by_genre(["Telenovela"], n=10)
    assert result["count"] == 0 and result["items"] == []


def test_impossible_filters_return_an_empty_list(engine, known_user):
    filters = Filters(min_year=3000, max_year=3001)
    result = engine.recommend_for_user(known_user, n=10, filters=filters)
    assert result["count"] == 0
    assert result["items"] == []


def test_filters_are_actually_applied(engine, known_user, store):
    genre = store.genre_vocab[0]
    result = engine.recommend_for_user(known_user, n=10, filters=Filters(genres=[genre]))
    assert all(genre in item["genres"] for item in result["items"])


# ----------------------------------------------------------------- features
def test_mood_biases_the_list_towards_its_genres(engine, known_user):
    plain = engine.recommend_for_user(known_user, n=10, diversity=0.0)
    tense = engine.recommend_for_user(known_user, n=10, diversity=0.0, mood="tense")
    mood_genres = set(config.MOODS["tense"])

    def share(result):
        hits = [1 for i in result["items"] if mood_genres & set(i["genres"])]
        return len(hits) / max(len(result["items"]), 1)

    assert share(tense) >= share(plain)


def test_surprise_me_prefers_the_long_tail(engine, known_user):
    picks = engine.surprise_me(known_user, n=1)
    assert picks["count"] == 1
    assert picks["items"][0]["reason"].startswith("Off the beaten path")


def test_compare_methods_reports_overlap(engine, known_user):
    result = engine.compare_methods(known_user, "cf", "content", n=10)
    assert 0.0 <= result["overlap_pct"] <= 100.0
    assert len(result["a"]["items"]) == len(result["b"]["items"]) == 10


def test_explanations_name_a_movie_the_user_rated(engine, known_user):
    result = engine.recommend_for_user(known_user, n=12, method="cf", diversity=0.0)
    reasons = [item["reason"] for item in result["items"]]
    assert any(r.startswith("Because you rated") or r.startswith("Shares") for r in reasons)


def test_long_tail_share_is_a_fraction(engine, known_user):
    result = engine.recommend_for_user(known_user, n=10)
    assert 0.0 <= result["long_tail_share"] <= 1.0
