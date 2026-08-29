"""Storage write path and the HTTP surface."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.engine import RecommendationEngine
from src.storage import Database


# ------------------------------------------------------- rating write path
def test_rating_is_persisted_and_readable(db: Database):
    db.add_rating(1, 10, 4.5)
    assert db.get_ratings(1) == {10: 4.5}
    assert db.rating_count(1) == 1


def test_rating_is_upserted_not_duplicated(db: Database):
    db.add_rating(1, 10, 2.0)
    db.add_rating(1, 10, 5.0)
    assert db.get_ratings(1) == {10: 5.0}
    assert db.rating_count(1) == 1


def test_rating_values_are_clamped(db: Database):
    db.add_rating(1, 10, 99.0)
    db.add_rating(1, 11, -3.0)
    assert db.get_ratings(1) == {10: 5.0, 11: 0.5}


def test_bulk_ratings_and_delete(db: Database):
    assert db.add_ratings(7, {1: 4.0, 2: 3.0, 3: 5.0}) == 3
    db.delete_rating(7, 2)
    assert sorted(db.get_ratings(7)) == [1, 3]


def test_ratings_survive_a_reopen(tmp_path):
    path = tmp_path / "persist.db"
    first = Database(path)
    first.add_rating(5, 42, 4.0)
    first.close()
    assert Database(path).get_ratings(5) == {42: 4.0}


def test_watchlist_round_trip(db: Database):
    db.add_to_watchlist(3, 100)
    db.add_to_watchlist(3, 100)          # idempotent
    db.add_to_watchlist(3, 200)
    assert sorted(db.get_watchlist(3)) == [100, 200]
    db.remove_from_watchlist(3, 100)
    assert db.get_watchlist(3) == [200]


def test_new_rating_changes_the_next_recommendation(store, db):
    """The live-rating loop: no retraining, but the list must move."""
    engine = RecommendationEngine(store, db)
    user_id = 555_001
    before = [i["movieId"] for i in engine.recommend_for_user(user_id, n=10)["items"]]

    seed = before[0]
    db.add_rating(user_id, seed, 5.0)
    after = engine.recommend_for_user(user_id, n=10)["items"]

    assert seed not in {i["movieId"] for i in after}          # rated items drop out
    assert engine.user_ratings(user_id) == {seed: 5.0}
    assert [i["movieId"] for i in after] != before


# --------------------------------------------------------------------- API
@pytest.fixture()
def client(store, tmp_path, monkeypatch):
    """A TestClient wired to the fixture store and a throwaway database."""
    from api import main

    monkeypatch.setattr(main.ModelStore, "load", staticmethod(lambda *a, **k: store))
    monkeypatch.setattr(main, "Database", lambda *a, **k: Database(tmp_path / "api.db"))
    with TestClient(main.app) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["movies"] > 0


def test_search_endpoint(client, store):
    title = str(store.movies["clean_title"].iat[0])
    body = client.get("/movies/search", params={"q": title[:8]}).json()
    assert body["results"]


def test_search_endpoint_with_no_match_returns_suggestions(client):
    body = client.get("/movies/search", params={"q": "qzxwv nonsense"}).json()
    assert body["results"] == []
    assert isinstance(body["suggestions"], list)


def test_movie_detail_and_unknown_id(client, store):
    movie_id = int(store.movie_ids[0])
    assert client.get(f"/movies/{movie_id}").json()["movieId"] == movie_id

    missing = client.get("/movies/99999999")
    assert missing.status_code == 404
    assert missing.json()["error"] == "not_found"


def test_recommend_endpoint_shape(client, store):
    user_id = int(store.interactions.user_ids[0])
    body = client.get(f"/recommend/user/{user_id}", params={"method": "hybrid", "n": 6}).json()
    assert body["count"] == 6
    assert {"movieId", "title", "predicted", "reason"} <= set(body["items"][0])


def test_recommend_rejects_an_unknown_method(client, store):
    user_id = int(store.interactions.user_ids[0])
    assert client.get(f"/recommend/user/{user_id}", params={"method": "magic"}).status_code == 422


def test_recommend_rejects_an_unknown_mood(client, store):
    user_id = int(store.interactions.user_ids[0])
    response = client.get(f"/recommend/user/{user_id}", params={"mood": "spicy"})
    assert response.status_code == 400


def test_post_rating_then_recommendations_update(client, store):
    user_id = 777_001
    movie_id = int(store.movie_ids[1])
    before = client.get(f"/recommend/user/{user_id}", params={"n": 10}).json()

    ack = client.post("/ratings", json={"user_id": user_id, "movie_id": movie_id, "rating": 5.0})
    assert ack.status_code == 200 and ack.json()["ok"] is True

    after = client.get(f"/recommend/user/{user_id}", params={"n": 10}).json()
    assert after["n_user_ratings"] == before["n_user_ratings"] + 1
    assert movie_id not in {i["movieId"] for i in after["items"]}


def test_post_rating_for_unknown_movie_is_404(client):
    response = client.post("/ratings", json={"user_id": 1, "movie_id": 99999999, "rating": 4.0})
    assert response.status_code == 404


def test_post_rating_validates_the_range(client, store):
    movie_id = int(store.movie_ids[0])
    response = client.post("/ratings", json={"user_id": 1, "movie_id": movie_id, "rating": 42.0})
    assert response.status_code == 422


def test_watchlist_endpoints(client, store):
    movie_id = int(store.movie_ids[2])
    assert client.post("/watchlist", json={"user_id": 9, "movie_id": movie_id}).json()["count"] == 1
    assert len(client.get("/watchlist/9").json()) == 1
    client.delete(f"/watchlist/9/{movie_id}")
    assert client.get("/watchlist/9").json() == []


def test_onboarding_endpoint(client):
    body = client.get("/onboarding", params={"n": 10}).json()
    assert len(body) == 10


def test_compare_endpoint(client, store):
    user_id = int(store.interactions.user_ids[0])
    body = client.get(f"/recommend/compare/{user_id}", params={"a": "cf", "b": "svd"}).json()
    assert 0 <= body["overlap_pct"] <= 100


def test_genre_endpoint_404s_on_an_unknown_genre(client):
    assert client.get("/recommend/genre", params=[("genres", "Telenovela")]).status_code == 404
