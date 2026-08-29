"""Shared fixtures.

The suite trains its own miniature models rather than depending on
``artifacts/store.pkl``, so ``pytest`` passes on a clean checkout with no
training run and no network access.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ingest  # noqa: E402
from src.collaborative import BaselineModel, ItemItemCF, SVDModel, build_interactions  # noqa: E402
from src.content import ContentModel  # noqa: E402
from src.engine import RecommendationEngine  # noqa: E402
from src.storage import Database  # noqa: E402
from src.store import ModelStore  # noqa: E402


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """Synthetic dataset generated into a temporary directory.

    The data paths are redirected first so a test run can never overwrite the
    real ``data/`` folder or the artifacts trained from it.
    """
    from src import config

    tmp = tmp_path_factory.mktemp("data")
    patch = pytest.MonkeyPatch()
    patch.setattr(config, "DATA_DIR", tmp)
    patch.setattr(config, "MOVIES_CSV", tmp / "movies.csv")
    patch.setattr(config, "RATINGS_CSV", tmp / "ratings.csv")
    patch.setattr(config, "LINKS_CSV", tmp / "links.csv")
    patch.setattr(config, "TAGS_CSV", tmp / "tags.csv")
    patch.setattr(config, "DB_PATH", tmp / "app.db")

    ingest.generate_synthetic_data()
    yield ingest.load_dataset()
    patch.undo()


@pytest.fixture(scope="session")
def store(dataset) -> ModelStore:
    """Fitted models over the synthetic catalogue."""
    movie_ids = dataset.movies["movieId"].to_numpy()
    content = ContentModel(topk=20).fit(dataset.movies)
    inter = build_interactions(dataset.train, movie_ids)
    baseline = BaselineModel().fit(inter)
    item_cf = ItemItemCF(topk=20).fit(inter, baseline)
    svd = SVDModel(n_components=8).fit(inter, baseline)
    return ModelStore(
        movies=dataset.movies, content=content, baseline=baseline, item_cf=item_cf,
        svd=svd, interactions=inter, source="synthetic",
    )


@pytest.fixture()
def db(tmp_path) -> Database:
    """A throwaway SQLite file per test."""
    return Database(tmp_path / "test.db")


@pytest.fixture()
def engine(store, db) -> RecommendationEngine:
    return RecommendationEngine(store, db)


@pytest.fixture()
def known_user(store) -> int:
    """A user id that exists in the training interactions."""
    return int(store.interactions.user_ids[0])
