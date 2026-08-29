"""The model artifact store.

Everything the online path needs is fitted offline, pickled into
``artifacts/store.pkl`` and loaded exactly once at API startup. Nothing in this
module touches the network or the training data at request time.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.collaborative import BaselineModel, Interactions, ItemItemCF, SVDModel
from src.content import ContentModel

logger = logging.getLogger(__name__)


@dataclass
class ModelStore:
    """Fitted models + catalogue, with the derived lookups the engine relies on."""

    movies: pd.DataFrame
    content: ContentModel
    baseline: BaselineModel
    item_cf: ItemItemCF
    svd: SVDModel
    interactions: Interactions
    source: str = "unknown"
    trained_at: str = ""
    tuning: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    # Derived, rebuilt on load rather than pickled.
    movie_ids: np.ndarray = field(init=False, repr=False)
    item_index: dict[int, int] = field(init=False, repr=False)
    popularity: np.ndarray = field(init=False, repr=False)
    popular_order: np.ndarray = field(init=False, repr=False)
    long_tail_mask: np.ndarray = field(init=False, repr=False)
    genre_vocab: list[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rebuild_derived()

    # ------------------------------------------------------------------
    def rebuild_derived(self) -> None:
        """Recompute id maps and popularity statistics from the catalogue."""
        self.movie_ids = self.movies["movieId"].to_numpy()
        self.item_index = {int(m): i for i, m in enumerate(self.movie_ids)}

        counts = self.movies["n_ratings"].to_numpy(dtype=np.float64)
        means = self.movies["avg_rating"].to_numpy(dtype=np.float64)
        prior = float(self.baseline.global_mean)
        m = max(config.MIN_VOTES_FOR_POPULAR, 1)
        # Bayesian damped score: a 5.0 from two people ranks below a 4.3 from two hundred.
        self.popularity = (counts / (counts + m)) * means + (m / (counts + m)) * prior
        self.popularity[counts == 0] = 0.0
        self.popular_order = np.argsort(-self.popularity)

        # Long tail = everything outside the most-rated head of the catalogue.
        rank = np.empty(len(counts))
        rank[np.argsort(-counts)] = np.arange(len(counts))
        self.long_tail_mask = (rank / max(len(counts), 1)) > (1.0 - config.LONG_TAIL_PERCENTILE)
        self.genre_vocab = self.content.genre_vocab

    # ------------------------------------------------------------------
    @property
    def n_movies(self) -> int:
        return len(self.movies)

    def index_of(self, movie_id: int) -> int | None:
        return self.item_index.get(int(movie_id))

    def movie_row(self, idx: int) -> pd.Series:
        return self.movies.iloc[idx]

    def base_ratings(self, user_id: int) -> dict[int, float]:
        """Ratings for a user as seen at training time (before any live ratings)."""
        return self.interactions.rated_by(user_id)

    # ------------------------------------------------------------------
    def save(self, path: Path = config.STORE_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.trained_at = self.trained_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Model store written to %s (%.1f MB)", path, path.stat().st_size / 1e6)
        return path

    @staticmethod
    def load(path: Path = config.STORE_PATH) -> "ModelStore":
        if not path.exists():
            raise FileNotFoundError(
                f"No model artifacts at {path}. Run `python train.py` first."
            )
        with path.open("rb") as fh:
            store: ModelStore = pickle.load(fh)
        store.rebuild_derived()
        logger.info(
            "Model store loaded: %d movies, trained %s, source=%s",
            store.n_movies, store.trained_at or "?", store.source,
        )
        return store

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for key in ("movie_ids", "item_index", "popularity", "popular_order",
                    "long_tail_mask", "genre_vocab"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.rebuild_derived()
