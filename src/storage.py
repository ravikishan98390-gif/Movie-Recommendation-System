"""SQLite persistence for everything that happens after training.

Live ratings and watchlist entries are written here and merged with the training
interactions at request time. Because every model can score from a plain
``{movie_id: rating}`` dict, a new rating changes the next recommendation
immediately - there is no retraining step in the loop.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

from src import config

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ratings (
    user_id   INTEGER NOT NULL,
    movie_id  INTEGER NOT NULL,
    rating    REAL    NOT NULL,
    ts        INTEGER NOT NULL,
    PRIMARY KEY (user_id, movie_id)
);
CREATE TABLE IF NOT EXISTS watchlist (
    user_id   INTEGER NOT NULL,
    movie_id  INTEGER NOT NULL,
    ts        INTEGER NOT NULL,
    PRIMARY KEY (user_id, movie_id)
);
CREATE INDEX IF NOT EXISTS ix_ratings_user ON ratings(user_id);
CREATE INDEX IF NOT EXISTS ix_watchlist_user ON watchlist(user_id);
"""


class Database:
    """Thin, thread-safe wrapper around a single SQLite file."""

    def __init__(self, path: Path | str = config.DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        logger.info("SQLite ready at %s", self.path)

    # ---------------------------------------------------------------- ratings
    def add_rating(self, user_id: int, movie_id: int, rating: float) -> None:
        """Insert or replace one rating. Values are clamped to the MovieLens range."""
        rating = float(min(5.0, max(0.5, rating)))
        with self._lock:
            self._conn.execute(
                "INSERT INTO ratings (user_id, movie_id, rating, ts) VALUES (?,?,?,?) "
                "ON CONFLICT(user_id, movie_id) DO UPDATE SET rating=excluded.rating, ts=excluded.ts",
                (int(user_id), int(movie_id), rating, int(time.time())),
            )
            self._conn.commit()

    def add_ratings(self, user_id: int, ratings: dict[int, float]) -> int:
        """Bulk write, used by the onboarding flow."""
        rows = [
            (int(user_id), int(m), float(min(5.0, max(0.5, r))), int(time.time()))
            for m, r in ratings.items()
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT INTO ratings (user_id, movie_id, rating, ts) VALUES (?,?,?,?) "
                "ON CONFLICT(user_id, movie_id) DO UPDATE SET rating=excluded.rating, ts=excluded.ts",
                rows,
            )
            self._conn.commit()
        return len(rows)

    def delete_rating(self, user_id: int, movie_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM ratings WHERE user_id=? AND movie_id=?", (int(user_id), int(movie_id))
            )
            self._conn.commit()

    def get_ratings(self, user_id: int) -> dict[int, float]:
        cur = self._conn.execute(
            "SELECT movie_id, rating FROM ratings WHERE user_id=?", (int(user_id),)
        )
        return {int(r["movie_id"]): float(r["rating"]) for r in cur.fetchall()}

    def rating_count(self, user_id: int) -> int:
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM ratings WHERE user_id=?", (int(user_id),)
        )
        return int(cur.fetchone()["n"])

    # -------------------------------------------------------------- watchlist
    def add_to_watchlist(self, user_id: int, movie_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO watchlist (user_id, movie_id, ts) VALUES (?,?,?)",
                (int(user_id), int(movie_id), int(time.time())),
            )
            self._conn.commit()

    def remove_from_watchlist(self, user_id: int, movie_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM watchlist WHERE user_id=? AND movie_id=?",
                (int(user_id), int(movie_id)),
            )
            self._conn.commit()

    def get_watchlist(self, user_id: int) -> list[int]:
        cur = self._conn.execute(
            "SELECT movie_id FROM watchlist WHERE user_id=? ORDER BY ts DESC", (int(user_id),)
        )
        return [int(r["movie_id"]) for r in cur.fetchall()]

    # ------------------------------------------------------------------ admin
    def next_user_id(self, floor: int = 1_000_000) -> int:
        """Allocate an id for a brand-new user, safely above the dataset's ids."""
        cur = self._conn.execute("SELECT MAX(user_id) AS m FROM ratings")
        current = cur.fetchone()["m"]
        return max(int(current or 0) + 1, floor)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
