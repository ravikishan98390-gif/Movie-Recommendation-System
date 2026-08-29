"""Content-based model.

TF-IDF over the movie's genres (weighted twice), user tags when the dataset ships
them, and a decade token. Similarity is cosine between L2-normalised TF-IDF rows,
pruned to the top-k neighbours per movie.

A user's taste profile is the rating-weighted mean of the vectors of everything
they rated at or above ``CONTENT_LIKE_THRESHOLD``. That profile is a single
vector, so scoring a new user costs one sparse dot product - no retraining, which
is what makes instant onboarding possible.
"""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src import config
from src.similarity import topk_cosine

logger = logging.getLogger(__name__)


class ContentModel:
    """TF-IDF content model over the movie catalogue."""

    def __init__(self, topk: int = config.CONTENT_TOPK) -> None:
        self.topk = topk
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix: sparse.csr_matrix | None = None      # (n_items, n_features), L2 normalised
        self.similarity: sparse.csr_matrix | None = None  # (n_items, n_items) top-k
        self.movie_ids: np.ndarray | None = None
        self.index_of: dict[int, int] = {}
        self.genre_matrix: sparse.csr_matrix | None = None
        self.genre_vocab: list[str] = []

    # ------------------------------------------------------------------
    # Offline
    # ------------------------------------------------------------------
    def fit(self, movies: pd.DataFrame) -> "ContentModel":
        """Fit TF-IDF and the pruned item-item content similarity matrix."""
        self.movie_ids = movies["movieId"].to_numpy()
        self.index_of = {int(m): i for i, m in enumerate(self.movie_ids)}

        self.vectorizer = TfidfVectorizer(
            max_features=config.TFIDF_MAX_FEATURES,
            min_df=config.TFIDF_MIN_DF,
            token_pattern=r"[A-Za-z0-9\-]+",
            sublinear_tf=True,
        )
        matrix = self.vectorizer.fit_transform(movies["content_text"].fillna(""))
        self.matrix = normalize(matrix).tocsr().astype(np.float32)
        self.similarity = topk_cosine(self.matrix, topk=self.topk)

        # A separate binary genre matrix keeps mood weighting and explanations cheap.
        vocab = sorted({g for gs in movies["genre_list"] for g in gs})
        self.genre_vocab = vocab
        col = {g: i for i, g in enumerate(vocab)}
        rows, cols = [], []
        for i, gs in enumerate(movies["genre_list"]):
            for g in gs:
                rows.append(i)
                cols.append(col[g])
        self.genre_matrix = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(movies), len(vocab)),
        )
        logger.info(
            "Content model fitted: %d items x %d tf-idf features, %d stored similarities",
            self.matrix.shape[0], self.matrix.shape[1], self.similarity.nnz,
        )
        return self

    # ------------------------------------------------------------------
    # Online
    # ------------------------------------------------------------------
    def user_profile(self, rated: Mapping[int, float]) -> sparse.csr_matrix | None:
        """Rating-weighted mean of the vectors of the movies the user liked.

        Falls back to *all* rated movies if none clear the like threshold, and
        returns ``None`` for a user with no usable ratings (pure cold start).
        """
        assert self.matrix is not None
        liked = {m: r for m, r in rated.items() if r >= config.CONTENT_LIKE_THRESHOLD}
        source = liked or rated
        rows = [(self.index_of[int(m)], r) for m, r in source.items() if int(m) in self.index_of]
        if not rows:
            return None
        idx = np.array([r[0] for r in rows])
        weights = np.array([r[1] for r in rows], dtype=np.float32)
        weights = weights / weights.sum()
        profile = sparse.csr_matrix(weights.reshape(1, -1) @ self.matrix[idx])
        return normalize(profile).astype(np.float32)

    def score_candidates(
        self, profile: sparse.csr_matrix | None, candidates: np.ndarray
    ) -> np.ndarray:
        """Cosine similarity between the taste profile and each candidate item."""
        if profile is None or profile.nnz == 0 or len(candidates) == 0:
            return np.zeros(len(candidates), dtype=np.float64)
        assert self.matrix is not None
        return np.asarray((self.matrix[candidates] @ profile.T).todense()).ravel()

    def similar_items(self, movie_id: int, n: int = 20) -> list[tuple[int, float]]:
        """Top-n most content-similar movies to ``movie_id`` as (movieId, score)."""
        assert self.similarity is not None and self.movie_ids is not None
        idx = self.index_of.get(int(movie_id))
        if idx is None:
            return []
        row = self.similarity.getrow(idx)
        if row.nnz == 0:
            return []
        order = np.argsort(-row.data)[:n]
        return [(int(self.movie_ids[row.indices[o]]), float(row.data[o])) for o in order]

    def pairwise(self, candidates: Sequence[int]) -> np.ndarray:
        """Dense cosine similarity between a small candidate set (for MMR / diversity)."""
        assert self.matrix is not None
        if len(candidates) == 0:
            return np.zeros((0, 0))
        sub = self.matrix[np.asarray(candidates)]
        return np.asarray((sub @ sub.T).todense(), dtype=np.float64)

    def genre_vector(self, candidates: np.ndarray) -> sparse.csr_matrix:
        """Binary genre rows for the given item indices."""
        assert self.genre_matrix is not None
        return self.genre_matrix[candidates]
