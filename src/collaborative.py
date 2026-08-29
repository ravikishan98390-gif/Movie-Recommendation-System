"""Collaborative filtering models.

Three models, deliberately layered from dumb to clever:

``BaselineModel``
    ``global mean + user bias + item bias``. This is the floor: any model that
    cannot beat it is not learning anything about taste, only about popularity.

``ItemItemCF``
    Adjusted-cosine item-item neighbourhood model with a co-rating shrinkage
    term, so a pair of items that happen to share three raters cannot claim a
    similarity of 1.0.

``SVDModel`` / ``NMFModel``
    Matrix factorisation on the *residual* matrix (ratings minus the baseline),
    which is the standard trick that lets a small number of factors model taste
    instead of re-learning the biases.

Sparsity rule for the whole module: the user-item matrix is never densified.
Similarities are computed in row blocks and pruned to top-k.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.preprocessing import normalize

from src import config
from src.similarity import topk_cosine

logger = logging.getLogger(__name__)


# ==========================================================================
# Sparse interaction container
# ==========================================================================
@dataclass
class Interactions:
    """User-item ratings as a CSR matrix plus the id <-> index maps."""

    matrix: sparse.csr_matrix                    # (n_users, n_items)
    user_ids: np.ndarray
    movie_ids: np.ndarray
    user_index: dict[int, int] = field(default_factory=dict)
    item_index: dict[int, int] = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_items(self) -> int:
        return self.matrix.shape[1]

    @property
    def density(self) -> float:
        return self.matrix.nnz / float(self.n_users * self.n_items)

    def user_row(self, user_id: int) -> sparse.csr_matrix | None:
        idx = self.user_index.get(int(user_id))
        return None if idx is None else self.matrix.getrow(idx)

    def rated_by(self, user_id: int) -> dict[int, float]:
        """``{movieId: rating}`` for a known user, empty dict otherwise."""
        row = self.user_row(user_id)
        if row is None:
            return {}
        return {int(self.movie_ids[c]): float(v) for c, v in zip(row.indices, row.data)}


def build_interactions(ratings: pd.DataFrame, movie_ids: np.ndarray) -> Interactions:
    """Build the sparse user-item matrix over the *full* catalogue.

    The item axis always spans the whole catalogue (not just rated movies), so
    item indices are stable across every model and artifact.
    """
    item_index = {int(m): i for i, m in enumerate(movie_ids)}
    user_ids = np.sort(ratings["userId"].unique())
    user_index = {int(u): i for i, u in enumerate(user_ids)}

    rows = ratings["userId"].map(user_index).to_numpy()
    cols = ratings["movieId"].map(item_index).to_numpy()
    keep = ~pd.isna(cols)
    matrix = sparse.csr_matrix(
        (ratings["rating"].to_numpy()[keep], (rows[keep].astype(int), cols[keep].astype(int))),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.float32,
    )
    inter = Interactions(matrix, user_ids, np.asarray(movie_ids), user_index, item_index)
    logger.info(
        "Interactions: %d users x %d items, %d ratings, density %.4f%%",
        inter.n_users, inter.n_items, matrix.nnz, inter.density * 100,
    )
    return inter


# ==========================================================================
# Baseline
# ==========================================================================
class BaselineModel:
    """Regularised bias model: ``mu + b_u + b_i``.

    Biases are damped means, so a movie with two five-star ratings does not get
    the same item bias as a movie with two hundred.
    """

    def __init__(
        self,
        reg_user: float = config.BASELINE_REG_USER,
        reg_item: float = config.BASELINE_REG_ITEM,
    ) -> None:
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.global_mean: float = 3.5
        self.item_bias: np.ndarray = np.zeros(0)
        self.user_bias: np.ndarray = np.zeros(0)

    def fit(self, inter: Interactions) -> "BaselineModel":
        """Fit item biases first, then user biases on the remaining residual."""
        matrix = inter.matrix.tocoo()
        values = matrix.data.astype(np.float64)
        self.global_mean = float(values.mean()) if values.size else 3.5

        resid = values - self.global_mean
        item_sum = np.bincount(matrix.col, weights=resid, minlength=inter.n_items)
        item_cnt = np.bincount(matrix.col, minlength=inter.n_items)
        self.item_bias = item_sum / (item_cnt + self.reg_item)

        resid_u = resid - self.item_bias[matrix.col]
        user_sum = np.bincount(matrix.row, weights=resid_u, minlength=inter.n_users)
        user_cnt = np.bincount(matrix.row, minlength=inter.n_users)
        self.user_bias = user_sum / (user_cnt + self.reg_user)

        logger.info(
            "Baseline fitted: mu=%.3f, item bias sd=%.3f, user bias sd=%.3f",
            self.global_mean, self.item_bias.std(), self.user_bias.std(),
        )
        return self

    def predict(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """Predicted ratings for aligned arrays of user/item indices."""
        return np.clip(
            self.global_mean + self.user_bias[user_idx] + self.item_bias[item_idx], 0.5, 5.0
        )

    def user_bias_from_ratings(self, rated_idx: np.ndarray, values: np.ndarray) -> float:
        """User bias for someone who is not in the training matrix (live/new user).

        Same damped-mean formula as ``fit``, evaluated on whatever ratings we
        currently hold for them. This is the cold-start hook for the bias term.
        """
        if len(rated_idx) == 0:
            return 0.0
        resid = values - self.global_mean - self.item_bias[rated_idx]
        return float(resid.sum() / (len(rated_idx) + self.reg_user))

    def score_candidates(
        self, rated: Mapping[int, float], candidates: np.ndarray, item_index: dict[int, int]
    ) -> np.ndarray:
        """Baseline prediction for a candidate list, for any user known or not."""
        idx = np.array([item_index[m] for m in rated if m in item_index], dtype=int)
        vals = np.array([r for m, r in rated.items() if m in item_index], dtype=np.float64)
        b_u = self.user_bias_from_ratings(idx, vals)
        return np.clip(self.global_mean + b_u + self.item_bias[candidates], 0.5, 5.0)


# ==========================================================================
# Item-item collaborative filtering
# ==========================================================================
class ItemItemCF:
    """Adjusted-cosine item-item CF with co-rating shrinkage."""

    def __init__(
        self,
        topk: int = config.CF_TOPK,
        neighbours: int = config.CF_NEIGHBOURS_K,
        shrinkage: float = config.CF_SHRINKAGE,
        min_co_ratings: int = config.CF_MIN_CO_RATINGS,
    ) -> None:
        self.topk = topk
        self.neighbours = neighbours
        self.shrinkage = shrinkage
        self.min_co_ratings = min_co_ratings
        self.similarity: sparse.csr_matrix | None = None
        self.baseline: BaselineModel | None = None
        self.item_index: dict[int, int] = {}

    def fit(self, inter: Interactions, baseline: BaselineModel) -> "ItemItemCF":
        """Compute the pruned item-item similarity matrix.

        Adjusted cosine = cosine over ratings centred by each *user's* mean, which
        removes the "this user rates everything 4" effect. Shrinkage multiplies
        each similarity by ``n_ij / (n_ij + shrinkage)``.
        """
        self.baseline = baseline
        self.item_index = inter.item_index

        matrix = inter.matrix.tocsr().astype(np.float64)
        # Centre by user mean without densifying: subtract the mean from stored values only.
        counts = np.diff(matrix.indptr)
        sums = np.asarray(matrix.sum(axis=1)).ravel()
        means = np.divide(sums, np.maximum(counts, 1), out=np.zeros_like(sums), where=counts > 0)
        centred = matrix.copy()
        centred.data = centred.data - np.repeat(means, counts)

        items = normalize(centred.T.tocsr()).astype(np.float32)   # (n_items, n_users)
        binary = (inter.matrix.T > 0).astype(np.float32).tocsr()  # co-rating support

        def shrink(block: np.ndarray, start: int, end: int) -> np.ndarray:
            co = np.asarray((binary[start:end] @ binary.T).todense(), dtype=np.float32)
            factor = co / (co + self.shrinkage)
            block = block * factor
            block[co < self.min_co_ratings] = 0.0
            return block

        self.similarity = topk_cosine(items, topk=self.topk, postprocess=shrink)
        logger.info("Item-item CF fitted: %d stored similarities", self.similarity.nnz)
        return self

    def _neighbour_scores(
        self, rated_idx: np.ndarray, residuals: np.ndarray, candidates: np.ndarray
    ) -> np.ndarray:
        """Weighted mean of the user's residuals over each candidate's neighbours."""
        assert self.similarity is not None
        if len(rated_idx) == 0 or len(candidates) == 0:
            return np.zeros(len(candidates))
        sub = np.asarray(self.similarity[candidates][:, rated_idx].todense(), dtype=np.float64)
        if sub.shape[1] > self.neighbours:
            # Keep only the strongest `neighbours` rated items per candidate.
            cut = np.partition(np.abs(sub), -self.neighbours, axis=1)[:, -self.neighbours]
            sub = np.where(np.abs(sub) >= cut[:, None], sub, 0.0)
        denom = np.abs(sub).sum(axis=1)
        num = sub @ residuals
        return np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-9)

    def score_candidates(
        self, rated: Mapping[int, float], candidates: np.ndarray, item_index: dict[int, int] | None = None
    ) -> np.ndarray:
        """Predicted rating for each candidate, working for unseen users too."""
        assert self.baseline is not None
        item_index = item_index or self.item_index
        pairs = [(item_index[m], r) for m, r in rated.items() if m in item_index]
        if not pairs:
            return self.baseline.score_candidates({}, candidates, item_index)
        rated_idx = np.array([p[0] for p in pairs], dtype=int)
        values = np.array([p[1] for p in pairs], dtype=np.float64)

        b_u = self.baseline.user_bias_from_ratings(rated_idx, values)
        base_rated = self.baseline.global_mean + b_u + self.baseline.item_bias[rated_idx]
        residuals = values - base_rated
        base_cand = self.baseline.global_mean + b_u + self.baseline.item_bias[candidates]
        return np.clip(base_cand + self._neighbour_scores(rated_idx, residuals, candidates), 0.5, 5.0)

    def similar_items(self, movie_id: int, movie_ids: np.ndarray, n: int = 20) -> list[tuple[int, float]]:
        """Top-n co-rated neighbours of a movie."""
        assert self.similarity is not None
        idx = self.item_index.get(int(movie_id))
        if idx is None:
            return []
        row = self.similarity.getrow(idx)
        if row.nnz == 0:
            return []
        order = np.argsort(-row.data)[:n]
        return [(int(movie_ids[row.indices[o]]), float(row.data[o])) for o in order]


# ==========================================================================
# Matrix factorisation
# ==========================================================================
class SVDModel:
    """TruncatedSVD over the baseline residual matrix.

    Fold-in for a user who was not in the training matrix is a single projection
    (``residual_row @ V.T``), so live ratings change recommendations immediately
    with no refit.
    """

    def __init__(
        self,
        n_components: int = config.SVD_COMPONENTS,
        random_state: int = config.SVD_RANDOM_STATE,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.components: np.ndarray = np.zeros((0, 0))   # (k, n_items) = V
        self.user_factors: np.ndarray = np.zeros((0, 0))  # (n_users, k)
        self.baseline: BaselineModel | None = None
        self.item_index: dict[int, int] = {}
        self.user_index: dict[int, int] = {}

    def _residual_matrix(self, inter: Interactions, baseline: BaselineModel) -> sparse.csr_matrix:
        coo = inter.matrix.tocoo()
        pred = baseline.predict(coo.row, coo.col)
        return sparse.csr_matrix(
            (coo.data.astype(np.float64) - pred, (coo.row, coo.col)), shape=inter.matrix.shape
        )

    def fit(self, inter: Interactions, baseline: BaselineModel) -> "SVDModel":
        self.baseline = baseline
        self.item_index = inter.item_index
        self.user_index = inter.user_index
        resid = self._residual_matrix(inter, baseline)

        k = max(1, min(self.n_components, min(resid.shape) - 1))
        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        self.user_factors = svd.fit_transform(resid)
        self.components = svd.components_
        logger.info(
            "SVD fitted: k=%d, explained variance %.3f",
            k, float(svd.explained_variance_ratio_.sum()),
        )
        return self

    def _fold_in(self, rated_idx: np.ndarray, residuals: np.ndarray) -> np.ndarray:
        """Project a residual rating vector into factor space."""
        if len(rated_idx) == 0 or self.components.size == 0:
            return np.zeros(self.components.shape[0])
        return self.components[:, rated_idx] @ residuals

    def score_candidates(
        self, rated: Mapping[int, float], candidates: np.ndarray, item_index: dict[int, int] | None = None
    ) -> np.ndarray:
        assert self.baseline is not None
        item_index = item_index or self.item_index
        pairs = [(item_index[m], r) for m, r in rated.items() if m in item_index]
        if not pairs:
            return self.baseline.score_candidates({}, candidates, item_index)
        rated_idx = np.array([p[0] for p in pairs], dtype=int)
        values = np.array([p[1] for p in pairs], dtype=np.float64)

        b_u = self.baseline.user_bias_from_ratings(rated_idx, values)
        residuals = values - (self.baseline.global_mean + b_u + self.baseline.item_bias[rated_idx])
        factors = self._fold_in(rated_idx, residuals)
        pred_resid = factors @ self.components[:, candidates]
        base = self.baseline.global_mean + b_u + self.baseline.item_bias[candidates]
        return np.clip(base + pred_resid, 0.5, 5.0)

    def predict_known(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """Fast path for users that were present at training time."""
        assert self.baseline is not None
        resid = np.einsum(
            "ij,ij->i", self.user_factors[user_idx], self.components[:, item_idx].T
        )
        return np.clip(self.baseline.predict(user_idx, item_idx) + resid, 0.5, 5.0)


class NMFModel:
    """Non-negative matrix factorisation on the raw rating matrix.

    Kept as an alternative to SVD: NMF cannot represent "below average", so it
    tends to lose to residual SVD on RMSE, but its parts-based factors are more
    interpretable. Disabled by default via ``config.TRY_NMF`` because fitting is
    an order of magnitude slower.
    """

    def __init__(self, n_components: int = config.NMF_COMPONENTS, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.model: NMF | None = None
        self.components: np.ndarray = np.zeros((0, 0))
        self.user_factors: np.ndarray = np.zeros((0, 0))
        self.item_index: dict[int, int] = {}

    def fit(self, inter: Interactions) -> "NMFModel":
        self.item_index = inter.item_index
        k = max(1, min(self.n_components, min(inter.matrix.shape) - 1))
        self.model = NMF(
            n_components=k, init="nndsvd", max_iter=200,
            random_state=self.random_state, tol=1e-3,
        )
        self.user_factors = self.model.fit_transform(inter.matrix)
        self.components = self.model.components_
        logger.info("NMF fitted: k=%d, reconstruction err %.3f", k, self.model.reconstruction_err_)
        return self

    def score_candidates(
        self, rated: Mapping[int, float], candidates: np.ndarray, item_index: dict[int, int] | None = None
    ) -> np.ndarray:
        assert self.model is not None
        item_index = item_index or self.item_index
        row = np.zeros((1, self.components.shape[1]), dtype=np.float64)
        for m, r in rated.items():
            if m in item_index:
                row[0, item_index[m]] = r
        factors = self.model.transform(sparse.csr_matrix(row))
        return np.clip((factors @ self.components[:, candidates]).ravel(), 0.5, 5.0)
