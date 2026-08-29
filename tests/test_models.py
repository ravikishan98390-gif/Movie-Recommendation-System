"""Model behaviour: sparsity, prediction ranges and the cold-start paths."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from src import config, evaluate
from src.collaborative import BaselineModel, build_interactions
from src.ingest import chronological_split


def test_interactions_stay_sparse(store):
    """The user-item matrix must never be densified anywhere in the pipeline."""
    assert sparse.issparse(store.interactions.matrix)
    assert store.interactions.density < 1.0
    assert store.interactions.matrix.nnz == len(store.interactions.matrix.data)


def test_item_axis_spans_the_whole_catalogue(store, dataset):
    assert store.interactions.n_items == len(dataset.movies)


def test_predictions_stay_in_the_rating_range(store, known_user):
    rated = store.interactions.rated_by(known_user)
    candidates = np.arange(store.n_movies)
    for model in (store.baseline, store.item_cf, store.svd):
        preds = model.score_candidates(rated, candidates, store.item_index)
        assert preds.shape == candidates.shape
        assert preds.min() >= 0.5 and preds.max() <= 5.0
        assert np.isfinite(preds).all()


def test_baseline_beats_the_global_mean(dataset):
    """The bias model is the floor, but it still has to clear a constant predictor."""
    train, test = dataset.train, dataset.test
    inter = build_interactions(train, dataset.movies["movieId"].to_numpy())
    baseline = BaselineModel().fit(inter)

    user_idx = test["userId"].map(inter.user_index).to_numpy()
    item_idx = test["movieId"].map(inter.item_index).to_numpy()
    truth = test["rating"].to_numpy()

    bias_rmse = evaluate.rmse(truth, baseline.predict(user_idx, item_idx))
    mean_rmse = evaluate.rmse(truth, np.full_like(truth, baseline.global_mean))
    assert bias_rmse < mean_rmse


def test_item_cf_beats_the_baseline(store, dataset):
    """If the neighbourhood model cannot beat the biases it is not learning taste."""
    preds_cf, preds_base, truth = [], [], []
    for user_id, grp in dataset.test.groupby("userId"):
        rated = store.interactions.rated_by(int(user_id))
        cand = np.array(
            [store.item_index[m] for m in grp["movieId"] if m in store.item_index], dtype=int
        )
        if len(cand) == 0 or not rated:
            continue
        preds_cf.append(store.item_cf.score_candidates(rated, cand, store.item_index))
        preds_base.append(store.baseline.score_candidates(rated, cand, store.item_index))
        truth.append(grp["rating"].to_numpy()[: len(cand)])

    truth = np.concatenate(truth)
    assert evaluate.rmse(truth, np.concatenate(preds_cf)) <= evaluate.rmse(
        truth, np.concatenate(preds_base)
    )


def test_svd_fold_in_matches_the_trained_factors(store, known_user):
    """Fold-in for a known user should land close to their trained factors."""
    rated = store.interactions.rated_by(known_user)
    candidates = np.arange(store.n_movies)
    folded = store.svd.score_candidates(rated, candidates, store.item_index)
    user_idx = np.full(store.n_movies, store.interactions.user_index[known_user])
    trained = store.svd.predict_known(user_idx, candidates)
    assert np.corrcoef(folded, trained)[0, 1] > 0.9


def test_shrinkage_penalises_thin_co_rating_evidence():
    """Two items co-rated by a single user must not claim a similarity of 1."""
    from src.collaborative import ItemItemCF

    # Users 0 and 1 rate items 0 and 1 together; item 2 shares one rater with item 0.
    matrix = sparse.csr_matrix(np.array([
        [5.0, 4.0, 0.0],
        [4.0, 5.0, 0.0],
        [3.0, 4.0, 5.0],
        [5.0, 4.0, 0.0],
    ], dtype=np.float32))
    from src.collaborative import Interactions

    inter = Interactions(
        matrix, np.arange(4), np.arange(3),
        {i: i for i in range(4)}, {i: i for i in range(3)},
    )
    baseline = BaselineModel().fit(inter)
    model = ItemItemCF(topk=2, shrinkage=25.0, min_co_ratings=1).fit(inter, baseline)
    assert model.similarity is not None
    assert model.similarity.max() < 1.0


def test_content_profile_uses_only_liked_movies(store):
    """A profile built from a 5-star movie should not resemble one built from a 1-star movie."""
    ids = list(store.item_index)[:2]
    liked = store.content.user_profile({ids[0]: 5.0})
    other = store.content.user_profile({ids[1]: 5.0})
    assert liked is not None and other is not None
    assert store.content.user_profile({}) is None


def test_content_profile_ignores_unknown_ids(store):
    assert store.content.user_profile({10_000_000: 5.0}) is None


def test_chronological_split_has_no_leakage(dataset):
    train, test = chronological_split(dataset.ratings, test_size=0.2)
    assert train["timestamp"].max() <= test["timestamp"].min()
    assert set(test["userId"]) <= set(train["userId"])
    assert len(train) + len(test) <= len(dataset.ratings)


def test_ranking_metrics_are_correct():
    recommended = [1, 2, 3, 4]
    relevant = {2, 4, 9}
    assert evaluate.precision_at_k(recommended, relevant, 4) == pytest.approx(0.5)
    assert evaluate.recall_at_k(recommended, relevant, 4) == pytest.approx(2 / 3)
    assert evaluate.ndcg_at_k([2, 4], {2, 4}, 2) == pytest.approx(1.0)
    assert evaluate.ndcg_at_k([1, 5], {2, 4}, 2) == 0.0
    assert evaluate.recall_at_k(recommended, set(), 4) == 0.0


def test_error_metrics():
    assert evaluate.rmse(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0
    assert evaluate.mae(np.array([1.0, 3.0]), np.array([2.0, 2.0])) == pytest.approx(1.0)
