"""Similarity, blending and re-ranking maths."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from sklearn.preprocessing import normalize

from src import config, hybrid
from src.similarity import normalise_scores, topk_cosine


def test_topk_cosine_matches_dense_cosine():
    """The blocked top-k routine must agree with a plain dense cosine."""
    rng = np.random.default_rng(0)
    matrix = normalize(sparse.csr_matrix(rng.random((30, 12))))
    sim = topk_cosine(matrix, topk=29, block_size=7)
    dense = (matrix @ matrix.T).toarray()
    np.fill_diagonal(dense, 0.0)
    assert np.allclose(sim.toarray(), dense, atol=1e-5)


def test_topk_cosine_excludes_self_and_respects_k():
    rng = np.random.default_rng(1)
    matrix = normalize(sparse.csr_matrix(rng.random((25, 8))))
    sim = topk_cosine(matrix, topk=4)
    assert sim.diagonal().sum() == 0.0
    assert np.diff(sim.indptr).max() <= 4


def test_identical_rows_are_perfectly_similar():
    matrix = normalize(sparse.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])))
    sim = topk_cosine(matrix, topk=2)
    assert sim[0, 1] == pytest.approx(1.0, abs=1e-6)
    assert sim[0, 2] == pytest.approx(0.0, abs=1e-6)


def test_normalise_scores_bounds_and_flat_input():
    assert normalise_scores(np.array([2.0, 4.0, 6.0])).tolist() == [0.0, 0.5, 1.0]
    assert np.all(normalise_scores(np.array([3.0, 3.0, 3.0])) == 0.5)
    assert normalise_scores(np.array([])).size == 0


def test_auto_alpha_switches_on_history_size():
    """Few ratings lean content, many lean collaborative, and the move is monotone."""
    cold = hybrid.auto_alpha(1)
    warm = hybrid.auto_alpha(100)
    mid = hybrid.auto_alpha((config.COLD_START_MAX_RATINGS + config.WARM_START_MIN_RATINGS) // 2)
    assert cold == config.ALPHA_COLD
    assert warm == config.ALPHA_WARM
    assert warm < mid < cold


def test_blend_is_a_convex_combination():
    content = np.array([0.0, 1.0, 2.0])
    collab = np.array([2.0, 1.0, 0.0])
    assert np.allclose(hybrid.blend(content, collab, 1.0), normalise_scores(content))
    assert np.allclose(hybrid.blend(content, collab, 0.0), normalise_scores(collab))
    blended = hybrid.blend(content, collab, 0.5)
    assert blended.min() >= 0.0 and blended.max() <= 1.0


def test_blend_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        hybrid.blend(np.zeros(3), np.zeros(4), 0.5)


def test_mmr_lambda_one_is_plain_ranking():
    scores = np.array([0.1, 0.9, 0.5])
    sim = np.eye(3)
    assert hybrid.mmr_rerank(scores, sim, n=3, lambda_=1.0).tolist() == [1, 2, 0]


def test_mmr_demotes_a_near_duplicate():
    """Items 0 and 1 are near-identical; MMR should not put them back to back."""
    scores = np.array([1.0, 0.98, 0.90])
    sim = np.array([[1.0, 0.99, 0.05], [0.99, 1.0, 0.05], [0.05, 0.05, 1.0]])
    order = hybrid.mmr_rerank(scores, sim, n=2, lambda_=0.5)
    assert order.tolist() == [0, 2]


def test_intra_list_diversity_range():
    assert hybrid.intra_list_diversity(np.ones((3, 3))) == pytest.approx(0.0)
    assert hybrid.intra_list_diversity(np.eye(3)) == pytest.approx(1.0)
    assert hybrid.intra_list_diversity(np.ones((1, 1))) == 0.0
