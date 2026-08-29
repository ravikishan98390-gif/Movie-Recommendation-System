"""Hybrid blending and diversity re-ranking.

Content and collaborative scores live on different scales (cosine in [0, 1] vs a
predicted rating in [0.5, 5]), so both are min-max normalised before blending.

``alpha`` is the weight on the **content** side. It is chosen automatically from
how much we know about the user, because the right blend for someone with three
ratings is not the right blend for someone with three hundred:

* fewer than ``COLD_START_MAX_RATINGS`` ratings -> ``ALPHA_COLD`` (lean content)
* more than ``WARM_START_MIN_RATINGS`` ratings  -> ``ALPHA_WARM`` (lean collaborative)
* in between -> linear interpolation, so the switch is smooth rather than a cliff
"""

from __future__ import annotations

import logging

import numpy as np

from src import config
from src.similarity import normalise_scores

logger = logging.getLogger(__name__)


def auto_alpha(n_ratings: int) -> float:
    """Content weight for a user with ``n_ratings`` known ratings."""
    if n_ratings <= config.COLD_START_MAX_RATINGS:
        return config.ALPHA_COLD
    if n_ratings >= config.WARM_START_MIN_RATINGS:
        return config.ALPHA_WARM
    span = config.WARM_START_MIN_RATINGS - config.COLD_START_MAX_RATINGS
    t = (n_ratings - config.COLD_START_MAX_RATINGS) / span
    return float(config.ALPHA_COLD + t * (config.ALPHA_WARM - config.ALPHA_COLD))


def blend(content_scores: np.ndarray, cf_scores: np.ndarray, alpha: float) -> np.ndarray:
    """Normalise both score sets to [0, 1] and take a convex combination."""
    if len(content_scores) != len(cf_scores):
        raise ValueError("score arrays must align")
    return alpha * normalise_scores(content_scores) + (1.0 - alpha) * normalise_scores(cf_scores)


def apply_mood(scores: np.ndarray, genre_hits: np.ndarray, strength: float = config.MOOD_STRENGTH) -> np.ndarray:
    """Add a mood bonus to already-normalised scores.

    ``genre_hits`` is the per-candidate sum of mood genre weights, itself scaled
    to [0, 1] so the bonus can never exceed ``strength``.
    """
    if genre_hits.size == 0 or genre_hits.max() <= 0:
        return scores
    return scores + strength * (genre_hits / genre_hits.max())


def mmr_rerank(
    scores: np.ndarray,
    similarity: np.ndarray,
    n: int,
    lambda_: float = config.MMR_LAMBDA,
) -> np.ndarray:
    """Maximal Marginal Relevance re-rank.

    Greedily picks the item maximising
    ``lambda * relevance - (1 - lambda) * max_similarity_to_already_picked``.

    ``lambda_ = 1`` reproduces the plain score ordering; ``lambda_ = 0`` chases
    novelty and ignores the model. The UI's diversity slider is exactly ``1 - lambda_``.

    Returns positions into ``scores``, best first.
    """
    n_items = len(scores)
    n = min(n, n_items)
    if n_items == 0:
        return np.zeros(0, dtype=int)
    if lambda_ >= 0.999 or n_items == 1:
        return np.argsort(-scores)[:n]

    relevance = normalise_scores(scores)
    selected: list[int] = []
    remaining = np.ones(n_items, dtype=bool)
    max_sim = np.zeros(n_items)

    first = int(np.argmax(relevance))
    selected.append(first)
    remaining[first] = False
    max_sim = np.maximum(max_sim, similarity[first])

    while len(selected) < n and remaining.any():
        mmr = lambda_ * relevance - (1.0 - lambda_) * max_sim
        mmr[~remaining] = -np.inf
        pick = int(np.argmax(mmr))
        selected.append(pick)
        remaining[pick] = False
        max_sim = np.maximum(max_sim, similarity[pick])

    return np.array(selected, dtype=int)


def intra_list_diversity(similarity: np.ndarray) -> float:
    """1 - mean pairwise similarity of a recommendation list (higher is more varied)."""
    k = similarity.shape[0]
    if k < 2:
        return 0.0
    iu = np.triu_indices(k, k=1)
    return float(1.0 - similarity[iu].mean())
