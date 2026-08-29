"""Offline evaluation.

Two families of metric, because they answer different questions:

*Rating prediction* (RMSE, MAE) - "how close is the predicted star rating?"
*Ranking* (Precision@K, Recall@K, NDCG@K) - "is the top of the list any good?"

Plus three list-quality metrics that stop a model from looking good for the wrong
reason: catalogue coverage, intra-list diversity and average popularity. A model
that recommends the same ten blockbusters to everybody can post a respectable
RMSE and still be useless, and these three make that visible.

The split is chronological (see ``ingest.chronological_split``), so nothing in
the training set post-dates anything in the test set.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src import config, hybrid
from src.collaborative import BaselineModel, Interactions, ItemItemCF, SVDModel, build_interactions
from src.content import ContentModel

logger = logging.getLogger(__name__)

ScoreFn = Callable[[Mapping[int, float], np.ndarray], np.ndarray]


# ==========================================================================
# Point metrics
# ==========================================================================
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if y_true.size else float("nan")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred))) if y_true.size else float("nan")


# ==========================================================================
# Ranking metrics
# ==========================================================================
def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Share of the top-k that the user actually liked."""
    if k == 0:
        return 0.0
    top = list(recommended)[:k]
    return sum(1 for i in top if i in relevant) / float(k)


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Share of the user's liked items that made the top-k."""
    if not relevant:
        return 0.0
    top = list(recommended)[:k]
    return sum(1 for i in top if i in relevant) / float(len(relevant))


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    top = list(recommended)[:k]
    gains = np.array([1.0 if i in relevant else 0.0 for i in top])
    if gains.sum() == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
    dcg = float((gains * discounts).sum())
    ideal_n = min(len(relevant), k)
    idcg = float(discounts[:ideal_n].sum())
    return dcg / idcg if idcg > 0 else 0.0


# ==========================================================================
# Predictors
# ==========================================================================
@dataclass
class ContentRatingPredictor:
    """Turns a content cosine into a star rating.

    The content model ranks well but has no notion of "3.5 stars", so it is
    calibrated against the training ratings with a one-dimensional least-squares
    fit on top of the bias baseline. Without this it cannot appear in an RMSE
    table at all, and the table is more useful with it than without.
    """

    content: ContentModel
    baseline: BaselineModel
    slope: float = 0.0

    def fit(self, train: pd.DataFrame, inter: Interactions, sample: int = 20_000) -> "ContentRatingPredictor":
        df = train.sample(min(sample, len(train)), random_state=0) if len(train) > sample else train
        cos, resid = [], []
        for user_id, grp in df.groupby("userId"):
            rated = {int(m): float(r) for m, r in zip(grp["movieId"], grp["rating"])}
            idx = np.array([inter.item_index[m] for m in rated if m in inter.item_index], dtype=int)
            if len(idx) < 2:
                continue
            # Leave-one-out would be ideal; the profile is built from the same
            # ratings, so we settle for the profile minus nothing and accept the
            # slight optimism, which affects only this calibration constant.
            profile = self.content.user_profile(rated)
            scores = self.content.score_candidates(profile, idx)
            u_idx = np.full(len(idx), inter.user_index[int(user_id)])
            base = self.baseline.predict(u_idx, idx)
            values = np.array([rated[int(inter.movie_ids[i])] for i in idx])
            cos.append(scores - scores.mean())
            resid.append(values - base)
        if cos:
            x = np.concatenate(cos)
            y = np.concatenate(resid)
            denom = float((x * x).sum())
            self.slope = float((x * y).sum() / denom) if denom > 1e-9 else 0.0
        return self

    def predict(self, rated: Mapping[int, float], candidates: np.ndarray, item_index: dict[int, int]) -> np.ndarray:
        profile = self.content.user_profile(rated)
        cos = self.content.score_candidates(profile, candidates)
        base = self.baseline.score_candidates(rated, candidates, item_index)
        return np.clip(base + self.slope * (cos - cos.mean() if cos.size else cos), 0.5, 5.0)


def build_predictors(store_like, content_predictor: ContentRatingPredictor) -> dict[str, ScoreFn]:
    """Map method name -> ``f(rated, candidate_idx) -> predicted ratings``."""
    item_index = store_like.interactions.item_index

    def baseline_fn(rated, cand):
        return store_like.baseline.score_candidates(rated, cand, item_index)

    def cf_fn(rated, cand):
        return store_like.item_cf.score_candidates(rated, cand, item_index)

    def svd_fn(rated, cand):
        return store_like.svd.score_candidates(rated, cand, item_index)

    def content_fn(rated, cand):
        return content_predictor.predict(rated, cand, item_index)

    def hybrid_fn(rated, cand):
        alpha = hybrid.auto_alpha(len(rated))
        return alpha * content_fn(rated, cand) + (1 - alpha) * (cf_fn(rated, cand) + svd_fn(rated, cand)) / 2

    return {
        "baseline": baseline_fn,
        "content": content_fn,
        "item-cf": cf_fn,
        "svd": svd_fn,
        "hybrid": hybrid_fn,
    }


# ==========================================================================
# Full evaluation
# ==========================================================================
def evaluate_rating_prediction(
    predict: ScoreFn, test: pd.DataFrame, inter: Interactions
) -> tuple[float, float]:
    """RMSE and MAE over the held-out ratings, one user at a time."""
    preds, truth = [], []
    for user_id, grp in test.groupby("userId"):
        rated = inter.rated_by(int(user_id))          # training history only
        cand = np.array(
            [inter.item_index[m] for m in grp["movieId"] if m in inter.item_index], dtype=int
        )
        if len(cand) == 0:
            continue
        preds.append(np.asarray(predict(rated, cand), dtype=float))
        truth.append(grp["rating"].to_numpy(dtype=float)[: len(cand)])
    if not preds:
        return float("nan"), float("nan")
    y_pred, y_true = np.concatenate(preds), np.concatenate(truth)
    return rmse(y_true, y_pred), mae(y_true, y_pred)


def evaluate_ranking(
    predict: ScoreFn,
    test: pd.DataFrame,
    inter: Interactions,
    content: ContentModel,
    popularity_percentile: np.ndarray,
    long_tail_mask: np.ndarray,
    k: int = config.TOP_K,
    max_users: int = config.EVAL_MAX_USERS,
    relevance: float = config.RELEVANCE_THRESHOLD,
) -> dict[str, float]:
    """Top-k ranking quality plus coverage, diversity and popularity bias."""
    users = (
        test[test["rating"] >= relevance]["userId"].drop_duplicates().to_numpy()
    )
    if len(users) > max_users:
        rng = np.random.default_rng(config.SVD_RANDOM_STATE)
        users = rng.choice(users, size=max_users, replace=False)

    precisions, recalls, ndcgs, diversities, pops, tails = [], [], [], [], [], []
    recommended_items: set[int] = set()
    all_items = np.arange(inter.n_items)

    for user_id in users:
        rated = inter.rated_by(int(user_id))
        seen = np.array([inter.item_index[m] for m in rated if m in inter.item_index], dtype=int)
        mask = np.ones(inter.n_items, dtype=bool)
        mask[seen] = False
        candidates = all_items[mask]
        if candidates.size == 0:
            continue

        scores = np.asarray(predict(rated, candidates), dtype=float)
        top = candidates[np.argsort(-scores)[:k]]

        grp = test[test["userId"] == user_id]
        relevant = {
            inter.item_index[m]
            for m, r in zip(grp["movieId"], grp["rating"])
            if r >= relevance and m in inter.item_index
        }
        precisions.append(precision_at_k(top, relevant, k))
        recalls.append(recall_at_k(top, relevant, k))
        ndcgs.append(ndcg_at_k(top, relevant, k))

        sim = content.pairwise(top)
        diversities.append(hybrid.intra_list_diversity(sim))
        pops.append(float(popularity_percentile[top].mean()))
        tails.append(float(long_tail_mask[top].mean()))
        recommended_items.update(int(t) for t in top)

    def _mean(values: list[float]) -> float:
        return round(float(np.mean(values)), 4) if values else 0.0

    return {
        f"precision@{k}": _mean(precisions),
        f"recall@{k}": _mean(recalls),
        f"ndcg@{k}": _mean(ndcgs),
        "coverage": round(len(recommended_items) / max(inter.n_items, 1), 4),
        "diversity": _mean(diversities),
        "avg_popularity": _mean(pops),
        "long_tail_share": _mean(tails),
        "n_eval_users": len(users),
    }


def compare_models(
    store_like,
    test: pd.DataFrame,
    content_predictor: ContentRatingPredictor,
    k: int = config.TOP_K,
) -> pd.DataFrame:
    """Run every model through both metric families and return the comparison table."""
    inter = store_like.interactions
    counts = store_like.movies["n_ratings"].to_numpy(dtype=float)
    percentile = pd.Series(counts).rank(pct=True).to_numpy()
    long_tail = store_like.long_tail_mask

    rows = []
    for name, fn in build_predictors(store_like, content_predictor).items():
        r, m = evaluate_rating_prediction(fn, test, inter)
        ranking = evaluate_ranking(fn, test, inter, store_like.content, percentile, long_tail, k=k)
        rows.append({"model": name, "rmse": round(r, 4), "mae": round(m, 4), **ranking})
        logger.info("%-9s RMSE %.4f | MAE %.4f | P@%d %.4f | NDCG@%d %.4f",
                    name, r, m, k, ranking[f"precision@{k}"], k, ranking[f"ndcg@{k}"])
    table = pd.DataFrame(rows).set_index("model")
    return table


def format_table(table: pd.DataFrame) -> str:
    """Pretty fixed-width rendering for the console and the README."""
    return table.to_string(float_format=lambda v: f"{v:8.4f}")


# ==========================================================================
# Hyper-parameter sweeps
# ==========================================================================
def sweep_neighbours(
    inter: Interactions,
    baseline: BaselineModel,
    test: pd.DataFrame,
    ks: Sequence[int] = config.K_SWEEP,
) -> dict[int, float]:
    """RMSE as a function of the neighbourhood size k for item-item CF.

    The similarity matrix is fitted once at the largest k and then truncated at
    prediction time, so the sweep costs one fit rather than ``len(ks)``.
    """
    model = ItemItemCF(topk=max(ks)).fit(inter, baseline)
    out: dict[int, float] = {}
    for k in ks:
        model.neighbours = int(k)
        r, _ = evaluate_rating_prediction(
            lambda rated, cand: model.score_candidates(rated, cand, inter.item_index), test, inter
        )
        out[int(k)] = round(r, 4)
        logger.info("item-cf k=%-3d RMSE %.4f", k, r)
    return out


def sweep_components(
    inter: Interactions,
    baseline: BaselineModel,
    test: pd.DataFrame,
    components: Sequence[int] = config.COMPONENT_SWEEP,
) -> dict[int, float]:
    """RMSE as a function of the number of SVD factors."""
    out: dict[int, float] = {}
    for n in components:
        if n >= min(inter.matrix.shape):
            continue
        model = SVDModel(n_components=int(n)).fit(inter, baseline)
        r, _ = evaluate_rating_prediction(
            lambda rated, cand: model.score_candidates(rated, cand, inter.item_index), test, inter
        )
        out[int(n)] = round(r, 4)
        logger.info("svd k=%-3d RMSE %.4f", n, r)
    return out


def plot_sweeps(k_sweep: dict[int, float], component_sweep: dict[int, float]) -> list[str]:
    """Save both sweep curves to ``artifacts/plots``. Returns the written paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[str] = []
    for data, xlabel, title, filename in (
        (k_sweep, "neighbours (k)", "Item-item CF: RMSE vs neighbourhood size", "rmse_vs_k.png"),
        (component_sweep, "components", "SVD: RMSE vs number of factors", "rmse_vs_components.png"),
    ):
        if not data:
            continue
        xs = sorted(data)
        ys = [data[x] for x in xs]
        fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
        ax.plot(xs, ys, marker="o", color="#F2A93B", linewidth=1.6)
        best = int(min(data, key=data.get))
        ax.scatter([best], [data[best]], color="#0B0B0F", zorder=3, s=28)
        ax.annotate(f"best={best}", (best, data[best]), textcoords="offset points",
                    xytext=(6, 8), fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("RMSE")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, linewidth=0.6)
        fig.tight_layout()
        path = config.PLOT_DIR / filename
        fig.savefig(path)
        plt.close(fig)
        written.append(str(path))
        logger.info("Wrote %s", path)
    return written


def save_metrics(payload: dict, path=config.METRICS_PATH) -> None:
    """Persist the evaluation summary that ``GET /metrics`` serves."""
    path.write_text(json.dumps(payload, indent=2, default=float))
    logger.info("Metrics written to %s", path)
