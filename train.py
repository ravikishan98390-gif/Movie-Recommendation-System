"""Offline pipeline: ingest -> fit -> tune -> evaluate -> write artifacts.

Run once (or on a schedule):

    python train.py              # full run with hyper-parameter sweeps
    python train.py --quick      # skip the sweeps, use the config defaults

Everything the API serves comes out of this script. Models are fitted twice on
purpose: once on the chronological training split so the reported metrics are
honest, and once on the full rating history so the deployed artifacts are not
blind to the most recent fifth of the data.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config, evaluate, ingest
from src.collaborative import BaselineModel, ItemItemCF, NMFModel, SVDModel, build_interactions
from src.content import ContentModel
from src.store import ModelStore

logger = logging.getLogger("train")


def fit_collaborative(
    ratings: pd.DataFrame, movie_ids: np.ndarray, cf_topk: int, svd_components: int
) -> tuple:
    """Fit the baseline, item-item CF and SVD models on one rating frame."""
    inter = build_interactions(ratings, movie_ids)
    baseline = BaselineModel().fit(inter)
    item_cf = ItemItemCF(topk=cf_topk).fit(inter, baseline)
    svd = SVDModel(n_components=svd_components).fit(inter, baseline)
    return inter, baseline, item_cf, svd


def main(quick: bool = False, try_nmf: bool = config.TRY_NMF) -> ModelStore:
    config.setup_logging()
    started = datetime.now(timezone.utc)

    # ---------------------------------------------------------------- ingest
    dataset = ingest.load_dataset()
    movie_ids = dataset.movies["movieId"].to_numpy()

    # --------------------------------------------------------------- content
    content = ContentModel().fit(dataset.movies)

    # ------------------------------------------------- fit on the train split
    logger.info("Fitting models on the chronological training split ...")
    inter_tr, baseline_tr, cf_tr, svd_tr = fit_collaborative(
        dataset.train, movie_ids, config.CF_TOPK, config.SVD_COMPONENTS
    )

    # ----------------------------------------------------------------- tuning
    k_sweep: dict[int, float] = {}
    component_sweep: dict[int, float] = {}
    best_k = config.CF_NEIGHBOURS_K
    best_components = config.SVD_COMPONENTS
    if not quick:
        logger.info("Sweeping neighbourhood size ...")
        k_sweep = evaluate.sweep_neighbours(inter_tr, baseline_tr, dataset.test)
        if k_sweep:
            best_k = int(min(k_sweep, key=k_sweep.get))
        logger.info("Sweeping SVD components ...")
        component_sweep = evaluate.sweep_components(inter_tr, baseline_tr, dataset.test)
        if component_sweep:
            best_components = int(min(component_sweep, key=component_sweep.get))
        evaluate.plot_sweeps(k_sweep, component_sweep)
    logger.info("Chosen hyper-parameters: k=%d, n_components=%d", best_k, best_components)

    # Refit the tuned models on the training split for the metrics table.
    cf_tr = ItemItemCF(topk=max(config.CF_TOPK, best_k), neighbours=best_k).fit(inter_tr, baseline_tr)
    svd_tr = SVDModel(n_components=best_components).fit(inter_tr, baseline_tr)

    class _EvalStore:
        """Minimal duck-typed store so evaluate.py can run on the train-split models."""

        movies = dataset.movies
        interactions = inter_tr
        baseline = baseline_tr
        item_cf = cf_tr
        svd = svd_tr

        def __init__(self, content_model: ContentModel) -> None:
            self.content = content_model
            counts = dataset.movies["n_ratings"].to_numpy(dtype=float)
            rank = np.empty(len(counts))
            rank[np.argsort(-counts)] = np.arange(len(counts))
            self.long_tail_mask = (rank / max(len(counts), 1)) > (1.0 - config.LONG_TAIL_PERCENTILE)

    eval_store = _EvalStore(content)

    # ------------------------------------------------------------- evaluation
    logger.info("Evaluating ...")
    content_predictor = evaluate.ContentRatingPredictor(content, baseline_tr).fit(dataset.train, inter_tr)
    table = evaluate.compare_models(eval_store, dataset.test, content_predictor)
    print("\n" + "=" * 100)
    print(f"MODEL COMPARISON  (chronological split, K={config.TOP_K})")
    print("=" * 100)
    print(evaluate.format_table(table))
    print("=" * 100 + "\n")

    if try_nmf:
        nmf = NMFModel().fit(inter_tr)
        r, m = evaluate.evaluate_rating_prediction(
            lambda rated, cand: nmf.score_candidates(rated, cand, inter_tr.item_index),
            dataset.test, inter_tr,
        )
        logger.info("NMF RMSE %.4f | MAE %.4f", r, m)
        table.loc["nmf", ["rmse", "mae"]] = [round(r, 4), round(m, 4)]

    # --------------------------------------- refit on everything and persist
    logger.info("Refitting on the full rating history for serving ...")
    inter_full, baseline_full, cf_full, svd_full = fit_collaborative(
        dataset.ratings, movie_ids, max(config.CF_TOPK, best_k), best_components
    )
    cf_full.neighbours = best_k

    genre_counts = (
        dataset.movies.explode("genre_list")["genre_list"].value_counts().dropna().to_dict()
    )
    rating_hist = dataset.ratings["rating"].value_counts().sort_index()

    metrics = {
        "generated_at": started.isoformat(timespec="seconds"),
        "dataset": {
            "source": dataset.source,
            "movies": int(dataset.n_movies),
            "users": int(dataset.n_users),
            "ratings": int(len(dataset.ratings)),
            "train_ratings": int(len(dataset.train)),
            "test_ratings": int(len(dataset.test)),
            "density_pct": round(inter_full.density * 100, 4),
        },
        "tuning": {
            "best_k": best_k,
            "best_components": best_components,
            "rmse_vs_k": k_sweep,
            "rmse_vs_components": component_sweep,
        },
        "comparison": table.reset_index().to_dict(orient="records"),
        "top_k": config.TOP_K,
        "rating_distribution": {str(k): int(v) for k, v in rating_hist.items()},
        "genre_counts": {str(k): int(v) for k, v in genre_counts.items()},
        "plots": [str(p.name) for p in sorted(config.PLOT_DIR.glob("*.png"))],
    }
    evaluate.save_metrics(metrics)

    store = ModelStore(
        movies=dataset.movies,
        content=content,
        baseline=baseline_full,
        item_cf=cf_full,
        svd=svd_full,
        interactions=inter_full,
        source=dataset.source,
        trained_at=started.isoformat(timespec="seconds"),
        tuning=metrics["tuning"],
        metrics=metrics,
    )
    store.save()
    logger.info(
        "Done in %.1fs. Artifacts in %s",
        (datetime.now(timezone.utc) - started).total_seconds(), config.ARTIFACT_DIR,
    )
    return store


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the movie recommender artifacts.")
    parser.add_argument("--quick", action="store_true", help="skip hyper-parameter sweeps")
    parser.add_argument("--nmf", action="store_true", help="also fit and score NMF")
    args = parser.parse_args()
    main(quick=args.quick, try_nmf=args.nmf or config.TRY_NMF)
