"""The recommendation engine: the online half of the system.

Every request runs the same four explicit stages:

1. **Candidate generation** - narrow the catalogue to ~300 plausible movies using
   the user's own history (content neighbours + co-rated neighbours) topped up
   with popular titles. Scoring the whole catalogue per request would work at
   this scale and fall over at any other.
2. **Scoring** - predict a rating for each candidate with the requested model.
3. **Re-ranking** - MMR pass that trades a little predicted accuracy for variety.
4. **Filtering** - drop everything the user has already rated and apply the
   year / rating / genre filters coming from the UI.

Hard filters are applied to the candidate pool *before* scoring as well, purely
as an optimisation; stage 4 still runs afterwards as the authoritative pass.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np
from rapidfuzz import fuzz, process

from src import config, hybrid
from src.explain import Explainer
from src.similarity import normalise_scores
from src.storage import Database
from src.store import ModelStore

logger = logging.getLogger(__name__)

Method = Literal["content", "cf", "svd", "hybrid", "baseline"]
METHODS: tuple[str, ...] = ("content", "cf", "svd", "hybrid", "baseline")


@dataclass
class Filters:
    """UI-driven hard filters. ``None`` means 'no constraint'."""

    genres: Sequence[str] | None = None
    min_year: int | None = None
    max_year: int | None = None
    min_rating: float | None = None
    exclude: set[int] = field(default_factory=set)   # movie *ids* to drop
    exclude_seen: bool = True


def _clean_id(value) -> int | None:
    """NaN-safe int for the optional IMDb columns."""
    try:
        if value is None or value != value:  # NaN
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _clean_float(value, places: int = 1) -> float | None:
    """NaN-safe round for the optional IMDb columns."""
    try:
        if value is None or value != value:
            return None
        return round(float(value), places)
    except (TypeError, ValueError):
        return None


def _trigrams(text: str) -> set[str]:
    """Lowercase alphanumeric character trigrams of ``text``."""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    return {cleaned[i:i + 3] for i in range(len(cleaned) - 2) if " " not in cleaned[i:i + 3]}


class RecommendationEngine:
    """Orchestrates the four stages and exposes the product-level features."""

    def __init__(self, store: ModelStore, db: Database | None = None) -> None:
        self.store = store
        self.db = db or Database()
        self.explainer = Explainer(store)
        self._titles = store.movies["clean_title"].tolist()
        self._title_with_year = store.movies["title"].tolist()
        # Character trigrams per title, used to veto nonsense matches that
        # WRatio's length scaling would otherwise let through on short titles.
        self._title_trigrams = [_trigrams(t) for t in self._titles]
        self._genre_sets = [set(g) for g in store.movies["genre_list"]]

    # ==================================================================
    # User state
    # ==================================================================
    def user_ratings(self, user_id: int) -> dict[int, float]:
        """Training ratings for the user, overridden by anything rated live."""
        merged = dict(self.store.base_ratings(user_id))
        merged.update(self.db.get_ratings(user_id))
        return merged

    def is_cold_start(self, user_id: int) -> bool:
        """True when we know too little about the user to trust collaborative signals."""
        return len(self.user_ratings(user_id)) < config.COLD_START_MAX_RATINGS

    # ==================================================================
    # Stage 1 - candidate generation
    # ==================================================================
    def candidate_generation(
        self,
        rated: Mapping[int, float],
        filters: Filters | None = None,
        n_candidates: int = config.N_CANDIDATES,
    ) -> np.ndarray:
        """Return up to ``n_candidates`` item indices worth scoring.

        Cold start (no ratings at all) falls back to the popularity ordering,
        which is the only signal available for a user we have never seen.
        """
        store = self.store
        pool: dict[int, float] = {}

        rated_idx = [store.item_index[m] for m in rated if m in store.item_index]
        if rated_idx:
            # Seed from the user's strongest ratings; each seed contributes its
            # content and co-rating neighbourhoods, weighted by how much they liked it.
            seeds = sorted(rated.items(), key=lambda kv: -kv[1])[:20]
            for movie_id, rating in seeds:
                idx = store.item_index.get(int(movie_id))
                if idx is None:
                    continue
                weight = max(rating - 2.5, 0.1)
                for sim_matrix in (store.content.similarity, store.item_cf.similarity):
                    if sim_matrix is None:
                        continue
                    row = sim_matrix.getrow(idx)
                    for col, val in zip(row.indices, row.data):
                        pool[int(col)] = pool.get(int(col), 0.0) + weight * float(val)

        # Top up with popular titles so the pool is never thin and new items in
        # the head of the catalogue still get a chance.
        for idx in store.popular_order:
            if len(pool) >= n_candidates * 2:
                break
            pool.setdefault(int(idx), 0.0)

        candidates = np.array(sorted(pool, key=lambda i: -pool[i]), dtype=int)
        if filters is not None:
            candidates = self.filter_candidates(candidates, rated, filters)
        return candidates[:n_candidates]

    # ==================================================================
    # Stage 2 - scoring
    # ==================================================================
    def score(
        self,
        rated: Mapping[int, float],
        candidates: np.ndarray,
        method: Method = "hybrid",
        mood: str | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Predict a rating and a ranking score for every candidate.

        ``predicted`` is always an estimated star rating (the mean of the two
        collaborative predictors) so the badge in the UI means the same thing
        whichever ranking method is selected. ``ranking`` is what the list is
        actually sorted by and does depend on the method.
        """
        store = self.store
        if len(candidates) == 0:
            empty = np.zeros(0)
            return {"ranking": empty, "predicted": empty, "content": empty,
                    "cf": empty, "alpha": config.ALPHA_DEFAULT}

        profile = store.content.user_profile(rated)
        content_scores = store.content.score_candidates(profile, candidates)
        cf_scores = store.item_cf.score_candidates(rated, candidates, store.item_index)
        svd_scores = store.svd.score_candidates(rated, candidates, store.item_index)
        base_scores = store.baseline.score_candidates(rated, candidates, store.item_index)
        predicted = (cf_scores + svd_scores) / 2.0

        alpha = hybrid.auto_alpha(len(rated))
        if method == "content":
            ranking = normalise_scores(content_scores)
        elif method == "cf":
            ranking = normalise_scores(cf_scores)
        elif method == "svd":
            ranking = normalise_scores(svd_scores)
        elif method == "baseline":
            ranking = normalise_scores(base_scores)
        else:  # hybrid
            ranking = hybrid.blend(content_scores, (cf_scores + svd_scores) / 2.0, alpha)

        if mood and mood in config.MOODS:
            weights = config.MOODS[mood]
            vocab = store.content.genre_vocab
            w = np.array([weights.get(g, 0.0) for g in vocab], dtype=np.float64)
            hits = np.asarray(store.content.genre_vector(candidates) @ w).ravel()
            ranking = hybrid.apply_mood(ranking, hits)

        return {
            "ranking": ranking,
            "predicted": predicted,
            "content": content_scores,
            "cf": cf_scores,
            "svd": svd_scores,
            "baseline": base_scores,
            "alpha": alpha,
        }

    # ==================================================================
    # Stage 3 - re-ranking
    # ==================================================================
    def rerank(self, candidates: np.ndarray, ranking: np.ndarray, n: int, diversity: float) -> np.ndarray:
        """MMR pass. ``diversity`` is the UI slider in [0, 1]; lambda = 1 - diversity."""
        if len(candidates) == 0:
            return np.zeros(0, dtype=int)
        lambda_ = float(np.clip(1.0 - diversity, 0.0, 1.0))
        if lambda_ >= 0.999:
            return np.argsort(-ranking)[:n]
        # MMR is O(k * n) with a dense k x k similarity, so only re-rank a
        # shortlist of the strongest candidates rather than the whole pool.
        shortlist = np.argsort(-ranking)[: max(n * 4, 40)]
        sim = self.store.content.pairwise(candidates[shortlist])
        order = hybrid.mmr_rerank(ranking[shortlist], sim, n=n, lambda_=lambda_)
        return shortlist[order]

    # ==================================================================
    # Stage 4 - filtering
    # ==================================================================
    def filter_candidates(
        self, candidates: np.ndarray, rated: Mapping[int, float], filters: Filters
    ) -> np.ndarray:
        """Drop seen items and apply the year / rating / genre constraints."""
        if len(candidates) == 0:
            return candidates
        movies = self.store.movies
        keep = np.ones(len(candidates), dtype=bool)

        if filters.exclude_seen and rated:
            seen = {self.store.item_index[m] for m in rated if m in self.store.item_index}
            keep &= ~np.isin(candidates, list(seen)) if seen else keep
        if filters.exclude:
            drop = [self.store.item_index[m] for m in filters.exclude if m in self.store.item_index]
            if drop:
                keep &= ~np.isin(candidates, drop)

        years = movies["year"].to_numpy()[candidates]
        if filters.min_year is not None:
            keep &= np.nan_to_num(years, nan=-1) >= filters.min_year
        if filters.max_year is not None:
            keep &= np.nan_to_num(years, nan=10_000) <= filters.max_year
        if filters.min_rating is not None:
            keep &= movies["avg_rating"].to_numpy()[candidates] >= filters.min_rating
        if filters.genres:
            wanted = set(filters.genres)
            keep &= np.array([bool(wanted & self._genre_sets[i]) for i in candidates])
        return candidates[keep]

    # ==================================================================
    # Public recommendation surfaces
    # ==================================================================
    def recommend_for_user(
        self,
        user_id: int,
        n: int = config.DEFAULT_N,
        method: Method = "hybrid",
        diversity: float = 1.0 - config.MMR_LAMBDA,
        mood: str | None = None,
        filters: Filters | None = None,
    ) -> dict:
        """Full pipeline for one user. Returns the payload the API serves."""
        rated = self.user_ratings(user_id)
        filters = filters or Filters()

        candidates = self.candidate_generation(rated, filters)              # 1
        scores = self.score(rated, candidates, method=method, mood=mood)    # 2
        order = self.rerank(candidates, scores["ranking"], n=n * 2, diversity=diversity)  # 3
        chosen = candidates[order]
        chosen = self.filter_candidates(chosen, rated, filters)[:n]         # 4

        keep_pos = {int(c): i for i, c in enumerate(candidates)}
        positions = np.array([keep_pos[int(c)] for c in chosen], dtype=int)
        reasons = self.explainer.explain_batch(chosen, rated, mood=mood)

        items = [
            self.payload(
                int(idx),
                predicted=float(scores["predicted"][pos]),
                score=float(scores["ranking"][pos]),
                reason=reason,
            )
            for idx, pos, reason in zip(chosen, positions, reasons)
        ]
        return {
            "user_id": user_id,
            "method": method,
            "count": len(items),
            "alpha": round(float(scores["alpha"]), 3),
            "cold_start": len(rated) < config.COLD_START_MAX_RATINGS,
            "n_user_ratings": len(rated),
            "diversity": diversity,
            "mood": mood,
            "long_tail_share": self.long_tail_share([i["movieId"] for i in items]),
            "items": items,
        }

    def recommend_by_movie(self, title_or_id: str | int, n: int = config.DEFAULT_N) -> dict:
        """'More like this'. Blends content similarity with co-rating similarity."""
        idx = self._resolve_movie(title_or_id)
        if idx is None:
            suggestions = self.search(str(title_or_id), limit=5)["suggestions"]
            return {"query": str(title_or_id), "source": None, "items": [], "suggestions": suggestions}

        store = self.store
        content_row = store.content.similarity.getrow(idx)
        cf_row = store.item_cf.similarity.getrow(idx) if store.item_cf.similarity is not None else None

        pool: dict[int, float] = {}
        for col, val in zip(content_row.indices, content_row.data):
            pool[int(col)] = pool.get(int(col), 0.0) + 0.5 * float(val)
        if cf_row is not None:
            for col, val in zip(cf_row.indices, cf_row.data):
                pool[int(col)] = pool.get(int(col), 0.0) + 0.5 * float(val)
        pool.pop(idx, None)
        if not pool:
            # No neighbours at all (a brand new item): fall back to same-genre popularity.
            pool = {
                int(i): float(store.popularity[i])
                for i in store.popular_order[:200]
                if self._genre_sets[i] & self._genre_sets[idx] and i != idx
            }

        candidates = np.array(sorted(pool, key=lambda i: -pool[i])[: config.N_CANDIDATES], dtype=int)
        scores = np.array([pool[int(c)] for c in candidates])
        order = np.argsort(-scores)[:n]
        chosen = candidates[order]
        reasons = self.explainer.explain_similar(int(store.movie_ids[idx]), chosen)
        items = [
            self.payload(int(c), predicted=float(store.movies["avg_rating"].iat[int(c)]),
                         score=float(s), reason=r)
            for c, s, r in zip(chosen, scores[order], reasons)
        ]
        return {
            "query": str(title_or_id),
            "source": self.payload(idx),
            "count": len(items),
            "items": items,
            "suggestions": [],
        }

    def recommend_by_genre(
        self, genres: Sequence[str], n: int = config.DEFAULT_N, diversity: float = 0.3
    ) -> dict:
        """Best-of list for one or more genres, ranked by damped popularity."""
        wanted = {g.strip() for g in genres if g.strip()}
        idx = np.array([i for i, gs in enumerate(self._genre_sets) if wanted & gs], dtype=int)
        if len(idx) == 0:
            return {"genres": sorted(wanted), "count": 0, "items": []}

        scores = self.store.popularity[idx]
        order = self.rerank(idx, normalise_scores(scores), n=n, diversity=diversity)
        chosen = idx[order]
        items = [
            self.payload(
                int(c),
                predicted=float(self.store.movies["avg_rating"].iat[int(c)]),
                score=float(self.store.popularity[int(c)] / 5.0),
                reason=f"Top rated in {', '.join(sorted(wanted & self._genre_sets[int(c)])[:2])}",
            )
            for c in chosen
        ]
        return {"genres": sorted(wanted), "count": len(items), "items": items}

    def surprise_me(self, user_id: int, n: int = 1) -> dict:
        """Novelty-weighted random pick from the long tail.

        Sampling probability rises with how much we think the user will like it
        and with how *little* the catalogue has seen of it, so the pick is a
        genuine discovery rather than the 300th most popular film.
        """
        rated = self.user_ratings(user_id)
        store = self.store
        pool = np.where(store.long_tail_mask)[0]
        seen = {store.item_index[m] for m in rated if m in store.item_index}
        pool = np.array([i for i in pool if i not in seen], dtype=int)
        if len(pool) == 0:
            pool = np.arange(store.n_movies)

        scores = self.score(rated, pool, method="hybrid")
        appeal = normalise_scores(np.asarray(scores["ranking"]))
        counts = store.movies["n_ratings"].to_numpy()[pool].astype(float)
        novelty = 1.0 / np.log1p(counts + 2.0)
        weights = (appeal + 0.05) * normalise_scores(novelty) + 1e-6
        weights = weights / weights.sum()

        rng = np.random.default_rng()
        picks = rng.choice(pool, size=min(n, len(pool)), replace=False, p=weights)
        reasons = self.explainer.explain_batch(picks, rated)
        items = [
            self.payload(int(p), predicted=float(np.asarray(scores["predicted"])[np.where(pool == p)[0][0]]),
                         score=1.0, reason=f"Off the beaten path - {r.lower()}")
            for p, r in zip(picks, reasons)
        ]
        return {"count": len(items), "items": items}

    def compare_methods(
        self, user_id: int, method_a: Method, method_b: Method, n: int = 10, diversity: float = 0.0
    ) -> dict:
        """Run two methods for the same user and report list overlap."""
        left = self.recommend_for_user(user_id, n=n, method=method_a, diversity=diversity)
        right = self.recommend_for_user(user_id, n=n, method=method_b, diversity=diversity)
        ids_a = {i["movieId"] for i in left["items"]}
        ids_b = {i["movieId"] for i in right["items"]}
        union = ids_a | ids_b
        overlap = len(ids_a & ids_b) / len(union) * 100 if union else 0.0
        return {
            "user_id": user_id,
            "a": {"method": method_a, "items": left["items"]},
            "b": {"method": method_b, "items": right["items"]},
            "overlap_pct": round(overlap, 1),
            "shared": sorted(ids_a & ids_b),
        }

    def onboarding_movies(self, n: int = config.ONBOARDING_N) -> list[dict]:
        """Popular *and* genre-diverse starter set for a brand-new user.

        Popularity alone would hand them ten action blockbusters, which tells us
        nothing about their taste. MMR over the popular head spreads the picks.
        """
        head = self.store.popular_order[: max(n * 12, 60)]
        scores = normalise_scores(self.store.popularity[head])
        sim = self.store.content.pairwise(head)
        order = hybrid.mmr_rerank(scores, sim, n=n, lambda_=0.4)
        return [
            self.payload(
                int(head[o]),
                predicted=float(self.store.movies["avg_rating"].iat[int(head[o])]),
                reason="A well-known title to calibrate your taste",
            )
            for o in order
        ]

    # ==================================================================
    # Search
    # ==================================================================
    def search(self, query: str, limit: int = 10) -> dict:
        """Fuzzy title search with 'did you mean' suggestions."""
        query = (query or "").strip()
        if not query:
            return {"query": query, "results": [], "suggestions": []}

        matches = process.extract(
            query, self._titles, scorer=fuzz.WRatio, limit=limit * 3,
            score_cutoff=config.FUZZY_SCORE_CUTOFF,
        )
        matches = [m for m in matches if self._shares_trigram(query, int(m[2]))]
        results = [
            self.payload(int(idx), score=float(score) / 100.0)
            for _, score, idx in matches[:limit]
        ]
        if results:
            return {"query": query, "results": results, "suggestions": []}

        # Nothing cleared the cutoff - offer the closest titles as suggestions.
        loose = process.extract(query, self._titles, scorer=fuzz.WRatio, limit=5)
        return {
            "query": query,
            "results": [],
            "suggestions": [
                {"movieId": int(self.store.movie_ids[idx]), "title": self._title_with_year[idx],
                 "score": round(float(score) / 100.0, 2)}
                for _, score, idx in loose
            ],
        }

    def _resolve_movie(self, title_or_id: str | int) -> int | None:
        """Accept a movie id, an exact title or a fuzzy title and return an index."""
        if isinstance(title_or_id, (int, np.integer)) or str(title_or_id).isdigit():
            return self.store.item_index.get(int(title_or_id))
        query = str(title_or_id).strip()
        for corpus in (self._title_with_year, self._titles):
            lowered = [t.lower() for t in corpus]
            if query.lower() in lowered:
                return lowered.index(query.lower())
        match = process.extractOne(
            query, self._titles, scorer=fuzz.WRatio, score_cutoff=config.FUZZY_SCORE_CUTOFF
        )
        if match is None or not self._shares_trigram(query, int(match[2])):
            return None
        return int(match[2])

    def _shares_trigram(self, query: str, idx: int) -> bool:
        """Reject a fuzzy hit that has no character trigram in common.

        ``WRatio`` scales by length, so a long nonsense query can clear the
        cutoff against a very short title ("qzxwv nonsense" vs "Tenet"). A
        shared-trigram requirement removes those without hurting typos, which
        always keep most of their trigrams ("incption" still shares four with
        "Inception").
        """
        grams = _trigrams(query)
        if not grams:  # queries shorter than three characters skip the check
            return True
        return bool(grams & self._title_trigrams[idx])

    # ==================================================================
    # Reporting helpers
    # ==================================================================
    def long_tail_share(self, movie_ids: Iterable[int]) -> float:
        """Fraction of a list that sits outside the popular head of the catalogue.

        This is the popularity-bias report: a recommender that only ever returns
        blockbusters scores 0.0 here no matter how good its RMSE looks.
        """
        ids = [self.store.item_index[m] for m in movie_ids if m in self.store.item_index]
        if not ids:
            return 0.0
        return round(float(self.store.long_tail_mask[ids].mean()), 3)

    def payload(
        self,
        idx: int,
        predicted: float | None = None,
        score: float | None = None,
        reason: str | None = None,
    ) -> dict:
        """Serialise one movie row into the shape the API and UI expect."""
        row = self.store.movies.iloc[idx]
        tmdb = row.get("tmdbId")
        year = row.get("year")
        return {
            "movieId": int(row["movieId"]),
            "title": str(row["clean_title"]),
            "fullTitle": str(row["title"]),
            "year": int(year) if year == year and year is not None else None,  # NaN-safe
            "genres": list(row["genre_list"]),
            "avgRating": round(float(row["avg_rating"]), 2),
            "nRatings": int(row["n_ratings"]),
            "tmdbId": int(tmdb) if tmdb == tmdb and tmdb is not None else None,
            "wiki": (str(row["wiki"]) or None) if "wiki" in row.index else None,
            "imdbId": _clean_id(row.get("imdbId")),
            "imdbRating": _clean_float(row.get("imdbRating")),
            "imdbVotes": _clean_id(row.get("imdbVotes")),
            "runtime": _clean_id(row.get("runtime")),
            "longTail": bool(self.store.long_tail_mask[idx]),
            "predicted": round(float(predicted), 2) if predicted is not None else None,
            "score": round(float(score), 4) if score is not None else None,
            "reason": reason,
        }

    def rated_payloads(self, user_id: int) -> list[dict]:
        """Everything the user has rated, newest ratings first where known."""
        rated = self.user_ratings(user_id)
        out = []
        for movie_id, rating in rated.items():
            idx = self.store.item_index.get(int(movie_id))
            if idx is None:
                continue
            item = self.payload(idx)
            item["userRating"] = float(rating)
            out.append(item)
        return sorted(out, key=lambda i: -i["userRating"])
