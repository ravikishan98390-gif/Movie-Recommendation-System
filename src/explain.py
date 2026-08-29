"""Explanation strings.

Every recommendation leaves the engine with a one-line reason. The reasons are
ranked by how convincing they are, and the first one that applies wins:

1. A specific movie the user rated highly that is strongly similar (the most
   persuasive kind of explanation - it names something they remember liking).
2. Genre overlap with their top picks.
3. Mood match, when a mood filter is active.
4. Crowd evidence (average rating and rater count) - the cold-start fallback.

Nothing here invents a reason: if a claim cannot be supported by the data, the
next rule is used instead.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Mapping, Sequence

import numpy as np

from src import config

logger = logging.getLogger(__name__)

STRONG_SIMILARITY = 0.30
GENRE_OVERLAP_MIN = 2


def _stars(rating: float) -> str:
    """Render a rating the way a person would say it out loud."""
    if abs(rating - round(rating)) < 1e-6:
        return f"{int(round(rating))} star{'s' if round(rating) != 1 else ''}"
    return f"{rating:.1f} stars"


class Explainer:
    """Builds reason strings for a batch of candidate items."""

    def __init__(self, store) -> None:  # noqa: ANN001 - avoids a circular import
        self.store = store

    def _anchor_similarity(self, candidates: np.ndarray, rated_idx: np.ndarray) -> np.ndarray:
        """Best-of content and collaborative similarity between candidates and rated items."""
        content = np.asarray(
            (self.store.content.matrix[candidates] @ self.store.content.matrix[rated_idx].T).todense(),
            dtype=np.float64,
        )
        cf_sim = self.store.item_cf.similarity
        if cf_sim is not None:
            cf_block = np.asarray(cf_sim[candidates][:, rated_idx].todense(), dtype=np.float64)
            return np.maximum(content, cf_block)
        return content

    def explain_batch(
        self,
        candidates: np.ndarray,
        rated: Mapping[int, float],
        predicted: Sequence[float] | None = None,
        mood: str | None = None,
    ) -> list[str]:
        """Return one reason per candidate index."""
        movies = self.store.movies
        titles = movies["clean_title"].to_numpy()
        genre_lists = movies["genre_list"].to_numpy()
        n_ratings = movies["n_ratings"].to_numpy()
        avg_rating = movies["avg_rating"].to_numpy()

        pairs = [
            (self.store.item_index[m], r)
            for m, r in rated.items()
            if m in self.store.item_index
        ]
        rated_idx = np.array([p[0] for p in pairs], dtype=int)
        rated_val = np.array([p[1] for p in pairs], dtype=np.float64)

        sim = (
            self._anchor_similarity(candidates, rated_idx)
            if len(rated_idx)
            else np.zeros((len(candidates), 0))
        )

        # The user's favourite genres, taken from what they actually liked.
        liked_idx = rated_idx[rated_val >= config.CONTENT_LIKE_THRESHOLD] if len(rated_idx) else rated_idx
        counter: Counter[str] = Counter()
        for i in liked_idx:
            counter.update(genre_lists[i])
        top_genres = [g for g, _ in counter.most_common(4)]
        mood_genres = set(config.MOODS.get(mood or "", {}))

        reasons: list[str] = []
        for row, item_idx in enumerate(candidates):
            genres = set(genre_lists[item_idx])

            # 1. Named anchor movie.
            if sim.shape[1]:
                # Prefer anchors the user actually liked; weight similarity by rating.
                weighted = sim[row] * (rated_val / 5.0)
                best = int(np.argmax(weighted))
                if sim[row, best] >= STRONG_SIMILARITY and rated_val[best] >= 3.5:
                    reasons.append(
                        f"Because you rated {titles[rated_idx[best]]} {_stars(rated_val[best])}"
                    )
                    continue

            # 2. Genre overlap with their top picks.
            overlap = [g for g in top_genres if g in genres]
            if len(overlap) >= GENRE_OVERLAP_MIN:
                shown = ", ".join(overlap[:2])
                reasons.append(f"Shares {len(overlap)} genres with your top picks ({shown})")
                continue
            if len(overlap) == 1:
                reasons.append(f"More {overlap[0]}, which you rate highly")
                continue

            # 3. Mood match.
            if mood_genres & genres:
                shown = ", ".join(sorted(mood_genres & genres)[:2])
                reasons.append(f"Matches your {mood} mood ({shown})")
                continue

            # 4. Crowd evidence.
            votes = int(n_ratings[item_idx])
            if votes >= config.MIN_VOTES_FOR_POPULAR:
                reasons.append(
                    f"Rated {avg_rating[item_idx]:.1f} by {votes} viewer{'s' if votes != 1 else ''}"
                )
            elif genres:
                reasons.append(f"A lesser-known {sorted(genres)[0]} pick worth a look")
            else:
                reasons.append("A fresh addition to the catalogue")
        return reasons

    def explain_similar(self, source_id: int, candidates: np.ndarray) -> list[str]:
        """Reasons for a 'more like this' list, phrased around the source movie."""
        movies = self.store.movies
        genre_lists = movies["genre_list"].to_numpy()
        src_idx = self.store.item_index.get(int(source_id))
        if src_idx is None:
            return ["Similar to your selection"] * len(candidates)
        src_title = movies["clean_title"].iat[src_idx]
        src_genres = set(genre_lists[src_idx])

        out: list[str] = []
        for item_idx in candidates:
            shared = sorted(src_genres & set(genre_lists[item_idx]))
            if len(shared) >= 2:
                out.append(f"Shares {', '.join(shared[:2])} with {src_title}")
            elif shared:
                out.append(f"Same {shared[0]} territory as {src_title}")
            else:
                out.append(f"Watched by people who liked {src_title}")
        return out
