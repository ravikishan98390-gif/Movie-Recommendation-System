"""Shared similarity utilities.

A full item-item similarity matrix is ``n_items ** 2`` floats - for even a modest
catalogue that is hundreds of megabytes and mostly noise. Every model here
computes similarity in row blocks and keeps only the top-k neighbours per item,
so the stored artifact stays sparse and the online path stays fast.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)

PostProcess = Callable[[np.ndarray, int, int], np.ndarray]


def topk_cosine(
    matrix: sparse.csr_matrix,
    topk: int,
    block_size: int = 512,
    postprocess: PostProcess | None = None,
    keep_negative: bool = False,
) -> sparse.csr_matrix:
    """Row-wise top-k cosine similarity of ``matrix`` against itself.

    Parameters
    ----------
    matrix:
        Sparse matrix whose **rows are the items**. Rows must already be L2
        normalised for the result to be a true cosine.
    topk:
        Neighbours kept per row (self-similarity excluded).
    block_size:
        Rows scored per block. Only ``block_size x n_items`` is ever dense.
    postprocess:
        Optional ``f(block, start, end) -> block`` hook, used by item-item CF to
        apply the co-rating shrinkage before the top-k cut.
    keep_negative:
        Keep negative similarities (adjusted cosine can legitimately be negative).

    Returns
    -------
    ``csr_matrix`` of shape ``(n_items, n_items)`` with at most ``topk`` stored
    values per row.
    """
    n = matrix.shape[0]
    topk = max(1, min(topk, n - 1)) if n > 1 else 1
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = np.asarray((matrix[start:end] @ matrix.T).todense(), dtype=np.float32)
        if postprocess is not None:
            block = postprocess(block, start, end)
        # An item is always its own best neighbour; that is never useful.
        block[np.arange(end - start), np.arange(start, end)] = -np.inf
        if not keep_negative:
            block[block <= 0] = -np.inf

        k = min(topk, block.shape[1] - 1)
        idx = np.argpartition(-block, kth=k - 1, axis=1)[:, :k]
        row_ids = np.repeat(np.arange(start, end), k)
        col_ids = idx.ravel()
        values = block[np.repeat(np.arange(end - start), k), col_ids]

        finite = np.isfinite(values)
        rows.append(row_ids[finite])
        cols.append(col_ids[finite])
        vals.append(values[finite].astype(np.float32))

    sim = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float32,
    )
    sim.eliminate_zeros()
    logger.debug("Similarity matrix: %s, %d stored values", sim.shape, sim.nnz)
    return sim


def normalise_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max scale an array into [0, 1]; a flat array becomes all 0.5."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return scores
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi - lo < 1e-12:
        return np.full_like(scores, 0.5)
    return (scores - lo) / (hi - lo)
