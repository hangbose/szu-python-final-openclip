"""Evaluate paired OpenCLIP embeddings against the entire candidate gallery."""

import operator

import numpy as np


def _duplicate_columns(candidates):
    """Map duplicate feature rows to their first CSV occurrence, keeping all IDs."""
    first = {}
    pairs = []
    for index, candidate in enumerate(candidates):
        original = first.setdefault(candidate.tobytes(), index)
        if original != index:
            pairs.append((index, original))
    return pairs


def _direction_metrics(queries, candidates, block_size):
    count = len(queries)
    ranks = np.empty(count, dtype=np.int64)
    duplicates = _duplicate_columns(candidates)
    # Retain FP32 features, accumulate dot products in double precision.
    candidates = candidates.astype(np.float64)
    for start in range(0, count, block_size):
        with np.errstate(over="ignore", invalid="ignore"):
            scores = queries[start:start + block_size].astype(np.float64) @ candidates.T
        if not np.isfinite(scores).all():
            raise ValueError("Dot products must be finite")
        # BLAS may use different reduction orders for different columns.
        # Identical vectors must tie exactly, regardless of batch shape.
        for duplicate, original in duplicates:
            scores[:, duplicate] = scores[:, original]
        for index, row in enumerate(scores, start):
            positive = row[index]
            # CLIP.rank keeps the original candidate order when scores tie.
            ahead = np.count_nonzero(row > positive)
            earlier_ties = np.count_nonzero(row[:index] == positive)
            ranks[index] = 1 + ahead + earlier_ties

    metrics = {f"R@{k}": float(np.mean(ranks <= k)) for k in (1, 5, 10)}
    metrics["mean_rank"] = float(np.mean(ranks))
    metrics["median_rank"] = float(np.median(ranks))
    return metrics


def evaluate(images, texts, block_size=256):
    """Report bidirectional recall fractions and one-based ranks.

    Both inputs contain normalized float32 embeddings of shape (N, D).
    Image and text at the same row index form one correct pair. Every query
    searches all N candidates, while each score block holds up to block_size
    queries. Equal scores are ordered by the candidate's original row index.
    """
    images = np.asarray(images)
    texts = np.asarray(texts)
    if images.ndim != 2 or images.shape != texts.shape or 0 in images.shape:
        raise ValueError("Expected matching nonempty image/text arrays of shape (N, D)")
    if images.dtype != np.float32 or texts.dtype != np.float32:
        raise TypeError("Image and text embeddings must have dtype float32")
    if not np.isfinite(images).all() or not np.isfinite(texts).all():
        raise ValueError("Image and text embeddings must be finite")
    if isinstance(block_size, (bool, np.bool_)):
        raise ValueError("block_size must be a positive integer")
    block_size = operator.index(block_size)
    if block_size < 1:
        raise ValueError("block_size must be a positive integer")

    return {
        "candidates": len(images),
        "image_to_text": _direction_metrics(images, texts, block_size),
        "text_to_image": _direction_metrics(texts, images, block_size),
    }
